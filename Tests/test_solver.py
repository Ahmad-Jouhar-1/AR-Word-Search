"""Regression tests for the integrated solver. Run with python -m unittest discover -s Tests."""
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2 as cv
import numpy as np

from ar_wordsearch.main import load_resources, process_pipeline, read_grid
from ar_wordsearch.T1 import VideoSource
from ar_wordsearch.T2 import make_cell_map
from ar_wordsearch.T3 import search_words
from ar_wordsearch.T4 import GridTracker, vote_recognition
from ar_wordsearch.T5 import LiveOcclusion, create_overlay, project_overlay

ROOT = Path(__file__).resolve().parents[1]


def candidates(lines):
    return {(r, c): [{"letter": ch, "score": .9}] for r, row in enumerate(lines) for c, ch in enumerate(row)}


def puzzle(rows=12, cols=8, seed=7):
    rng = np.random.default_rng(seed)
    letters = rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), (rows, cols))
    letters[1, :6] = list("CAMERA")
    frame = np.full((rows*45+100, cols*45+100, 3), 245, np.uint8)
    cv.rectangle(frame, (50, 50), (50+cols*45, 50+rows*45), (0, 0, 0), 3)
    for r in range(rows):
        for c in range(cols):
            ch = letters[r, c]
            (w, h), _ = cv.getTextSize(ch, cv.FONT_HERSHEY_DUPLEX, .9, 2)
            cv.putText(frame, ch, (72+c*45-w//2, 72+r*45+h//2), cv.FONT_HERSHEY_DUPLEX,
                       .9, (10, 10, 10), 2, cv.LINE_AA)
    return frame


class SearchTests(unittest.TestCase):
    def test_eight_directions_and_palindrome(self):
        grid = candidates(["ABA", "BCB", "ABA"])
        results = search_words(grid, ["ABA", "ACA", "XYZ"], 3, 3)
        self.assertEqual(results["ABA"]["count"], 4)
        self.assertEqual(results["ACA"]["count"], 2)
        self.assertEqual(results["XYZ"]["count"], 0)
        for word in ("ABA", "ACA"):
            paths = [tuple(m["path"]) for m in results[word]["matches"]]
            self.assertEqual(len(paths), len({min(p, p[::-1]) for p in paths}))

    def test_tolerant_and_exact_priority(self):
        grid = candidates(["CXT", "CAT"])
        grid[0, 1].append({"letter": "A", "score": .86})
        self.assertEqual(search_words(grid, ["CAT"], 2, 3)["CAT"]["count"], 1)
        result = search_words({p: v for p, v in grid.items() if p[0] == 0}, ["CAT"], 1, 3)["CAT"]
        self.assertEqual(result["display_status"], "Found with Doubt")
        grid[0, 1][1]["score"] = .4
        self.assertEqual(search_words({p: v for p, v in grid.items() if p[0] == 0}, ["CAT"], 1, 3)["CAT"]["count"], 0)


class SourceTests(unittest.TestCase):
    def test_camera_unknown_fps_and_transient_read(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        class Camera:
            def __init__(self):
                self.reads = 0
                self.released = False

            def isOpened(self):
                return True

            def set(self, key, value):
                return True

            def get(self, key):
                return 0

            def read(self):
                self.reads += 1
                return (False, None) if self.reads == 1 else (True, frame)

            def release(self):
                self.released = True

        camera = Camera()
        with patch("ar_wordsearch.T1.cv2.VideoCapture", return_value=camera):
            source = VideoSource(0)
            self.assertEqual(source.fps, 30)
            ok, image = source.read()
            self.assertTrue(ok)
            self.assertIs(image, frame)
            source.release()
            self.assertTrue(camera.released)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)
        cls.en = load_resources("en")
        cls.ar = load_resources("ar")

    def test_examples(self):
        for relative, resources, expected in [("Examples/English/example_1.png", self.en, 8),
                                              ("Examples/English/example_2.jpg", self.en, 8),
                                              ("Examples/Arabic/example.png", self.ar, 9)]:
            with self.subTest(relative=relative):
                result = process_pipeline(cv.imread(str(ROOT / relative)), t3_resources=resources)
                self.assertEqual(sum(bool(x["matches"]) for x in result["t3"]["word_results"].values()), expected)
                if resources is self.en:
                    self.assertFalse(result["t3"]["word_results"]["ROBOT"]["matches"])

    def test_arabic_free_path_recognition_and_voting(self):
        frame = cv.imread(str(ROOT / "Examples/Arabic/example.png"))
        word = "ملف"
        path = [(0, 3), (0, 2), (1, 2)]
        result = process_pipeline(frame, t3_resources={**self.ar, "words": [word]},
                                  search_mode="free_path")
        reading = result["t3"]
        # A single reading prevents the repeated-path fallback from masking a voting bug.
        _, voted = vote_recognition([reading], [word], result["t2"], search_mode="free_path")
        for results in (reading["word_results"], voted):
            self.assertIn(path, [m["path"] for m in results[word]["matches"]])

    def test_unknown_rectangular_grid(self):
        for rows, cols in [(8, 8), (12, 8), (8, 16), (16, 16)]:
            frame = puzzle(rows, cols)
            for angle in range(4):
                with self.subTest(rows=rows, cols=cols, rotation=angle*90):
                    rotated = np.rot90(frame, angle).copy()
                    result = process_pipeline(rotated, t3_resources=self.en)
                    self.assertIsNotNone(result["t2"])
                    self.assertEqual(sorted([result["t2"]["rows"], result["t2"]["cols"]]), sorted([rows, cols]))
                    self.assertTrue(result["t3"]["word_results"]["CAMERA"]["matches"])

    def test_blank_and_text_rejected(self):
        blank = np.full((500, 700, 3), 220, np.uint8)
        self.assertIsNone(process_pipeline(blank)["t2"])
        for y in range(50, 450, 35):
            cv.putText(blank, "A paragraph of text", (30, y), 0, .8, (0, 0, 0), 2)
        self.assertIsNone(process_pipeline(blank)["t2"])

    def test_neighbor_map_projection(self):
        H = np.array([[1., 0, 50], [0, 1., 15], [0, 0, 1.]])
        cells = make_cell_map(8, 12, 40, H)
        self.assertEqual(len(cells[0, 0]["neighbors"]), 3)
        self.assertEqual(len(cells[1, 1]["neighbors"]), 8)
        np.testing.assert_allclose(cells[1, 1]["center_image"], [109.5, 74.5])
        grid = dict(dst=np.zeros((320, 480, 3), np.uint8), rows=8, cols=12, cells=cells)
        overlay = create_overlay(grid, [{"word": "CAT", "found": True, "path": [(1, 1), (1, 2), (1, 3)]}])
        image = project_overlay(np.full((400, 600, 3), 255, np.uint8), overlay, H)
        self.assertTrue((image[75, 110] < 255).any())
        np.testing.assert_array_equal(image[0, 0], [255, 255, 255])

    def test_tracking_loss_and_recovery(self):
        resources = {"en": self.en}
        tracker = GridTracker(lambda warp, grid, lang, angle: read_grid(warp, grid, resources, lang, angle), {"en": self.en["words"]})
        frame = puzzle()
        for i in range(12):
            shifted = cv.warpAffine(frame, np.float32([[1, 0, i], [0, 1, 0]]), frame.shape[1::-1], borderValue=(245, 245, 245))
            tracker.step(shifted)
        self.assertEqual(tracker.state, "TRACK")
        self.assertTrue(tracker.word_results["CAMERA"]["matches"])
        for _ in range(4):
            grid, words = tracker.step(np.full_like(frame, 245))
        self.assertIsNone(grid)
        self.assertFalse(words)
        for _ in range(15):
            tracker.step(frame)
        self.assertEqual(tracker.state, "TRACK")
        self.assertTrue(tracker.word_results["CAMERA"]["matches"])

    def test_occlusion_mask(self):
        frame = np.full((320, 320, 3), 245, np.uint8)
        cv.rectangle(frame, (80, 80), (180, 180), (40, 100, 190), -1)
        mask = LiveOcclusion()(frame)
        self.assertGreater(mask[130, 130], 0)
        self.assertEqual(mask[20, 20], 0)


if __name__ == "__main__":
    unittest.main()
