"""T4: independent tracking session, temporal voting and automatic recovery."""
from collections import deque
from time import perf_counter

import cv2 as cv
import numpy as np

from .T1 import fit_preview, preprocess
from .T2 import detect_grid
from .T3 import search_words, build_cell_map
from .B2 import search_free_path


CELL_SIZE = 40
FLOW = dict(winSize=(21, 21), maxLevel=3,
            criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 20, .03))
RING = [0, 1, 3, 2]


def warp_from_corners(frame, corners, rows, cols):
    width, height = cols * CELL_SIZE, rows * CELL_SIZE
    target = np.float32([[0, 0], [width-1, 0], [0, height-1], [width-1, height-1]])
    M = cv.getPerspectiveTransform(np.float32(corners), target)
    return cv.warpPerspective(frame, M, (width, height), borderValue=(255, 255, 255)), M


def valid_pose(corners, shape):
    if not np.isfinite(corners).all():
        return False
    ring = np.float32(corners[RING])
    area = cv.contourArea(ring)
    h, w = shape[:2]
    if not cv.isContourConvex(ring) or not 300 < area < 4*h*w:
        return False
    visible, _ = cv.intersectConvexConvex(ring, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return visible / area >= .40


def tracking_gray(frame):
    return cv.createCLAHE(2., (8, 8)).apply(cv.cvtColor(frame, cv.COLOR_BGR2GRAY))


def features(gray, corners):
    mask = np.zeros_like(gray)
    cv.fillConvexPoly(mask, np.rint(corners[RING]).astype(np.int32), 255)
    return cv.goodFeaturesToTrack(gray, 160, .008, 5, mask=mask, blockSize=5)


def cell_signatures(warp, rows, cols):
    """Local contrast descriptors used only to compare the same printed sheet."""
    gray = cv.cvtColor(warp, cv.COLOR_BGR2GRAY)
    gray = cv.resize(gray, (cols*16, rows*16), interpolation=cv.INTER_AREA)
    bg = cv.morphologyEx(gray, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    ink = cv.subtract(bg, gray).astype(np.float32) / np.maximum(bg, 12)
    tiles = ink.reshape(rows, 16, cols, 16).transpose(0, 2, 1, 3).reshape(-1, 16, 16)
    return tiles[:, 2:-2, 2:-2].copy()


def same_cells(reference, current):
    """Compare ink patterns with a small allowance for registration error."""
    a = reference - reference.mean(axis=(1, 2), keepdims=True)
    b = current - current.mean(axis=(1, 2), keepdims=True)
    norm = np.sqrt((a*a).sum((1, 2)) * (b*b).sum((1, 2)))
    best = np.zeros(len(a), np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = np.roll(b, (dy, dx), axis=(1, 2))
            score = (a*shifted).sum((1, 2)) / np.maximum(norm, .001)
            best = np.maximum(best, score)
    return best > .38


def vote_recognition(readings, words, grid=None, *, search_mode="straight"):
    """Vote per cell over the top-three candidates, in a single orientation."""
    language = readings[-1]["language"]
    angle = readings[-1]["rotation"]["correction_angle"]
    readings = [r for r in readings if r["language"] == language and
                r["rotation"]["correction_angle"] == angle]
    rows, cols = readings[0]["rows"], readings[0]["cols"]
    votes = {}
    for result in readings:
        for cell in result["cells"]:
            pos = cell["row"], cell["col"]
            entries = votes.setdefault(pos, {})
            for rank, candidate in enumerate(cell["candidates"]):
                entries.setdefault(candidate["letter"], []).append((rank, candidate["score"]))
    candidates = {}
    for pos, entries in votes.items():
        scores = []
        for letter, observations in entries.items():
            # Keep correlation scores comparable across readings. Missing observations contribute zero.
            if len(observations)*2 < len(readings):
                continue
            score = sum(s for _, s in observations)/len(observations) - .10*(1-len(observations)/len(readings))
            scores.append({"letter": letter, "score": score})
        candidates[pos] = sorted(scores, key=lambda x: -x["score"])[:3]
    matrix = [[candidates.get((r, c), [{}])[0].get("letter", "?")
               if candidates.get((r, c)) else "?" for c in range(cols)] for r in range(rows)]
    # B2 test: keep the original vote, but search the voted letters in all adjacent cells.
    if language == "en" and search_mode == "free_path":
        if grid is None:
            raise ValueError("Free-path voting requires grid data.")
        grid_rows, grid_cols, cell_map = build_cell_map(grid, grid["dst"].shape)
        if (grid_rows, grid_cols) != (rows, cols):
            raise ValueError("Voting grid dimensions do not match recognition.")
        results = search_free_path(candidates, words, cell_map, 2, .07)
    else:
        results = search_words(candidates, words, rows, cols, 2, .15 if language == "ar" else .07)
    # A path observed repeatedly is useful when the voted cell alternatives narrowly disagree.
    for word, result in results.items():
        if result["matches"]:
            continue
        paths = {}
        for reading in readings:
            for match in reading["word_results"][word]["matches"]:
                path = tuple(map(tuple, match["path"]))
                key = (path if language == "en" and search_mode == "free_path" and word != word[::-1]
                       else min(path, path[::-1]))
                paths.setdefault(key, []).append(match)
        confirmed = []
        for matches in paths.values():
            if len(matches) >= max(2, (len(readings)+1)//2):
                match = min(matches, key=lambda x: x["mismatches"])
                confirmed.append({**match, "display_status": "Found with Doubt", "match_type": "Tolerant"})
        if confirmed:
            results[word] = dict(status="Found", count=len(confirmed), matches=confirmed, display_status="Found with Doubt")
    return matrix, results


class GridTracker:
    """A fresh instance per source; no shared mutable recognition state."""
    def __init__(self, reader, word_lists, *, search_mode="straight"):
        self.search_mode = search_mode
        self.reader = reader
        self.word_lists = word_lists
        self.reset()

    def reset(self):
        self.state = "SEARCH"
        self.grid = self.gray = self.points = self.corners = None
        self.reference = self.reference_warp = None
        self.language = None
        self.readings = deque(maxlen=5)
        self.matrix = None
        self.word_results = {}
        self.frame_number = 0
        self.last_detection = self.last_read = -100
        self.lock = self.mismatch = 0
        self.best_quality = 0.
        self.full_detections = self.paper_changes = 0
        self.read_count = 0
        self.error = 0.
        self.inliers = 0
        self.timings = dict(T1=0., T2=0., T3=0., T4=0.)
        self.binary = None
        self.session = getattr(self, "session", 0) + 1

    def lose(self):
        self.state = "LOST"
        self.grid = self.gray = self.points = self.corners = None
        self.reference = self.reference_warp = None
        self.language = self.matrix = None
        self.readings.clear()
        self.word_results = {}
        self.lock = self.mismatch = 0
        self.best_quality = 0.
        self.session += 1

    def detect(self, frame, small, thorough):
        start = perf_counter()
        _, _, self.binary = preprocess(small)
        self.timings["T1"] += (perf_counter()-start)*1000
        start = perf_counter()
        self.full_detections += 1
        self.last_detection = self.frame_number
        grid = detect_grid(frame, small, self.binary, thorough=thorough, allow_partial=False)
        self.timings["T2"] += (perf_counter()-start)*1000
        return grid

    def acquire(self, grid, gray, scale):
        self.grid = grid
        self.corners = np.float32(grid["corners"] / scale)
        self.gray = gray
        self.points = features(gray, self.corners)
        self.state = "LOCK"
        self.lock = 1
        self.readings.clear()
        self.last_read = -100
        self.best_quality = 0.

    def follow(self, gray):
        if self.points is None or len(self.points) < 12:
            return False
        new, status, _ = cv.calcOpticalFlowPyrLK(self.gray, gray, self.points, None, **FLOW)
        if new is None:
            return False
        back, back_status, _ = cv.calcOpticalFlowPyrLK(gray, self.gray, new, None, **FLOW)
        if back is None:
            return False
        good = (status.ravel() > 0) & (back_status.ravel() > 0)
        good &= np.linalg.norm(back-self.points, axis=2).ravel() < 1.5
        old, new = self.points[good], new[good]
        if len(new) < 12:
            return False
        H, mask = cv.findHomography(old, new, cv.RANSAC, 2.5)
        if H is None or mask is None:
            return False
        keep = mask.ravel().astype(bool)
        self.inliers = int(keep.sum())
        if self.inliers < 12 or self.inliers / len(new) < .55:
            return False
        corners = cv.perspectiveTransform(self.corners[None], H)[0]
        if not valid_pose(corners, gray.shape):
            return False
        # Reject homographies supported only by a small object on the sheet.
        support = cv.contourArea(cv.convexHull(old[keep])) / max(1., cv.contourArea(self.corners[RING]))
        if support < .14:
            return False
        self.error = float(np.median(np.linalg.norm(cv.perspectiveTransform(old[keep], H)-new[keep], axis=2)))
        self.corners, self.gray, self.points = corners, gray, new[keep]
        if len(self.points) < 80:
            self.points = features(gray, corners)
        return True

    def rectify(self, frame, scale):
        grid = self.grid
        corners = np.float32(self.corners * scale)
        warp, M = warp_from_corners(frame, corners, grid["rows"], grid["cols"])
        inv = np.linalg.inv(M)
        grid.update(dst=warp, M=M, M_inv=inv, corners=corners)
        cells = grid["cells"]
        projected = cv.perspectiveTransform(np.float32([[cell["center"] for cell in cells.values()]]), inv)[0]
        for cell, center in zip(cells.values(), projected):
            cell["center_image"] = center
        return warp

    def refresh(self, detected, gray, scale):
        if detected is None:
            return
        raw = np.float32(detected["corners"] / scale)[RING]
        orders = [np.roll(raw, -k, axis=0)[RING] for k in range(4)]
        turn = int(np.argmin([np.linalg.norm(q-self.corners) for q in orders]))
        dims = (detected["rows"], detected["cols"])
        if turn % 2:
            dims = dims[::-1]
        limit = .08 * np.sqrt(cv.contourArea(self.corners[RING]))
        distance = np.max(np.linalg.norm(orders[turn]-self.corners, axis=1))
        if dims == (self.grid["rows"], self.grid["cols"]) and distance < limit:
            self.corners = orders[turn]
            self.points = features(gray, self.corners)
            self.grid.update(score=detected["score"], coverage=detected["coverage"])
            return
        # A bent sheet or a weak initial detection can have the wrong cell count.
        # Consider a replacement only if it overlaps the tracked sheet and improves the read.
        overlap, _ = cv.intersectConvexConvex(raw, self.corners[RING])
        union = cv.contourArea(raw) + cv.contourArea(self.corners[RING]) - overlap
        if overlap / max(1., union) < .55:
            return
        started = perf_counter()
        candidate = self.reader(detected["dst"], detected, self.language, None)
        self.timings["T3"] += (perf_counter()-started)*1000
        self.read_count += 1
        current_count = sum(bool(x["matches"]) for x in self.word_results.values())
        candidate_count = sum(bool(x["matches"]) for x in candidate["word_results"].values()) if candidate else 0
        if candidate_count > current_count:
            self.lose()
            self.acquire(detected, gray, scale)

    def step(self, frame):
        self.frame_number += 1
        self.timings = dict(T1=0., T2=0., T3=0., T4=0.)
        started = perf_counter()
        small = fit_preview(frame, 960, 720)
        scale = np.float32([frame.shape[1]/small.shape[1], frame.shape[0]/small.shape[0]])
        gray = tracking_gray(small)
        self.timings["T1"] = (perf_counter()-started)*1000
        if self.grid is None:
            if self.state == "LOST":
                self.state = "SEARCH"
            if self.frame_number-self.last_detection >= 5:
                # Contour detection is cheap. Try line recovery less often when searching.
                grid = self.detect(frame, small, self.full_detections % 6 == 5)
                if grid is not None:
                    self.acquire(grid, gray, scale)
            return self.grid, self.word_results

        started = perf_counter()
        if gray.shape != self.gray.shape or not self.follow(gray):
            self.lose()
            self.timings["T4"] = (perf_counter()-started)*1000
            return None, {}
        warp = self.rectify(frame, scale)
        self.timings["T4"] = (perf_counter()-started)*1000
        rows, cols = self.grid["rows"], self.grid["cols"]
        signature = cell_signatures(warp, rows, cols)
        quality = float(cv.Laplacian(cv.cvtColor(warp, cv.COLOR_BGR2GRAY), cv.CV_32F).var())
        similarity = 1. if self.reference is None else float(same_cells(self.reference, signature).mean())
        # Suppress stale overlays while an identity change is being confirmed.
        if self.reference is not None and similarity < .48:
            self.mismatch += 1
            if self.mismatch >= 3:
                self.paper_changes += 1
                self.lose()
            return None, {}
        self.mismatch = 0
        self.lock += 1
        if self.state == "LOCK" and self.lock >= 3:
            self.state = "READ"

        interval = 3 if self.state == "READ" else 15
        incomplete = len(self.word_results) == 0 or any(not v["matches"] for v in self.word_results.values())
        should_read = self.state == "READ" or (self.state == "TRACK" and (incomplete or quality > self.best_quality*1.35))
        sharp = quality > 40 and (self.best_quality == 0 or quality > .45*self.best_quality)
        if should_read and sharp and similarity >= .70 and self.frame_number-self.last_read >= interval:
            start = perf_counter()
            hint = self.readings[-1] if self.readings else None
            reliable_hint = hint and sum(bool(x["matches"]) for x in hint["word_results"].values()) >= 2
            hint_language = hint["language"] if reliable_hint else None
            hint_angle = hint["rotation"]["correction_angle"] if reliable_hint else None
            result = self.reader(warp, self.grid, hint_language, hint_angle)
            self.last_read = self.frame_number
            self.read_count += 1
            self.timings["T3"] = (perf_counter()-start)*1000
            if result is not None:
                if self.readings and (result["language"], result["rotation"]["correction_angle"]) != (self.readings[-1]["language"], self.readings[-1]["rotation"]["correction_angle"]):
                    self.readings.clear()
                self.readings.append(result)
                if len(self.readings) >= 3:
                    language = result["language"]
                    matrix, results = vote_recognition(self.readings, self.word_lists[language], self.grid,
                                                       search_mode=self.search_mode)
                    previous_count = sum(bool(x["matches"]) for x in self.word_results.values())
                    count = sum(bool(x["matches"]) for x in results.values())
                    if self.state == "READ" or count >= previous_count:
                        self.matrix, self.word_results, self.language = matrix, results, language
                        self.state = "TRACK"
                        if self.reference is None or quality > self.best_quality*1.10:
                            self.reference, self.reference_warp = signature, warp.copy()
                        self.best_quality = max(self.best_quality, quality)

        refresh_interval = 15 if self.state == "TRACK" and sum(bool(x["matches"]) for x in self.word_results.values()) < 4 else 45
        if self.frame_number-self.last_detection >= refresh_interval:
            detected = self.detect(frame, small, False)
            self.refresh(detected, gray, scale)
            self.rectify(frame, scale)
        return self.grid, self.word_results
