"""Reproducible measurements; reference grids are used exclusively for evaluation."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import csv
import json
import sys

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ar_wordsearch.main import load_resources, process_pipeline, read_grid
from ar_wordsearch.T2 import make_cell_map
from ar_wordsearch.T5 import reprojection_error
from test_solver import puzzle

OUT = ROOT / "artifacts/validation"
# Transcribed left-to-right, top-to-bottom from the provided example sheets.
TRUTH = {
    "en": np.array([list(row) for row in ["ELSBKQGBCN", "NGCHCERNBS", "DHDUUSRBSS", "MBHEBRMNEJ", "CAMERAROEN",
                                          "PERDTESIJL", "IRVRTFDSSS", "XUILGLDIRW", "EXICSBTVGP", "LFVRRENROC"]]),
    "ar": np.array([list(row.split()) for row in ["خ خ ل م ك س ي ه ب غ", "م ف ف ط ع ص ي ر ا ل", "ع ص ب ه ا و ن ز ص س", "ي ظ ك غ ا ه ج ع ض ك",
                                                 "ط ا ش ز ي ر ق ص ش ب", "ا ر ي م ا ك و ش ه ج", "ب و ذ ه ف ا ح ي ر ن", "ث ب ه ف و ف ص م ه ق", "ص و ث ن ث ر ض ض ل ظ", "ب ت ك م ر ش ح ز ا ذ"]])
}


def count_correct(result, language):
    estimate = np.array(result["character_grid"])
    expected = np.rot90(TRUTH[language], result["rotation"]["correction_angle"]//90)
    return float((estimate == expected).mean()) if estimate.shape == expected.shape else 0.


def image_evaluation():
    reports = json.loads((OUT / "images.json").read_text(encoding="utf-8"))
    confusion = {lang: Counter() for lang in TRUTH}
    false_paths = []
    counts = Counter()
    for result in reports:
        lang = result["language"]
        if lang is None:
            counts["rejected"] += 1
            continue
        truth = np.rot90(TRUTH[lang], result["rotation"]//90)
        rows, cols = result["dimensions"]
        partial = (rows, cols) != (10, 10)
        if partial:
            counts["partial"] += 1
            # Both supplied half-sheet occlusion tests expose the first five rows.
            if "Half_Grid_Paper_Occlusion" not in result["source"] or (rows, cols, result["rotation"]) != (5, 10, 0):
                continue
            truth = truth[:rows, :cols]
        else:
            counts["full"] += 1
            estimate = np.array(result["character_grid"])
            if "Occlusion" not in result["source"] and "Severe_Shadow" not in result["source"]:
                confusion[lang].update(zip(truth.ravel(), estimate.ravel()))
        for word, data in result["word_results"].items():
            for match in data["matches"]:
                observed = "".join(truth[r, c] for r, c in match["path"])
                counts["reported_partial_paths" if partial else "reported_paths"] += 1
                if observed != word:
                    false_paths.append(dict(source=result["source"], word=word, actual=observed))
    metrics = {}
    for lang, counter in confusion.items():
        labels = sorted(set(TRUTH[lang].ravel()) | {b for _, b in counter})
        with (OUT / f"confusion_{lang}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Actual / Predicted", *labels])
            for label in labels:
                writer.writerow([label, *[counter[label, pred] for pred in labels]])
        errors = [(a, b, count) for (a, b), count in counter.most_common() if a != b]
        metrics[lang] = dict(cells=sum(counter.values()), accuracy=sum(n for (a, b), n in counter.items() if a == b)/sum(counter.values()), top_errors=errors[:10])
    return dict(counts=dict(counts), confusion=metrics, incorrect_word_paths=false_paths)


def experiments():
    resources = {lang: load_resources(lang) for lang in TRUTH}
    clean = {}
    for lang, source in [("en", "Examples/English/example_1.png"), ("ar", "Examples/Arabic/example.png")]:
        frame = cv.imread(str(ROOT / source))
        clean[lang] = process_pipeline(frame)["t2"]["dst"]
    grid = dict(rows=10, cols=10, cells=make_cell_map(10, 10, 40, np.eye(3)))
    image = cv.cvtColor(clean["en"], cv.COLOR_BGR2GRAY)
    rng = np.random.default_rng(42)
    noisy = np.clip(image.astype(float) + rng.normal(0, 15, image.shape), 0, 255).astype(np.uint8)
    salt = rng.random(image.shape)
    noisy[salt < .015] = 0
    noisy[salt > .985] = 255
    filters = {"Gaussian": lambda x: cv.GaussianBlur(x, (5, 5), 0), "Median": lambda x: cv.medianBlur(x, 3),
               "Bilateral": lambda x: cv.bilateralFilter(x, 5, 30, 30)}
    comparisons = []
    for name, function in filters.items():
        times = []
        for _ in range(10):
            start = perf_counter(); filtered = function(noisy); times.append((perf_counter()-start)*1000)
        result = read_grid(cv.cvtColor(filtered, cv.COLOR_GRAY2BGR), grid, {"en": resources["en"]}, angle=0)
        comparisons.append(dict(filter=name, psnr=cv.PSNR(image, filtered), median_ms=float(np.median(times)), accuracy=count_correct(result, "en")))
    gradient = np.linspace(.18, 1, image.shape[1])[None]
    dim = np.uint8(image * gradient)
    truth_mask = cv.threshold(image, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)[1] > 0
    masks = {"Otsu": cv.threshold(dim, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)[1],
             "Adaptive": cv.adaptiveThreshold(dim, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 31, 8)}
    threshold_scores = {key: float(2*np.count_nonzero((mask > 0) & truth_mask)/(np.count_nonzero(mask)+truth_mask.sum())) for key, mask in masks.items()}
    blur = []
    for length in (1, 3, 5, 9, 13):
        kernel = np.ones((1, length), np.float32)/length
        blurred = cv.filter2D(clean["en"], -1, kernel)
        result = read_grid(blurred, grid, {"en": resources["en"]}, angle=0)
        blur.append(dict(length=length, accuracy=count_correct(result, "en")))
    scale_results = []
    for lang, warp in clean.items():
        for pixels in (6, 8, 10, 12, 16, 20, 30, 40):
            small = cv.resize(warp, (pixels*10, pixels*10), interpolation=cv.INTER_AREA)
            restored = cv.resize(small, (400, 400), interpolation=cv.INTER_LINEAR)
            result = read_grid(restored, grid, {lang: resources[lang]}, angle=0)
            scale_results.append(dict(language=lang, cell_px=pixels, accuracy=count_correct(result, lang), found=sum(bool(x["matches"]) for x in result["word_results"].values())))
    frame = puzzle()
    height, width = frame.shape[:2]
    source = np.float32([[0, 0], [width-1, 0], [0, height-1], [width-1, height-1]])
    reference_corners = np.float32([[50, 50], [410, 50], [50, 590], [410, 590]])
    perspective = []
    for squeeze in (0, .15, .30, .45, .60):
        target = np.float32([[100, 50], [540, 50+squeeze*200], [100+squeeze*250, 670-squeeze*160], [540-squeeze*250, 670]])
        H = cv.getPerspectiveTransform(source, target)
        warped = cv.warpPerspective(frame, H, (700, 720), borderValue=(245, 245, 245))
        expected = cv.perspectiveTransform(reference_corners[None], H)[0]
        result = process_pipeline(warped, t3_resources=resources["en"])
        g = result["t2"]
        record = dict(perspective_squeeze=squeeze, detected=g is not None)
        if g is not None:
            ring = [0, 1, 3, 2]
            orders = [np.roll(expected[ring], k, axis=0)[ring] for k in range(4)]
            truth = min(orders, key=lambda x: np.linalg.norm(g["corners"]-x))
            error = reprojection_error(g["dst"].shape, g["M_inv"], truth)
            record.update(rows=g["rows"], cols=g["cols"], rmse_px=error["rmse_px"], camera_found=bool(result["t3"]["word_results"]["CAMERA"]["matches"]))
        perspective.append(record)
    return dict(filter_comparison=comparisons, threshold_f1=threshold_scores, motion_blur=blur, cell_size=scale_results, perspective=perspective)


if __name__ == "__main__":
    cv.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"images": image_evaluation(), "experiments": experiments()}
    (OUT / "experiments.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
