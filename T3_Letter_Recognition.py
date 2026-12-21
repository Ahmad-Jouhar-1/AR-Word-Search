import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ANGLES = (0, 90, 180, 270)
HOLE_WEIGHT = 0.10
TOP_K = 3
MAX_MISMATCHES = 2
MAX_SCORE_GAP = 0.05
DEFAULT_TEMPLATES = Path("artifacts/t3/templates_final")


# 1. Cell extraction, segmentation and normalization (notebook cells 7, 15, 24)
def extract_cell(image, cell):
    x1, y1, x2, y2 = cell["bounds"]
    return image[y1:y2, x1:x2].copy()


def segment_letter(cell_image):

    # 1. Convert to grayscale
    gray = cv.cvtColor(cell_image, cv.COLOR_BGR2GRAY)

    # 2. Otsu Thresholding
    _, binary = cv.threshold(
        gray, 0, 255,
        cv.THRESH_BINARY_INV + cv.THRESH_OTSU
    )

    # 3. Connected Components
    num_labels, labels, stats, centroids = (
        cv.connectedComponentsWithStats(
            binary, connectivity=8
        )
    )

    # 4. Filter components
    height, width = binary.shape
    candidates = []

    for label in range(1, num_labels):

        x, y, w, h, area = stats[label]

        touches_border = (
            x == 0 or
            y == 0 or
            x + w == width or
            y + h == height
        )

        if not touches_border:
            candidates.append(label)

    # 5. Check valid candidates
    if not candidates:
        return None

    # 6. Select the largest valid component
    best_label = max(
        candidates,
        key=lambda label: stats[label, cv.CC_STAT_AREA]
    )

    # 7. Create letter mask
    letter_mask = (
        labels == best_label
    ).astype(np.uint8) * 255

    return letter_mask


def normalize_letter(letter, target_size=24, canvas_size=32):

    # 1. Check valid letter
    if letter is None or not np.any(letter):
        return None

    # 2. Crop letter bounding box
    ys, xs = np.where(letter > 0)

    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1

    cropped_letter = letter[y1:y2, x1:x2].copy()

    # 3. Resize while preserving aspect ratio
    h, w = cropped_letter.shape

    scale = target_size / max(w, h)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    resized_letter = cv.resize(
        cropped_letter,
        (new_w, new_h),
        interpolation=cv.INTER_NEAREST
    )

    # 4. Create empty canvas
    normalized_letter = np.zeros(
        (canvas_size, canvas_size),
        dtype=np.uint8
    )

    # 5. Center the letter
    offset_x = (canvas_size - new_w) // 2
    offset_y = (canvas_size - new_h) // 2

    normalized_letter[
        offset_y:offset_y + new_h,
        offset_x:offset_x + new_w
    ] = resized_letter

    return normalized_letter


# 2. Hole count and rotation (notebook cells 64, 113)
def count_holes(letter_image):

    contours, hierarchy = cv.findContours(
        letter_image.copy(),
        cv.RETR_TREE,
        cv.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        return 0

    hierarchy = hierarchy[0]

    holes = 0

    for i in range(len(contours)):

        parent = hierarchy[i][3]
        depth = 0

        while parent != -1:

            depth += 1
            parent = hierarchy[parent][3]

        if depth % 2 == 1:

            holes += 1

    return holes


def rotate_letter(letter_image, angle):

    if angle == 0:
        return letter_image.copy()

    elif angle == 90:
        return cv.rotate(
            letter_image,
            cv.ROTATE_90_CLOCKWISE
        )

    elif angle == 180:
        return cv.rotate(
            letter_image,
            cv.ROTATE_180
        )

    elif angle == 270:
        return cv.rotate(
            letter_image,
            cv.ROTATE_90_COUNTERCLOCKWISE
        )

    else:
        raise ValueError("Invalid rotation angle")


# 3. Word search (notebook cells 94, 95, 98, 101, 109, 126, 129, 131)
directions = {
    "UP":         (-1,  0),
    "DOWN":       ( 1,  0),
    "LEFT":       ( 0, -1),
    "RIGHT":      ( 0,  1),
    "UP_LEFT":    (-1, -1),
    "UP_RIGHT":   (-1,  1),
    "DOWN_LEFT":  ( 1, -1),
    "DOWN_RIGHT": ( 1,  1)
}


def load_words(file_path):

    words = []

    with open(file_path, "r", encoding="utf-8-sig") as file:

        for line in file:

            word = line.strip().upper()

            if word:
                words.append(word)

    return words


# palindrome
def remove_duplicate_matches(matches):

    unique_matches = []
    seen_paths = set()

    for match in matches:

        path = tuple(match["path"])
        reverse_path = path[::-1]

        canonical_path = min(path, reverse_path)

        if canonical_path not in seen_paths:

            seen_paths.add(canonical_path)
            unique_matches.append(match)

    return unique_matches


def find_word_exact(grid, word):

    rows, cols = grid.shape

    matches = []

    if not word:
        return matches

    for row in range(rows):

        for col in range(cols):

            if grid[row, col] != word[0]:
                continue

            for direction, (dr, dc) in directions.items():

                path = []

                for k, expected_letter in enumerate(word):

                    r = row + k * dr
                    c = col + k * dc

                    if not (0 <= r < rows and 0 <= c < cols):
                        break

                    if grid[r, c] != expected_letter:
                        break

                    path.append((r, c))

                if len(path) == len(word):

                    matches.append({
                        "word": word,
                        "start": path[0],
                        "end": path[-1],
                        "direction": direction,
                        "path": path
                    })

    return remove_duplicate_matches(matches)


def search_all_words(grid, words):

    results = {}

    for word in words:

        matches = find_word_exact(grid, word)

        results[word] = {
            "status": "Found" if matches else "Not Found",
            "count": len(matches),
            "matches": matches
        }

    return results


def check_letter_candidate(
    candidates,
    expected_letter,
    max_score_gap=0.05
):

    if not candidates:
        return None

    best_score = candidates[0]["score"]

    for rank, candidate in enumerate(candidates, start=1):

        if candidate["letter"] == expected_letter:

            score_gap = best_score - candidate["score"]

            if score_gap <= max_score_gap:

                return {
                    "letter": expected_letter,
                    "predicted": candidates[0]["letter"],
                    "rank": rank,
                    "score": candidate["score"],
                    "score_gap": score_gap,
                    "mismatch": int(rank > 1)
                }

    return None


def find_word_tolerant(
    candidate_map,
    word,
    rows,
    cols,
    max_mismatches=2,
    max_score_gap=0.05
):

    matches = []

    if not word:
        return matches

    for row in range(rows):
        for col in range(cols):

            for direction, (dr, dc) in directions.items():

                path = []
                corrections = []
                mismatches = 0

                for k, expected_letter in enumerate(word):

                    r = row + k * dr
                    c = col + k * dc

                    # Check grid boundaries
                    if not (0 <= r < rows and 0 <= c < cols):
                        break

                    # Get letter candidates
                    candidates = candidate_map.get((r, c), [])

                    result = check_letter_candidate(
                        candidates,
                        expected_letter,
                        max_score_gap
                    )

                    # Reject invalid letter
                    if result is None:
                        break

                    mismatches += result["mismatch"]

                    # Reject path if too many mismatches
                    if mismatches > max_mismatches:
                        break

                    path.append((r, c))

                    # Record alternative candidates
                    if result["mismatch"] == 1:

                        corrections.append({
                            "position": (r, c),
                            **result
                        })

                # Complete word found
                if len(path) == len(word):

                    matches.append({
                        "word": word,
                        "start": path[0],
                        "end": path[-1],
                        "direction": direction,
                        "path": path,
                        "mismatches": mismatches,
                        "corrections": corrections,
                        "match_type": (
                            "Exact" if mismatches == 0
                            else "Tolerant"
                        )
                    })

    matches.sort(
        key=lambda match: (
            match["mismatches"],
            sum(
                correction["score_gap"]
                for correction in match["corrections"]
            )
        )
    )

    return remove_duplicate_matches(matches)


def search_all_words_tolerant(
    candidate_map,
    words,
    rows,
    cols,
    max_mismatches=2,
    max_score_gap=0.05
):

    results = {}

    for word in words:

        matches = find_word_tolerant(
            candidate_map,
            word,
            rows,
            cols,
            max_mismatches,
            max_score_gap
        )

        results[word] = {
            "status": "Found" if matches else "Not Found",
            "count": len(matches),
            "matches": matches
        }

    return results


def add_display_status(word_results):
    """Keep binary status for evaluation; label each match for the UI."""
    for result in word_results.values():
        for match in result["matches"]:
            match["display_status"] = (
                "Found" if match["mismatches"] == 0 else "Found with Doubt"
            )
        if not result["matches"]:
            result["display_status"] = "Not Found"
        elif all(m["match_type"] == "Tolerant" for m in result["matches"]):
            result["display_status"] = "Found with Doubt"
        else:
            result["display_status"] = "Found"
    return word_results


# 4. Load the saved templates (notebook cell 91 defines the index format).
def load_templates(templates_dir=DEFAULT_TEMPLATES):
    """Load original PNGs and hole counts; call once before the video loop."""
    templates_dir = Path(templates_dir)
    index_path = templates_dir / "templates_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing saved template index: {index_path}")

    with index_path.open(encoding="utf-8") as f:
        index = json.load(f)

    templates = {}
    template_holes = {}
    for entry in index:
        letter, name = entry["letter"], entry["name"]
        path = templates_dir / entry["path"]
        image = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Cannot read template: {path}")
        if image.shape != (32, 32) or not np.all((image == 0) | (image == 255)):
            raise ValueError(f"Expected binary 32x32 template: {path}")
        if not np.any(image) or np.all(image):
            raise ValueError(f"Invalid constant template: {path}")
        if letter not in ALPHABET or len(letter) != 1:
            raise ValueError(f"Invalid template letter: {letter}")
        if name in templates.get(letter, {}):
            raise ValueError(f"Duplicate template: {letter}/{name}")
        templates.setdefault(letter, {})[name] = image
        template_holes.setdefault(letter, {})[name] = int(entry["holes"])

    if set(templates) != set(ALPHABET):
        raise ValueError("The saved templates must cover A-Z.")
    return templates, template_holes


def load_t2_output(image_path, grid_data_path):
    """Load a matching rectified image and geometry JSON from T2."""
    image = cv.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Cannot read rectified grid: {image_path}")
    with Path(grid_data_path).open(encoding="utf-8") as f:
        grid_data = json.load(f)
    return image, grid_data


def build_cell_map(grid_data, image_shape):
    """Accept T2's JSON list or its in-memory dictionary of cells."""
    rows, cols = int(grid_data["rows"]), int(grid_data["cols"])
    if rows <= 0 or cols <= 0:
        raise ValueError("Grid dimensions must be positive.")
    cells = grid_data["cells"]
    if isinstance(cells, dict):
        cells = cells.values()
    height, width = image_shape[:2]
    cell_map = {}
    for cell in cells:
        row, col = int(cell["row"]), int(cell["col"])
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError(f"Cell index outside grid: {(row, col)}")
        if (row, col) in cell_map:
            raise ValueError(f"Duplicate cell: {(row, col)}")
        x1, y1, x2, y2 = map(int, cell["bounds"])
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid bounds for cell {(row, col)}")
        cell_map[row, col] = {"bounds": (x1, y1, x2, y2)}
    if len(cell_map) != rows * cols:
        raise ValueError("T2 cell map is incomplete.")
    return rows, cols, cell_map


def prepare_letters(warped_image, cell_map):
    """Apply the notebook's BGR -> gray -> Otsu -> CC -> normalization."""
    normalized_letters = {}
    for position, cell in sorted(cell_map.items()):
        cell_image = extract_cell(warped_image, cell)
        letter_mask = segment_letter(cell_image)
        normalized_letters[position] = normalize_letter(letter_mask)
    return normalized_letters


# 5. Recognition: same scores as notebook cells 68 and 121.
def recognize_letter_top_k(
    letter_image, templates, template_holes, k=TOP_K, hole_weight=HOLE_WEIGHT
):
    """Keep the highest-scoring font per letter, then rank distinct letters."""
    if letter_image is None:
        return []
    input_holes = count_holes(letter_image)
    candidates = []

    for letter, letter_templates in templates.items():
        best_font, best_score = None, -np.inf
        for name, template in letter_templates.items():
            result = cv.matchTemplate(letter_image, template, cv.TM_CCOEFF_NORMED)
            _, similarity, _, _ = cv.minMaxLoc(result)
            penalty = hole_weight * abs(input_holes - template_holes[letter][name])
            score = similarity - penalty
            if score > best_score:
                best_font, best_score = name, score
        if best_font is not None:
            candidates.append({
                "letter": letter, "font": best_font, "score": float(best_score)
            })

    # Stable sorting preserves the notebook's tie-breaking / index order.
    candidates.sort(key=lambda candidate: candidate["score"], reverse=True)
    return candidates[:k]


def recognize_letter_with_holes(
    letter_image, templates, template_holes, hole_weight=HOLE_WEIGHT
):
    candidates = recognize_letter_top_k(letter_image, templates, template_holes, 1, hole_weight)
    if not candidates:
        return "?", "", None
    best = candidates[0]
    return best["letter"], best["font"], best["score"]


def recognize_grid_at_angle(
    normalized_letters, rows, cols, templates, template_holes, angle,
    k=TOP_K, hole_weight=HOLE_WEIGHT
):
    """Compute Top-K and Top-1 together to avoid a second template pass."""
    grid = np.full((rows, cols), "?", dtype="<U1")
    scores = np.full((rows, cols), np.nan)
    candidate_map = {}
    for position, image in normalized_letters.items():
        candidates = (
            recognize_letter_top_k(
                rotate_letter(image, angle), templates, template_holes, k, hole_weight
            ) if image is not None else []
        )
        candidate_map[position] = candidates
        if candidates:
            grid[position] = candidates[0]["letter"]
            scores[position] = candidates[0]["score"]
    return grid, scores, candidate_map


def evaluate_orientations(
    normalized_letters, rows, cols, templates, template_holes, words,
    angles=ANGLES, k=TOP_K, hole_weight=HOLE_WEIGHT
):
    """Select by exact words found, then mean score, as in the notebook."""
    orientation_results = {}
    for angle in angles:
        grid, scores, candidates = recognize_grid_at_angle(
            normalized_letters, rows, cols, templates, template_holes, angle,
            k, hole_weight
        )
        word_results = search_all_words(grid, words)
        found = [w for w, entry in word_results.items() if entry["status"] == "Found"]
        valid = grid != "?"
        mean_score = float(np.mean(scores[valid])) if np.any(valid) else 0.0
        orientation_results[angle] = {
            "grid": grid, "scores": scores, "candidate_map": candidates,
            "word_results": word_results, "found_words": found,
            "found_count": len(found), "mean_score": mean_score,
        }
    return orientation_results


# 6. Main integration function: no disk writes, plots or global frame state.
def run_t3(
    warped_image, grid_data, words, templates, template_holes, *,
    angle=None, hole_weight=HOLE_WEIGHT, top_k=TOP_K,
    max_mismatches=MAX_MISMATCHES, max_score_gap=MAX_SCORE_GAP,
    source=None
):
    """Return a JSON-ready dictionary. angle=None tests all four orientations.

    Coordinates remain (row, col), relative to the unrotated T2 output.
    For live video, pass T2's result["dst"] and result itself as grid_data.
    """
    start = perf_counter()
    if not isinstance(warped_image, np.ndarray) or warped_image.size == 0:
        raise ValueError("Expected a nonempty T2 image.")
    if warped_image.dtype != np.uint8 or warped_image.ndim != 3 or warped_image.shape[2] != 3:
        raise ValueError("Expected a uint8 BGR rectified image (not binary).")
    if angle is not None and angle not in ANGLES:
        raise ValueError("angle must be None, 0, 90, 180 or 270.")
    if not 1 <= top_k <= 26 or max_mismatches < 0 or max_score_gap < 0 or hole_weight < 0:
        raise ValueError("Invalid recognition/search parameters.")
    if isinstance(words, str):
        raise TypeError("Pass a list of words, or use load_words(path).")
    words = list(dict.fromkeys(w.strip().upper() for w in words if w.strip()))

    rows, cols, cell_map = build_cell_map(grid_data, warped_image.shape)
    normalized_letters = prepare_letters(warped_image, cell_map)
    after_preparation = perf_counter()

    orientation_results = evaluate_orientations(
        normalized_letters, rows, cols, templates, template_holes, words,
        ANGLES if angle is None else (angle,), top_k, hole_weight
    )
    best_angle = max(
        orientation_results,
        key=lambda a: (
            orientation_results[a]["found_count"], orientation_results[a]["mean_score"]
        )
    )
    best = orientation_results[best_angle]
    after_recognition = perf_counter()

    word_results = add_display_status(search_all_words_tolerant(
        best["candidate_map"], words, rows, cols, max_mismatches, max_score_gap
    ))
    after_search = perf_counter()
    candidates = [
        {"row": r, "col": c, "candidates": entries}
        for (r, c), entries in best["candidate_map"].items()
    ]
    result = {
        "rows": rows, "cols": cols,
        "coordinate_space": "T2_rectified_grid", "index_base": 0,
        "source": source or {},
        "rotation": {
            "correction_angle": int(best_angle),
            "automatically_selected": angle is None,
            "orientations": [
                {"angle": int(a), "found_count": o["found_count"],
                 "mean_score": o["mean_score"]}
                for a, o in orientation_results.items()
            ]
        },
        "parameters": {
            "recognition_method": "Template Matching + Holes",
            "template_size": [32, 32], "hole_weight": hole_weight, "top_k": top_k,
            "max_mismatches": max_mismatches, "max_score_gap": max_score_gap,
        },
        "character_grid": best["grid"].tolist(),
        # Use JSON null for failed cells, not nonstandard NaN or a fake score.
        "score_grid": [
            [float(v) if np.isfinite(v) else None for v in row]
            for row in best["scores"]
        ],
        "cells": candidates,
        "word_results": word_results,
        "failed_cells": [list(p) for p, image in normalized_letters.items() if image is None],
        "timing_ms": {
            "preparation": (after_preparation - start) * 1000,
            "recognition_and_orientation": (after_recognition - after_preparation) * 1000,
            "tolerant_search": (after_search - after_recognition) * 1000,
            "total": (after_search - start) * 1000,
        },
    }
    return result


def save_results(result, output_path):
    """Save only when explicitly called; not required for T4 integration."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False, allow_nan=False)
    return output_path


# 7. Optional evaluation against a new ground truth (not needed for runtime).
def load_ground_truth(file_path):
    """Plain text, one row per line; spaces between letters are optional."""
    with Path(file_path).open(encoding="utf-8-sig") as f:
        lines = ["".join(line.split()).upper() for line in f if line.strip()]
    if not lines or any(len(line) != len(lines[0]) for line in lines):
        raise ValueError("Ground truth must be a nonempty rectangular letter grid.")
    if any(ch not in ALPHABET for line in lines for ch in line):
        raise ValueError("Ground truth must contain A-Z only.")
    return np.array([list(line) for line in lines])


def evaluate_result(result, ground_truth):
    """Compute Top-K, confusion matrix and word/path metrics for tests only."""
    truth = np.asarray(ground_truth)
    predicted = np.asarray(result["character_grid"])
    if truth.shape != predicted.shape:
        raise ValueError("Ground truth dimensions must match the T2 grid.")
    labels = ALPHABET + "?"
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    top_hits = [0] * result["parameters"]["top_k"]
    for cell in result["cells"]:
        r, c = cell["row"], cell["col"]
        actual = str(truth[r, c])
        cm[labels.index(actual), labels.index(str(predicted[r, c]))] += 1
        candidates = [entry["letter"] for entry in cell["candidates"]]
        for k in range(1, len(top_hits) + 1):
            top_hits[k - 1] += actual in candidates[:k]

    expected = search_all_words(truth, result["word_results"].keys())
    def path_set(matches):
        paths = [tuple(tuple(p) for p in m["path"]) for m in matches]
        return {min(p, p[::-1]) for p in paths}

    tp = fp = tn = fn = path_tp = path_fp = path_fn = 0
    for word, ref in expected.items():
        actual_paths = path_set(ref["matches"])
        found_paths = path_set(result["word_results"][word]["matches"])
        tp += bool(actual_paths and found_paths)
        fp += bool(not actual_paths and found_paths)
        tn += bool(not actual_paths and not found_paths)
        fn += bool(actual_paths and not found_paths)
        path_tp += len(actual_paths & found_paths)
        path_fp += len(found_paths - actual_paths)
        path_fn += len(actual_paths - found_paths)

    def divide(a, b):
        return a / b if b else None

    return {
        "top_k_accuracy_percent": [100 * hits / truth.size for hits in top_hits],
        "confusion_matrix_labels": list(labels), "confusion_matrix": cm.tolist(),
        "word_metrics": {
            "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "precision": divide(tp, tp + fp), "recall": divide(tp, tp + fn),
            "accuracy": divide(tp + tn, tp + tn + fp + fn),
        },
        "path_metrics": {
            "TP": path_tp, "FP": path_fp, "FN": path_fn,
            "precision": divide(path_tp, path_tp + path_fp),
            "recall": divide(path_tp, path_tp + path_fn),
        }
    }


def print_results(result):
    print(f"Rows: {result['rows']} | Columns: {result['cols']}")
    print("Correction angle:", result["rotation"]["correction_angle"])
    print("Failed cells:", len(result["failed_cells"]))
    print("Recognized grid:")
    for row in result["character_grid"]:
        print(" ".join(row))
    for word, entry in result["word_results"].items():
        print(f"{word}: {entry['display_status']} | Occurrences: {entry['count']}")
        for match in entry["matches"]:
            print(" ", match["start"], "->", match["end"], match["direction"],
                  "|", match["display_status"], "| Mismatches:", match["mismatches"])
    print("Timing (ms):", {k: round(v, 2) for k, v in result["timing_ms"].items()})


def main():
    parser = argparse.ArgumentParser(description="T3: letter recognition and word search")
    parser.add_argument("--image", default="artifacts/t2/images/rectified_grid.png")
    parser.add_argument("--grid-data", default="artifacts/t2/jsons/grid_data.json")
    parser.add_argument("--words", default="Examples/words.txt")
    parser.add_argument("--templates", default=str(DEFAULT_TEMPLATES))
    parser.add_argument("--output", help="Optional output JSON path")
    parser.add_argument("--ground-truth", help="Optional text grid for evaluation")
    parser.add_argument("--angle", type=int, choices=ANGLES, default=None,
                        help="Known correction angle; default tests all four")
    parser.add_argument("--max-mismatches", type=int, default=MAX_MISMATCHES)
    parser.add_argument("--max-score-gap", type=float, default=MAX_SCORE_GAP)
    args = parser.parse_args()

    templates, template_holes = load_templates(args.templates)
    image, grid_data = load_t2_output(args.image, args.grid_data)
    words = load_words(args.words)
    result = run_t3(
        image, grid_data, words, templates, template_holes,
        angle=args.angle, max_mismatches=args.max_mismatches,
        max_score_gap=args.max_score_gap,
        source={"grid_image": args.image, "grid_data": args.grid_data}
    )
    print_results(result)
    if args.ground_truth:
        evaluation = evaluate_result(result, load_ground_truth(args.ground_truth))
        for k, value in enumerate(evaluation["top_k_accuracy_percent"], 1):
            print(f"Top-{k} Accuracy: {value:.2f}%")
        print("Word metrics:", evaluation["word_metrics"])
        print("Path metrics:", evaluation["path_metrics"])
        # Keep ground truth evaluations out of production outputs.
    if args.output:
        print("Saved:", save_results(result, args.output))


if __name__ == "__main__":
    main()
