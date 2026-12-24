"""Recognition and word search"""
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np


ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

ANGLES = (0, 90, 180, 270)

DEFAULT_TEMPLATES = Path("artifacts/t3/templates_final")

DIRECTIONS = dict(
    UP=(-1, 0),
    DOWN=(1, 0),
    LEFT=(0, -1),
    RIGHT=(0, 1),
    UP_LEFT=(-1, -1),
    UP_RIGHT=(-1, 1),
    DOWN_LEFT=(1, -1),
    DOWN_RIGHT=(1, 1)
)


def load_templates(folder=DEFAULT_TEMPLATES):
    folder = Path(folder)
    templates, holes = {}, {}

    for item in json.loads(
        (folder / "templates_index.json").read_text(encoding="utf-8")
    ):
        letter, name = item["letter"], item["name"]
        image = cv.imdecode(np.fromfile(folder / item["path"], dtype=np.uint8), cv.IMREAD_GRAYSCALE)

        if (image is None or image.shape != (32, 32)
                or not np.all((image == 0) | (image == 255))
                or not np.any(image) or np.all(image)):
            raise ValueError(f"Invalid template: {item['path']}")

        if name in templates.get(letter, {}):
            raise ValueError(f"Duplicate template: {letter}/{name}")

        templates.setdefault(letter, {})[name] = image
        holes.setdefault(letter, {})[name] = int(item["holes"])

    if set(templates) != set(ALPHABET):
        raise ValueError("Templates must cover A-Z.")

    return templates, holes


def load_words(path):
    return [
        w.strip().upper()
        for w in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if w.strip()
    ]


def build_cell_map(grid_data, image_shape):
    rows, cols = int(grid_data["rows"]), int(grid_data["cols"])
    height, width = image_shape[:2]

    cells = grid_data["cells"]

    if isinstance(cells, dict):
        cells = cells.values()

    cell_map = {}

    for cell in cells:
        r, c = int(cell["row"]), int(cell["col"])
        x1, y1, x2, y2 = map(int, cell["bounds"])

        if not (
            0 <= r < rows
            and 0 <= c < cols
            and 0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
        ) or (r, c) in cell_map:
            raise ValueError(f"Invalid T2 cell: {(r, c)}")

        cell_map[r, c] = {
            "bounds": (x1, y1, x2, y2)
        }

    if rows <= 0 or cols <= 0 or len(cell_map) != rows * cols:
        raise ValueError("Incomplete T2 grid.")

    return rows, cols, cell_map


def prepare_letters(image, cell_map, input_mode="bgr", *,
                    background_kernel=15, allow_border=True, bank=None):
    """Extract normalized glyphs; binary mode expects white ink on black."""

    if not isinstance(background_kernel, (int, np.integer)) or background_kernel < 0:
        raise ValueError("background_kernel must be a nonnegative integer.")

    if input_mode == "binary":
        if image.ndim != 2 or not np.all((image == 0) | (image == 255)):
            raise ValueError("Binary mode requires a single-channel 0/255 image.")
        binary = image

    elif input_mode == "bgr":
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("BGR mode requires a color image.")
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

        # Local paper brightness on the full-resolution rectified grid.
        # A kernel of 0 keeps the original per-cell Otsu input.
        if background_kernel:
            kernel = cv.getStructuringElement(
                cv.MORPH_RECT, (background_kernel, background_kernel)
            )
            background = cv.morphologyEx(gray, cv.MORPH_CLOSE, kernel)
            gray = cv.divide(gray, cv.max(background, 12), scale=255)

    else:
        raise ValueError("Unknown input mode.")

    letters = {}

    for pos, cell in sorted(cell_map.items()):
        x1, y1, x2, y2 = cell["bounds"]

        mask = (
            binary[y1:y2, x1:x2]
            if input_mode == "binary"
            else cv.threshold(
                gray[y1:y2, x1:x2],
                0, 255,
                cv.THRESH_BINARY_INV + cv.THRESH_OTSU
            )[1]
        )

        n, labels, stats, _ = cv.connectedComponentsWithStats(
            mask, connectivity=8
        )

        h, w = mask.shape

        if allow_border:
            # A displaced letter may touch a cell edge. Reject long frame
            # or shadow components and tiny fragments using relative sizes.
            valid = [
                i for i, (x, y, bw, bh, area) in enumerate(stats)
                if i and bw <= 0.85 * w and bh <= 0.85 * h
                and area >= 0.008 * w * h
            ]
        else:
            valid = [
                i for i, (x, y, bw, bh, area) in enumerate(stats)
                if i and x > 0 and y > 0
                and x + bw < w and y + bh < h
            ]

        letters[pos] = None

        if not valid:
            continue

        best = max(valid, key=lambda i: stats[i, cv.CC_STAT_AREA])

        x, y, bw, bh, _ = stats[best]

        cropped = (
            labels[y:y+bh, x:x+bw] == best
        ).astype(np.uint8) * 255

        scale = 24 / max(bw, bh)

        nw, nh = max(1, round(bw * scale)), max(1, round(bh * scale))

        resized = cv.resize(
            cropped, (nw, nh),
            interpolation=cv.INTER_NEAREST
        )

        canvas = np.zeros((32, 32), np.uint8)

        ox, oy = (32 - nw) // 2, (32 - nh) // 2

        canvas[oy:oy+nh, ox:ox+nw] = resized

        letters[pos] = canvas

    return letters


def count_holes(image):
    contours, hierarchy = cv.findContours(
        image.copy(), cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        return 0

    parents = hierarchy[0, :, 3]
    holes = 0

    for parent in parents:
        depth = 0

        while parent != -1:
            depth += 1
            parent = parents[parent]

        holes += depth % 2

    return holes


def unit_vectors(images):
    """Center and L2-normalize flattened images for normalized correlation."""

    a = np.asarray(images, dtype=np.float32).reshape(len(images), -1)

    a -= a.mean(axis=1, keepdims=True)

    norm = np.linalg.norm(a, axis=1, keepdims=True)

    return np.divide(
        a, norm,
        out=np.zeros_like(a),
        where=norm != 0
    )


def prepare_template_bank(templates, template_holes):
    """Build the normalized reference matrix once, before a video loop."""

    images, names, holes, groups = [], [], [], []

    for letter, variants in templates.items():
        start = len(images)

        for name, image in variants.items():
            images.append(image)
            names.append((letter, name))
            holes.append(template_holes[letter][name])

        if len(images) > start:
            groups.append((start, len(images)))

    return unit_vectors(images), names, np.array(holes), groups


def recognize_grid(letters, bank, angle, top_k=3, hole_weight=0.10):
    matrix, names, reference_holes, groups = bank

    candidates = {pos: [] for pos in letters}

    valid = [
        (pos, image)
        for pos, image in letters.items()
        if image is not None
    ]

    if not valid:
        return candidates

    # Rotation correction
    rotated = [
        np.rot90(image, -(angle // 90)).copy()
        for _, image in valid
    ]

    # Prepare input vectors
    vectors = unit_vectors(rotated)

    # Batched normalized cross-correlation
    similarity = np.clip(
        cv.gemm(vectors, matrix, 1, None, 0, flags=cv.GEMM_2_T),
        -1.0,
        1.0
    )

    # Holes feature
    input_holes = np.array([
        count_holes(image) for image in rotated
    ])

    scores = similarity - hole_weight * np.abs(
        input_holes[:, None] - reference_holes
    )

    # Select the best template for each distinct letter
    for i, (pos, _) in enumerate(valid):

        best = [
            start + int(np.argmax(scores[i, start:end]))
            for start, end in groups
        ]

        best.sort(key=lambda j: scores[i, j], reverse=True)

        candidates[pos] = [
            {
                "letter": names[j][0],
                "font": names[j][1],
                "score": float(scores[i, j])
            }
            for j in best[:top_k] if scores[i, j] >= 0.30
        ]

    return candidates


def search_words(candidates, words, rows, cols,
                 max_mismatches=2, max_score_gap=0.07):

    # Preselect valid alternatives once rather than in every search path.
    allowed = {}

    for pos, entries in candidates.items():
        allowed[pos] = {}

        for rank, entry in enumerate(entries, 1):
            gap = entries[0]["score"] - entry["score"]

            if gap <= max_score_gap and (rank == 1 or max_mismatches > 0):
                allowed[pos][entry["letter"]] = {
                    "letter": entry["letter"],
                    "predicted": entries[0]["letter"],
                    "rank": rank,
                    "score": entry["score"],
                    "score_gap": gap,
                    "mismatch": int(rank > 1)
                }

    results = {}

    for word in words:
        matches = []

        if word:
            for (r, c), options in allowed.items():

                if word[0] not in options:
                    continue

                for direction, (dr, dc) in DIRECTIONS.items():

                    end = (
                        r + (len(word)-1)*dr,
                        c + (len(word)-1)*dc
                    )

                    if not (0 <= end[0] < rows and 0 <= end[1] < cols):
                        continue

                    path, corrections = [], []

                    for k, letter in enumerate(word):
                        pos = (r + k*dr, c + k*dc)

                        entry = allowed.get(pos, {}).get(letter)

                        if entry is None:
                            break

                        if entry["mismatch"]:
                            corrections.append({
                                "position": pos,
                                **entry
                            })

                            if len(corrections) > max_mismatches:
                                break

                        path.append(pos)

                    if len(path) == len(word):
                        matches.append({
                            "word": word,
                            "start": path[0],
                            "end": path[-1],
                            "direction": direction,
                            "path": path,
                            "mismatches": len(corrections),
                            "corrections": corrections,
                            "match_type": "Tolerant" if corrections else "Exact",
                            "display_status": "Found with Doubt" if corrections else "Found"
                        })

        matches.sort(
            key=lambda m: (
                m["mismatches"],
                sum(c["score_gap"] for c in m["corrections"])
            )
        )

        unique = {}

        for m in matches:
            path = tuple(m["path"])
            unique.setdefault(min(path, path[::-1]), m)

        matches = list(unique.values())
        if any(m["mismatches"] == 0 for m in matches):
            matches = [m for m in matches if m["mismatches"] == 0]

        display = (
            "Not Found" if not matches
            else "Found" if matches[0]["mismatches"] == 0
            else "Found with Doubt"
        )

        results[word] = {
            "status": "Found" if matches else "Not Found",
            "count": len(matches),
            "matches": matches,
            "display_status": display
        }

    return results


def run_t3(warped_image, grid_data, words, templates, template_holes, *,
           angle=None, hole_weight=0.10, top_k=3,
           max_mismatches=2, max_score_gap=0.07,
           source=None, input_mode="bgr",
           background_kernel=15, allow_border=True, bank=None):

    """Return T3 results in T2 cell coordinates; does not write files."""

    start = perf_counter()

    if (not isinstance(warped_image, np.ndarray)
            or warped_image.size == 0
            or warped_image.dtype != np.uint8):
        raise ValueError("Expected a nonempty uint8 grid image.")

    if (angle not in (None, *ANGLES)
            or not 1 <= top_k <= 26
            or max_mismatches < 0
            or max_score_gap < 0
            or hole_weight < 0):
        raise ValueError("Invalid T3 parameters.")

    if isinstance(words, str):
        raise TypeError("Pass a list of words, not a file path.")

    words = list(dict.fromkeys(
        w.strip().upper() for w in words if w.strip()
    ))

    rows, cols, cell_map = build_cell_map(
        grid_data, warped_image.shape
    )

    letters = prepare_letters(
        warped_image, cell_map, input_mode,
        background_kernel=background_kernel, allow_border=allow_border
    )

    if bank is None:
        bank = prepare_template_bank(templates, template_holes)

    prepared = perf_counter()

    best_key, best_angle, best_candidates, diagnostics = (
        None, None, None, []
    )

    for a in ANGLES if angle is None else (angle,):

        candidates = recognize_grid(
            letters, bank, a, top_k, hole_weight
        )

        exact = search_words(
            candidates, words, rows, cols, 0, 0
        )

        found = sum(m["count"] > 0 for m in exact.values())

        scores = [
            v[0]["score"]
            for v in candidates.values() if v
        ]

        mean = float(np.mean(scores)) if scores else 0.0

        diagnostics.append({
            "angle": a,
            "found_count": found,
            "mean_score": mean
        })

        if best_key is None or (found, mean) > best_key:
            best_key, best_angle, best_candidates = (
                (found, mean), a, candidates
            )

    recognized = perf_counter()

    results = search_words(
        best_candidates,
        words,
        rows,
        cols,
        max_mismatches,
        max_score_gap
    )

    finished = perf_counter()

    grid = [["?"] * cols for _ in range(rows)]
    scores = [[None] * cols for _ in range(rows)]

    for (r, c), v in best_candidates.items():
        if v:
            grid[r][c], scores[r][c] = (
                v[0]["letter"], v[0]["score"]
            )

    return {
        "rows": rows,
        "cols": cols,
        "coordinate_space": "T2_rectified_grid",
        "index_base": 0,

        "source": source or {},

        "rotation": {
            "correction_angle": best_angle,
            "automatically_selected": angle is None,
            "orientations": diagnostics
        },

        "parameters": {
            "recognition_method": "Template Matching + Holes",
            "template_size": [32, 32],
            "hole_weight": hole_weight,
            "top_k": top_k,
            "max_mismatches": max_mismatches,
            "max_score_gap": max_score_gap,
            "input_mode": input_mode,
            "background_kernel": background_kernel,
            "allow_border": allow_border
        },

        "character_grid": grid,
        "score_grid": scores,

        "cells": [
            {
                "row": r,
                "col": c,
                "candidates": v
            }
            for (r, c), v in best_candidates.items()
        ],

        "word_results": results,

        "failed_cells": [
            list(p) for p, v in letters.items()
            if v is None
        ],

        "timing_ms": {
            "preparation": (prepared-start)*1000,
            "recognition_and_orientation": (recognized-prepared)*1000,
            "tolerant_search": (finished-recognized)*1000,
            "total": (finished-start)*1000
        }
    }


def save_results(result, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    return path


def format_word_results(word_results):
    output = []

    for word, result in word_results.items():

        if not result["matches"]:

            output.append({
                "word": word,
                "found": False,
                "uncertain": False,
                "start": None,
                "direction": None,
                "path": []
            })

            continue

        for match in result["matches"]:

            output.append({
                "word": word,
                "found": True,
                "uncertain": match["display_status"] == "Found with Doubt",
                "start": tuple(match["start"]),
                "direction": DIRECTIONS[match["direction"]],
                "path": [
                    tuple(position)
                    for position in match["path"]
                ]
            })

    return output
