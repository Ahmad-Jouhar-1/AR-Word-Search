"""B1 and the image pipeline from Notebooks/build_b1.ipynb."""
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .T1 import fit_preview, motion_quality, preprocess
from .T2 import detect_grid
from .T3 import ANGLES, build_cell_map, count_holes, load_words, run_t3, search_words, unit_vectors

cv = cv2


ARABIC_ALPHABET = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
ARABIC_GROUPS = (
    "ا",
    "بتث",
    "جحخ",
    "دذ",
    "رز",
    "سش",
    "صض",
    "طظ",
    "عغ",
    "ف",
    "ق",
    "ك",
    "ل",
    "م",
    "ن",
    "ه",
    "و",
    "ي",
)
DEFAULT_ARABIC_TEMPLATES = Path("artifacts/b1/templates_final")
# Dot counts in (above, inside, below) order. Kaf has a small interior mark.
ARABIC_DOTS = dict.fromkeys(ARABIC_ALPHABET, (0, 0, 0))
ARABIC_DOTS.update({letter: (1, 0, 0) for letter in "خذزضظغفن"})
ARABIC_DOTS.update({letter: (2, 0, 0) for letter in "تق"})
ARABIC_DOTS.update({letter: (3, 0, 0) for letter in "ثش"})
ARABIC_DOTS.update({"ب": (0, 0, 1), "ي": (0, 0, 2), "ج": (0, 1, 0), "ك": (0, 1, 0)})


def b1_normalize(mask):
    x, y, w, h = cv.boundingRect(mask)
    if not w or not h:
        return None
    scale = 24 / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = np.zeros((32, 32), np.uint8)
    ox, oy = (32 - nw) // 2, (32 - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = cv.resize(
        mask[y : y + h, x : x + w], (nw, nh), interpolation=cv.INTER_NEAREST
    )
    return canvas


def b1_split_glyph(mask):
    """Keep the main body and the nearby disconnected marks."""
    _, labels, stats, centers = cv.connectedComponentsWithStats(mask, connectivity=8)
    h, w = mask.shape
    valid = [
        i
        for i, (x, y, bw, bh, area) in enumerate(stats)
        if i and bw <= 0.85 * w and bh <= 0.85 * h and area >= 2
    ]
    if not valid:
        return None
    main = max(valid, key=lambda i: stats[i, cv.CC_STAT_AREA])
    x, y, bw, bh, area = stats[main]
    if area < 0.008 * w * h:
        return None
    body = (labels == main).astype(np.uint8) * 255
    marks = []
    for i in valid:
        if i == main:
            continue
        dx, dy, dw, dh, da = stats[i]
        cx, cy = centers[i]
        if (
            max(2, 0.008 * area) <= da <= 0.45 * area
            and x - 0.12 * w <= cx <= x + bw + 0.12 * w
            and y - 0.22 * h <= cy <= y + bh + 0.22 * h
            and max(dw, dh) <= 0.34 * max(w, h)
        ):
            marks.append((labels == i).astype(np.uint8) * 255)
    return body, marks


def b1_dot_signature(body, marks):
    """Count isolated or touching dots relative to the upright body."""
    counts = [0, 0, 0]
    for mark in marks:
        x, y, w, h = cv.boundingRect(mark)
        bx, by, bw, bh = cv.boundingRect(body)
        center = y + (h - 1) / 2
        position = 0 if center < by + 0.27 * bh else 2 if center > by + bh - 1 else 1
        dot = mark[y : y + h, x : x + w] > 0
        # Joined dots form a wide pair or a triangle with a narrower top.
        ratio = w / h
        count = 1
        if position != 1:
            if ratio >= 1.4:
                count = 2
            elif 0.75 <= ratio and h >= 4 and dot.sum() >= 12:
                top = dot[: h // 2].mean()
                bottom = dot[-(h // 2) :].mean()
                if bottom > 1.4 * top:
                    count = 3
        counts[position] += count
    return tuple(min(3, count) for count in counts)


def load_b1_templates(folder=DEFAULT_ARABIC_TEMPLATES):
    """Load each letter's glyphs and normalized body templates from the index."""
    folder = Path(folder)
    glyphs, templates, holes = {}, {}, {}

    for item in json.loads(
        (folder / "templates_index.json").read_text(encoding="utf-8")
    ):
        letter, name = item["letter"], item["name"]
        # imdecode also supports Windows paths containing Arabic letters.
        image = cv.imdecode(
            np.frombuffer((folder / item["path"]).read_bytes(), dtype=np.uint8),
            cv.IMREAD_GRAYSCALE,
        )
        if image is None or image.shape != (80, 80):
            raise ValueError(f"Invalid Arabic template: {item['path']}")
        if name in glyphs.get(letter, {}):
            raise ValueError(f"Duplicate template: {letter}/{name}")
        mask = cv.threshold(image, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)[1]
        split = b1_split_glyph(mask)
        if split is None:
            raise ValueError(f"Empty Arabic template: {item['path']}")
        body, _ = split
        normalized = b1_normalize(body)
        hole_count = int(item["holes"])
        if count_holes(normalized) != hole_count:
            raise ValueError(f"Incorrect hole count: {item['path']}")
        glyphs.setdefault(letter, {})[name] = image
        templates.setdefault(letter, {})[name] = normalized
        holes.setdefault(letter, {})[name] = hole_count

    if set(templates) != set(ARABIC_ALPHABET):
        raise ValueError("Templates must cover all 28 Arabic letters.")
    return glyphs, templates, holes


def load_b1_resources(
    words_path=Path("Examples/Arabic/ar_words.txt"), folder=DEFAULT_ARABIC_TEMPLATES
):
    glyphs, templates, template_holes = load_b1_templates(folder)
    images, groups, names, holes = [], [], [], []

    for group in ARABIC_GROUPS:
        start = len(images)
        for letter in group:
            for name, image in templates[letter].items():
                images.append(image)
                names.append(name)
                holes.append(template_holes[letter][name])
        groups.append((group, start, len(images)))

    words = load_words(words_path)
    if any(not set(word) <= set(ARABIC_ALPHABET) for word in words):
        raise ValueError("Arabic words must use the 28 isolated letters.")
    letter_groups = [
        next(i for i, (group, _, _) in enumerate(groups) if letter in group)
        for letter in ARABIC_ALPHABET
    ]
    return {
        "language": "ar",
        "words": words,
        "glyphs": glyphs,
        "matrix": unit_vectors(images),
        "holes": np.array(holes),
        "groups": groups,
        "names": names,
        "letter_groups": np.array(letter_groups),
        "dot_signatures": np.array([ARABIC_DOTS[letter] for letter in ARABIC_ALPHABET]),
    }


def b1_prepare_letters(image, cell_map):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    x1, y1, x2, y2 = next(iter(cell_map.values()))["bounds"]
    size = max(3, round(0.375 * min(x2 - x1, y2 - y1)) | 1)
    background = cv.morphologyEx(gray, cv.MORPH_CLOSE, np.ones((size, size), np.uint8))
    gray = cv.divide(gray, cv.max(background, 12), scale=255)
    letters = {}
    for pos, cell in cell_map.items():
        x1, y1, x2, y2 = cell["bounds"]
        tile = gray[y1:y2, x1:x2]
        threshold, otsu_mask = cv.threshold(
            tile, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU
        )
        # A stricter ink threshold separates dots that touch due to blur.
        minimum = float(tile.min())
        threshold = max(
            threshold - 0.40 * (255 - threshold), minimum + 0.35 * (threshold - minimum)
        )
        mask = cv.threshold(tile, max(0, threshold), 255, cv.THRESH_BINARY_INV)[1]
        if cv.countNonZero(mask) < 0.60 * cv.countNonZero(otsu_mask):
            mask = otsu_mask
        letters[pos] = b1_split_glyph(mask)
    return letters


def recognize_b1(letters, resources, angle):
    candidates = {pos: [] for pos in letters}
    valid = [(pos, glyph) for pos, glyph in letters.items() if glyph is not None]
    if not valid:
        return candidates
    bodies, signatures = [], []
    rotation = {
        90: cv.ROTATE_90_CLOCKWISE,
        180: cv.ROTATE_180,
        270: cv.ROTATE_90_COUNTERCLOCKWISE,
    }.get(angle)
    for _, (body, marks) in valid:
        if rotation is not None:
            body = cv.rotate(body, rotation)
            marks = [cv.rotate(mark, rotation) for mark in marks]
        signatures.append(b1_dot_signature(body, marks))
        bodies.append(b1_normalize(body))
    body_scores = cv.gemm(
        unit_vectors(bodies), resources["matrix"], 1, None, 0, flags=cv.GEMM_2_T
    )
    body_scores -= 0.10 * np.abs(
        np.array([count_holes(b) for b in bodies])[:, None] - resources["holes"]
    )
    # First score body families in one batch, then classify by dot signature.
    best_templates = np.column_stack(
        [
            start + np.argmax(body_scores[:, start:end], axis=1)
            for _, start, end in resources["groups"]
        ]
    )[:, resources["letter_groups"]]
    family_scores = np.take_along_axis(body_scores, best_templates, axis=1)
    dot_errors = np.abs(np.array(signatures)[:, None, :] - resources["dot_signatures"]).sum(
        axis=2
    )
    scores = family_scores - 0.14 * dot_errors
    best = np.argsort(-scores, axis=1, kind="stable")[:, :3]
    for i, (pos, _) in enumerate(valid):
        candidates[pos] = [
            {
                "letter": ARABIC_ALPHABET[j],
                "font": resources["names"][best_templates[i, j]],
                "score": float(scores[i, j]),
                "body_score": float(family_scores[i, j]),
                "dot_signature": signatures[i],
            }
            for j in best[i]
        ]
    return candidates


def run_b1(image, grid_data, resources, *, angle=None, max_score_gap=0.15):
    """Recognize Arabic in T2 coordinates with the same result format as T3."""
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or not image.size):
        raise ValueError("Expected a nonempty uint8 BGR grid image.")
    if angle not in (None, *ANGLES) or max_score_gap < 0:
        raise ValueError("Invalid B1 options.")
    start = perf_counter()
    rows, cols, cell_map = build_cell_map(grid_data, image.shape)
    letters = b1_prepare_letters(image, cell_map)
    prepared = perf_counter()
    best_key = None
    diagnostics = []
    for a in ANGLES if angle is None else (angle,):
        candidates = recognize_b1(letters, resources, a)
        exact = search_words(candidates, resources["words"], rows, cols, 0, 0)
        found = sum(result["count"] > 0 for result in exact.values())
        scores = [entries[0]["score"] for entries in candidates.values() if entries]
        mean = float(np.mean(scores)) if scores else 0.0
        diagnostics.append({"angle": a, "found_count": found, "mean_score": mean})
        if best_key is None or (found, mean) > best_key:
            best_key, best_angle, best_candidates = (found, mean), a, candidates
    recognized = perf_counter()
    results = search_words(
        best_candidates, resources["words"], rows, cols, 2, max_score_gap
    )
    grid = [["?"] * cols for _ in range(rows)]
    scores = [[None] * cols for _ in range(rows)]
    for (r, c), entries in best_candidates.items():
        if entries:
            grid[r][c], scores[r][c] = entries[0]["letter"], entries[0]["score"]
    finished = perf_counter()
    return {
        "rows": rows,
        "cols": cols,
        "coordinate_space": "T2_rectified_grid",
        "language": "ar",
        "index_base": 0,
        "rotation": {
            "correction_angle": best_angle,
            "automatically_selected": angle is None,
            "orientations": diagnostics,
        },
        "source": {},
        "parameters": {
            "recognition_method": "Body template matching + dot count and position",
            "template_size": [32, 32],
            "hole_weight": 0.10,
            "dot_weight": 0.14,
            "top_k": 3,
            "max_mismatches": 2,
            "max_score_gap": max_score_gap,
            "input_mode": "bgr",
        },
        "character_grid": grid,
        "score_grid": scores,
        "cells": [
            {"row": r, "col": c, "candidates": entries}
            for (r, c), entries in best_candidates.items()
        ],
        "word_results": results,
        "failed_cells": [list(p) for p, v in letters.items() if v is None],
        "timing_ms": {
            "preparation": (prepared - start) * 1000,
            "recognition_and_orientation": (recognized - prepared) * 1000,
            "tolerant_search": (finished - recognized) * 1000,
            "total": (finished - start) * 1000,
        },
    }


def process_pipeline(frame, previous_motion_gray=None, *,
                     t3_resources=None):

    pipeline_start = perf_counter()

    # ==========================================
    # T1 — Preprocessing
    # ==========================================

    t1_start = perf_counter()

    small = fit_preview(frame, 1280, 1280)

    motion_gray, motion, sharpness, motion_blur = motion_quality(
        small, previous_motion_gray
    )

    gray, normalized, binary = preprocess(
        small, motion_blur
    )

    t1_ms = (perf_counter() - t1_start) * 1000

    # ==========================================
    # T2 — Grid Detection
    # ==========================================

    t2_start = perf_counter()

    grid = detect_grid(frame, small, binary)

    t2_ms = (perf_counter() - t2_start) * 1000

    # ==========================================
    # T3 — Letter Recognition and Word Search
    # ==========================================

    recognition = None
    t3_ms = 0.0

    if grid is not None and t3_resources is not None:

        t3_start = perf_counter()

        if t3_resources.get("language") == "ar":
            recognition = run_b1(grid["dst"], grid, t3_resources)
        else:
            recognition = run_t3(
                warped_image=grid["dst"],
                grid_data=grid,
                words=t3_resources["words"],
                templates=t3_resources["templates"],
                template_holes=t3_resources["template_holes"],
                input_mode="bgr"
            )

        t3_ms = (perf_counter() - t3_start) * 1000

    # ==========================================
    # T4 — Tracking and Robustness
    # To be integrated
    # ==========================================

    # ==========================================
    # T5 — AR Projection
    # To be integrated
    # ==========================================

    total_ms = (perf_counter() - pipeline_start) * 1000

    return {
        "t1": {
            "image": frame,
            "small": small,
            "gray": gray,
            "normalized": normalized,
            "binary": binary,
            "motion_gray": motion_gray,
            "motion": motion,
            "sharpness": sharpness,
            "motion_blur": motion_blur
        },

        "t2": grid,

        "t3": recognition,

        "timings_ms": {
            "T1": t1_ms,
            "T2": t2_ms,
            "T3": t3_ms,
            "Total": total_ms
        }
    }
