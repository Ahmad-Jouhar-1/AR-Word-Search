"""Arabic letter recognition and word search."""
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from .B2 import search_free_path
from .T3 import build_cell_map, count_holes, load_words, search_words, unit_vectors


ANGLES = (0, 90, 180, 270)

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
DEFAULT_ARABIC_WORDS = Path("Examples/Arabic/words.txt")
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
    words_path=DEFAULT_ARABIC_WORDS, folder=DEFAULT_ARABIC_TEMPLATES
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

    full_images, full_ranges = [], []
    for letter in ARABIC_ALPHABET:
        start = len(full_images)
        full_images.extend(b1_normalize(im) for im in glyphs[letter].values())
        full_ranges.append((start, len(full_images)))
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
        "full_matrix": unit_vectors(full_images),
        "full_ranges": full_ranges,
        "holes": np.array(holes),
        "groups": groups,
        "names": names,
        "letter_groups": np.array(letter_groups),
        "dot_signatures": np.array([ARABIC_DOTS[letter] for letter in ARABIC_ALPHABET]),
    }


def b1_prepare_letters(image, cell_map, margin=3):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    x1, y1, x2, y2 = next(iter(cell_map.values()))["bounds"]
    size = max(3, round(0.375 * min(x2 - x1, y2 - y1)) | 1)
    background = cv.morphologyEx(gray, cv.MORPH_CLOSE, np.ones((size, size), np.uint8))
    gray = cv.divide(gray, cv.max(background, 12), scale=255)
    letters = {}
    for pos, cell in cell_map.items():
        x1, y1, x2, y2 = cell["bounds"]
        # Isolated marks can extend just outside the nominal lattice cell.
        tile = gray[max(0, y1-margin):min(gray.shape[0], y2+margin),
                    max(0, x1-margin):min(gray.shape[1], x2+margin)]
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


def recognize_b1(letters, resources, angle, *, both=False):
    candidates = {pos: [] for pos in letters}
    valid = [(pos, glyph) for pos, glyph in letters.items() if glyph is not None]
    if not valid:
        return (candidates, candidates) if both else candidates
    bodies, signatures, full = [], [], []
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
        glyph = body.copy()
        for mark in marks:
            glyph |= mark
        full.append(b1_normalize(glyph))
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
    full_scores = cv.gemm(unit_vectors(full), resources["full_matrix"], 1, None, 0, flags=cv.GEMM_2_T)
    full_scores = np.column_stack([full_scores[:, a:b].max(axis=1) for a, b in resources["full_ranges"]])
    scores = .72*family_scores + .28*full_scores - 0.12*dot_errors
    def ranked(values):
        output = {pos: [] for pos in letters}
        best = np.argsort(-values, axis=1, kind="stable")[:, :3]
        for i, (pos, _) in enumerate(valid):
            output[pos] = [
                {"letter": ARABIC_ALPHABET[j],
                 "font": resources["names"][best_templates[i, j]],
                 "score": float(values[i, j]),
                 "body_score": float(family_scores[i, j]),
                 "dot_signature": signatures[i]}
                for j in best[i] if values[i, j] >= .30
            ]
        return output
    return (ranked(scores), ranked(family_scores - .14*dot_errors)) if both else ranked(scores)


def run_b1(image, grid_data, resources, *, angle=None, max_score_gap=0.15, search_mode="straight"):
    """Recognize Arabic in T2 coordinates with the same result format as T3."""
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or not image.size):
        raise ValueError("Expected a nonempty uint8 BGR grid image.")
    if angle not in (None, *ANGLES) or max_score_gap < 0 or search_mode not in ("straight", "free_path"):
        raise ValueError("Invalid B1 options.")
    start = perf_counter()
    rows, cols, cell_map = build_cell_map(grid_data, image.shape)
    letters = b1_prepare_letters(image, cell_map)
    prepared = perf_counter()
    best_key = None
    diagnostics = []
    best_letters = letters
    for margin in (3, 0):
        if margin == 0:
            if best_key[1] == len(resources["words"]):
                break
            letters = b1_prepare_letters(image, cell_map, margin=0)
        for a in ANGLES if angle is None else (angle,):
            for candidates in recognize_b1(letters, resources, a, both=True):
                if search_mode == "free_path":
                    results = search_free_path(candidates, resources["words"], cell_map, 2, max_score_gap)
                else:
                    results = search_words(candidates, resources["words"], rows, cols, 2, max_score_gap)
                exact = sum(any(m["mismatches"] == 0 for m in r["matches"]) for r in results.values())
                found = sum(bool(r["matches"]) for r in results.values())
                scores = [entries[0]["score"] for entries in candidates.values() if entries]
                mean = float(np.mean(scores)) if scores else 0.0
                diagnostics.append({"angle": a, "found_count": found, "exact_count": exact, "mean_score": mean})
                key = (exact+found, found, mean)
                if best_key is None or key > best_key:
                    best_key, best_angle, best_candidates, best_results = key, a, candidates, results
                    best_letters = letters
    recognized = perf_counter()
    results = best_results
    letters = best_letters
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
            "dot_weight": 0.12,
            "top_k": 3,
            "max_mismatches": 2,
            "max_score_gap": max_score_gap,
            "search_mode": search_mode,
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
