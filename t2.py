from itertools import combinations

import cv2 as cv
import numpy as np


# 1. Contour candidates
def find_candidates(binary):
    contours, _ = cv.findContours(binary, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        if cv.contourArea(contour) < 0.005 * binary.size:
            continue
        perimeter = cv.arcLength(contour, True)
        approx = cv.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv.isContourConvex(approx):
            candidates.append(approx)
    return contours, candidates


# 2. Hough line filtering and pairing
def line_angle(line):
    x1, y1, x2, y2 = line.ravel()
    return np.arctan2(y2 - y1, x2 - x1) % np.pi


def angle_difference(a, b):
    diff = abs(a - b)
    return min(diff, np.pi - diff)


def line_pairs(lines, binary):
    pairs = []
    min_distance = 0.14 * min(binary.shape)
    if lines is None:
        return pairs
    for l1, l2 in combinations(lines, 2):
        a1 = line_angle(l1)
        a2 = line_angle(l2)
        if angle_difference(a1, a2) > np.deg2rad(25):
            continue
        p1 = l1.reshape(2, 2).mean(axis=0)
        p2 = l2.reshape(2, 2).mean(axis=0)
        normal = np.array([-np.sin(a1), np.cos(a1)])
        distance = abs(np.dot(p2 - p1, normal))
        if distance < min_distance:
            continue
        pairs.append((l1, l2))
    return pairs


def remove_duplicate_lines(lines, angle_threshold=3, distance_threshold=3):
    if lines is None:
        return None
    lines = np.asarray(lines).reshape(-1, 4)
    lengths = np.linalg.norm(lines[:, 2:4] - lines[:, 0:2], axis=1)
    indices = np.argsort(lengths)[::-1]
    unique_lines = []
    for i in indices:
        line = lines[i]
        angle = line_angle(line)
        midpoint = line.reshape(2, 2).mean(axis=0)
        duplicate = False
        for other in unique_lines:
            other_angle = line_angle(other)
            diff = angle_difference(angle, other_angle)
            if diff > np.deg2rad(angle_threshold):
                continue
            other_midpoint = other.reshape(2, 2).mean(axis=0)
            normal = np.array([-np.sin(other_angle), np.cos(other_angle)])
            distance = abs(np.dot(midpoint - other_midpoint, normal))
            if distance < distance_threshold:
                duplicate = True
                break
        if not duplicate:
            unique_lines.append(line)
    return np.asarray(unique_lines, dtype=np.int32)


# 3. Hough quadrilateral candidates
def side_support(line, p1, p2):
    edge = p2 - p1
    length = np.linalg.norm(edge)
    if length < 1:
        return 0.0
    direction = edge / length
    endpoints = line.reshape(2, 2)
    positions = (endpoints - p1) @ direction
    overlap = max(0, min(length, positions.max()) - max(0, positions.min()))
    return overlap / length


def find_hough_candidates(binary, lines, max_candidates=40):
    lines = remove_duplicate_lines(lines)
    if lines is None or len(lines) < 4:
        return []
    pairs = line_pairs(lines, binary)
    if len(pairs) < 2:
        return []

    h, w = binary.shape
    line_indices = {tuple(line.ravel()): i for i, line in enumerate(lines)}
    pair_indices = np.array([
        [line_indices[tuple(l1.ravel())], line_indices[tuple(l2.ravel())]]
        for l1, l2 in pairs
    ])
    angles = np.array([line_angle(line) for line in lines])

    endpoints = lines.reshape(-1, 2, 2)
    homogeneous = np.concatenate(
        [endpoints.astype(np.float64), np.ones((len(lines), 2, 1))],
        axis=2
    )
    equations = np.cross(homogeneous[:, 0], homogeneous[:, 1])
    cross_points = np.cross(equations[:, None, :], equations[None, :, :])
    denominator = cross_points[:, :, 2]
    intersections = np.full((len(lines), len(lines), 2), np.nan)
    np.divide(
        cross_points[:, :, :2],
        denominator[:, :, None],
        out=intersections,
        where=np.abs(denominator[:, :, None]) >= 1e-6
    )

    i, j = np.triu_indices(len(pairs), k=1)
    a = pair_indices[i, 0]
    b = pair_indices[i, 1]
    c = pair_indices[j, 0]
    d = pair_indices[j, 1]
    diff = np.abs(angles[a] - angles[c])
    diff = np.minimum(diff, np.pi - diff)
    valid = diff >= np.deg2rad(40)
    a, b, c, d = (a[valid], b[valid], c[valid], d[valid])

    points = np.stack([
        intersections[a, c],
        intersections[a, d],
        intersections[b, d],
        intersections[b, c]
    ], axis=1)
    valid = (
        np.isfinite(points).all(axis=(1, 2)) &
        (points[:, :, 0] >= 0).all(axis=1) &
        (points[:, :, 0] < w).all(axis=1) &
        (points[:, :, 1] >= 0).all(axis=1) &
        (points[:, :, 1] < h).all(axis=1)
    )
    points = points[valid]
    a, b, c, d = (a[valid], b[valid], c[valid], d[valid])
    candidates = []

    for pts, ia, ib, ic, id_ in zip(points, a, b, c, d):
        pts = np.float32(pts)
        approx = pts.reshape(4, 1, 2)
        if cv.contourArea(approx) < 0.005 * binary.size:
            continue
        if not cv.isContourConvex(approx):
            continue
        supports = [
            side_support(lines[ia], pts[0], pts[1]),
            side_support(lines[id_], pts[1], pts[2]),
            side_support(lines[ib], pts[2], pts[3]),
            side_support(lines[ic], pts[3], pts[0])
        ]
        if min(supports) < 0.20:
            continue
        score = np.mean(supports)
        candidates.append((score, approx))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [approx for score, approx in candidates[:max_candidates]]


# 4. Corner ordering and perspective transform
def order_corners(approx):
    points = np.float32(approx).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ring = points[np.argsort(angles)]
    start = np.lexsort((ring[:, 0], ring[:, 1], ring.sum(axis=1)))[0]
    ring = np.roll(ring, -start, axis=0)
    return ring[[0, 1, 3, 2]].copy()


def rectify(img, pts1, width, height, interpolation=cv.INTER_LINEAR):
    pts2 = np.float32([[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]])
    M = cv.getPerspectiveTransform(pts1, pts2)
    dst = cv.warpPerspective(img, M, (width, height), flags=interpolation)
    return dst, M


# 5. Grid validation
def letter_ink(binary):
    ink = binary > 0
    margin = max(1, round(0.018 * min(ink.shape)))
    ink[:margin] = ink[-margin:] = False
    ink[:, :margin] = ink[:, -margin:] = False
    long_rows = ink.mean(axis=1) > 0.75
    long_cols = ink.mean(axis=0) > 0.75
    ink[long_rows, :] = False
    ink[:, long_cols] = False
    return ink


def count_periods(profile):
    position = (np.arange(profile.size) + 0.5) / profile.size
    counts = np.arange(8, 17)
    scores = []
    for count in counts:
        weights = -np.cos(2 * np.pi * count * position)
        scores.append(np.dot(profile, weights) / max(1, profile.sum()))
    best = int(np.argmax(scores))
    return int(counts[best]), float(scores[best])


def choose_grid(binary, candidates):
    best = None
    for approx in candidates:
        corners = order_corners(approx)
        preview, _ = rectify(binary, corners, 320, 320, cv.INTER_NEAREST)
        ink = letter_ink(preview)
        rows, row_score = count_periods(ink.sum(axis=1))
        cols, col_score = count_periods(ink.sum(axis=0))
        if min(row_score, col_score) < 0.22:
            continue

        occupied = 0
        for r in range(rows):
            for c in range(cols):
                y1, y2 = (round((r + t) * 320 / rows) for t in (0.18, 0.82))
                x1, x2 = (round((c + t) * 320 / cols) for t in (0.18, 0.82))
                density = ink[y1:y2, x1:x2].mean()
                occupied += int(0.025 < density < 0.88)

        coverage = occupied / (rows * cols)
        score = min(row_score, col_score) * coverage
        if coverage >= 0.82 and (best is None or score > best["score"]):
            best = dict(corners=corners, coverage=coverage, rows=rows,
                        cols=cols, score=score, ink=ink)
    return best


# 6. Full-resolution rectification and cell map
def rectify_full_image(image, small, best, binary, cell_size=40):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    ratio = np.float32([image.shape[1] / small.shape[1], image.shape[0] / small.shape[0]])
    pts1 = (best["corners"] + 0.5) * ratio - 0.5
    criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    pts1 = cv.cornerSubPix(gray, pts1, (4, 4), (-1, -1), criteria)

    width = best["cols"] * cell_size
    height = best["rows"] * cell_size
    dst, M = rectify(image, pts1, width, height)

    sx, sy = ratio
    S = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]], dtype=np.float64)
    dst_binary = cv.warpPerspective(binary, M @ S, (width, height), flags=cv.INTER_NEAREST)
    return dst, M, np.linalg.inv(M), pts1, dst_binary


def make_cell_map(rows, cols, cell_size, M_inv):
    cells = {}
    for r in range(rows):
        for c in range(cols):
            x1, y1 = c * cell_size, r * cell_size
            x2, y2 = x1 + cell_size, y1 + cell_size
            center = ((x1 + x2 - 1) / 2, (y1 + y2 - 1) / 2)
            center_image = cv.perspectiveTransform(np.float32([[center]]), M_inv)[0, 0]
            neighbors = [(rr, cc) for rr in range(max(0, r - 1), min(rows, r + 2))
                         for cc in range(max(0, c - 1), min(cols, c + 2)) if (rr, cc) != (r, c)]
            cells[r, c] = dict(row=r, col=c, bounds=(x1, y1, x2, y2),
                               center=center, center_image=center_image, neighbors=neighbors)
    return cells


def finish_grid(image, small, best, binary, cell_size=40):
    if best is None:
        return None
    dst, M, M_inv, corners, dst_binary = rectify_full_image(image, small, best, binary, cell_size)
    rows, cols = best["rows"], best["cols"]
    cells = make_cell_map(rows, cols, cell_size, M_inv)
    return dict(dst=dst, dst_binary=dst_binary, M=M, M_inv=M_inv, corners=corners,
                rows=rows, cols=cols, cell_size=cell_size, cells=cells)


# 7. T2 entry point
def detect_grid(image, small, binary):
    _, candidates = find_candidates(binary)
    best = choose_grid(binary, candidates)
    method = "Contours"

    if best is None:
        kernel = np.ones((5, 5), dtype=np.uint8)
        closed = cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel)
        _, candidates = find_candidates(closed)
        best = choose_grid(binary, candidates)
        method = "Closing"

    if best is None:
        lines = cv.HoughLinesP(
            binary, rho=1, theta=np.pi / 180, threshold=25,
            minLineLength=round(0.10 * min(binary.shape)), maxLineGap=3
        )
        candidates = find_hough_candidates(binary, lines)
        best = choose_grid(binary, candidates)
        method = "Hough"

    result = finish_grid(image, small, best, binary)
    if result is not None:
        result["method"] = method
    return result
