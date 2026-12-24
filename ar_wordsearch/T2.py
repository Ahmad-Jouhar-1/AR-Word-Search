from itertools import combinations

import cv2 as cv
import numpy as np


# 1. Contour candidates
def find_candidates(binary):
    contours, _ = cv.findContours(binary, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        if cv.contourArea(contour) < 0.0015 * binary.size:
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
    min_distance = 0.045 * min(binary.shape)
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


def remove_duplicate_lines(lines, angle_threshold=3,
                           distance_threshold=3, overlap_threshold=0.80, max_lines=28):
    if lines is None:
        return None
    lines = np.asarray(lines).reshape(-1, 4)
    # Calculate line lengths
    lengths = np.linalg.norm(
        lines[:, 2:4] - lines[:, 0:2],
        axis=1
    )
    # Longest lines first
    indices = np.argsort(lengths)[::-1]
    unique_lines = []
    for i in indices[:80]:
        line = lines[i]
        angle = line_angle(line)
        midpoint = line.reshape(2, 2).mean(axis=0)
        duplicate = False
        for other in unique_lines:
            other_angle = line_angle(other)
            # Check angle similarity
            diff = angle_difference(angle, other_angle)
            if diff > np.deg2rad(angle_threshold):
                continue
            other_midpoint = other.reshape(2, 2).mean(axis=0)
            normal = np.array([
                -np.sin(other_angle),
                np.cos(other_angle)
            ])
            # Check perpendicular distance
            distance = abs(
                np.dot(midpoint - other_midpoint, normal)
            )
            if distance >= distance_threshold:
                continue
            # Project both lines onto the same direction
            direction = np.array([
                np.cos(other_angle),
                np.sin(other_angle)
            ])
            a = line.reshape(2, 2) @ direction
            b = other.reshape(2, 2) @ direction
            # Calculate overlap
            overlap = max(
                0,
                min(a.max(), b.max()) -
                max(a.min(), b.min())
            )
            length = a.max() - a.min()
            if length > 0 and overlap / length >= overlap_threshold:
                duplicate = True
                break
        if not duplicate:
            unique_lines.append(line)
            if len(unique_lines) == max_lines:
                break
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


def side_support_group(lines, p1, p2, distance_threshold=3):
    edge = p2 - p1
    length = np.linalg.norm(edge)
    if length < 1 or lines is None or len(lines) == 0:
        return 0.0
    direction = edge / length
    normal = np.array([-direction[1], direction[0]])
    # Select aligned segments
    endpoints = np.asarray(lines).reshape(-1, 2, 2) - p1
    aligned = (
        np.abs(endpoints @ normal).max(axis=1)
        <= distance_threshold
    )
    positions = endpoints[aligned] @ direction
    # Calculate covered intervals
    intervals = []
    for pos in positions:
        start = max(0, pos.min())
        end = min(length, pos.max())
        if end > start:
            intervals.append((start, end))
    intervals.sort()
    # Combine intervals without counting overlap twice
    covered = 0.0
    last_end = 0.0
    for start, end in intervals:
        covered += max(0, end - max(start, last_end))
        last_end = max(last_end, end)
    return covered / length


def find_hough_candidates(binary, lines, max_candidates=40, outside_ratio=0.0, max_lines=28):
    lines = remove_duplicate_lines(lines, max_lines=max_lines)
    if lines is None or len(lines) < 4:
        return []
    pairs = line_pairs(lines, binary)
    if len(pairs) < 2:
        return []
    h, w = binary.shape
    margin = outside_ratio * min(h, w)
    # Index of every line
    line_indices = {
        tuple(line.ravel()): i
        for i, line in enumerate(lines)
    }
    pair_indices = np.array([
        [
            line_indices[tuple(l1.ravel())],
            line_indices[tuple(l2.ravel())]
        ]
        for l1, l2 in pairs
    ])
    # 1. Calculate line angles once
    angles = np.array([
        line_angle(line) for line in lines
    ])
    # 2. Convert line endpoints to homogeneous coordinates
    endpoints = lines.reshape(-1, 2, 2)
    homogeneous = np.concatenate(
        [
            endpoints.astype(np.float64),
            np.ones((len(lines), 2, 1))
        ],
        axis=2
    )
    equations = np.cross(
        homogeneous[:, 0],
        homogeneous[:, 1]
    )
    # 3. Calculate all intersections using NumPy
    cross_points = np.cross(
        equations[:, None, :],
        equations[None, :, :]
    )
    denominator = cross_points[:, :, 2]
    intersections = np.full(
        (len(lines), len(lines), 2),
        np.nan
    )
    np.divide(
        cross_points[:, :, :2],
        denominator[:, :, None],
        out=intersections,
        where=np.abs(denominator[:, :, None]) >= 1e-6
    )
    # 4. Generate pair combinations
    i, j = np.triu_indices(len(pairs), k=1)
    a = pair_indices[i, 0]
    b = pair_indices[i, 1]
    c = pair_indices[j, 0]
    d = pair_indices[j, 1]
    # Different side directions
    diff = np.abs(angles[a] - angles[c])
    diff = np.minimum(diff, np.pi - diff)
    valid = diff >= np.deg2rad(40)
    a, b, c, d = (
        a[valid], b[valid],
        c[valid], d[valid]
    )
    # 5. Calculate four corners for each candidate
    points = np.stack([
        intersections[a, c],
        intersections[a, d],
        intersections[b, d],
        intersections[b, c]
    ], axis=1)
    # 6. Filter invalid and out-of-image corners
    valid = (
        np.isfinite(points).all(axis=(1, 2)) &
        (points[:, :, 0] >= -margin).all(axis=1) &
        (points[:, :, 0] < w + margin).all(axis=1) &
        (points[:, :, 1] >= -margin).all(axis=1) &
        (points[:, :, 1] < h + margin).all(axis=1)
    )
    points = points[valid]
    # 7. Evaluate remaining quadrilaterals
    candidates = []
    for pts in points:
        pts = np.float32(pts)
        approx = pts.reshape(4, 1, 2)
        if cv.contourArea(approx) < 0.0015 * binary.size:
            continue
        if not cv.isContourConvex(approx):
            continue
        supports = []
        for i in range(4):
            support = side_support_group(lines, pts[i], pts[(i + 1) % 4])
            if support < 0.20:
                break
            supports.append(support)
        if len(supports) < 4:
            continue
        score = np.mean(supports)
        candidates.append((score, approx))
    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )
    return [
        approx
        for score, approx in candidates[:max_candidates]
    ]


# 4. Missing side recovery
def line_intersection(l1, l2):
    p = np.column_stack((l1.reshape(2, 2), np.ones(2)))
    q = np.column_stack((l2.reshape(2, 2), np.ones(2)))
    cross = np.cross(
        np.cross(p[0], p[1]),
        np.cross(q[0], q[1])
    )
    if abs(cross[2]) < 1e-6:
        return None
    return cross[:2] / cross[2]


def find_three_side_candidates(binary, lines, max_candidates=40, max_lines=28):
    lines = remove_duplicate_lines(lines, max_lines=max_lines)
    if lines is None or len(lines) < 3:
        return []
    candidates = []
    h, w = binary.shape
    for l1, l2 in line_pairs(lines, binary):
        for base in lines:
            # Find a third side with a different direction
            if min(
                angle_difference(line_angle(base), line_angle(l1)),
                angle_difference(line_angle(base), line_angle(l2))
            ) < np.deg2rad(40):
                continue
            # Calculate the two existing corners
            p1 = line_intersection(l1, base)
            p2 = line_intersection(l2, base)
            if p1 is None or p2 is None:
                continue
            # Estimate the two missing corners
            ends1 = l1.reshape(2, 2)
            ends2 = l2.reshape(2, 2)
            q1 = ends1[np.argmax(np.linalg.norm(ends1 - p1, axis=1))]
            q2 = ends2[np.argmax(np.linalg.norm(ends2 - p2, axis=1))]
            if np.dot(q1 - p1, q2 - p2) <= 0:
                continue
            pts = np.float32([p1, p2, q2, q1])
            approx = pts.reshape(4, 1, 2)
            # Reject candidates touching image boundaries
            if (
                not np.isfinite(pts).all() or
                (pts < 3).any() or
                (pts[:, 0] >= w - 3).any() or
                (pts[:, 1] >= h - 3).any()
            ):
                continue
            if cv.contourArea(approx) < 0.0015 * binary.size:
                continue
            if not cv.isContourConvex(approx):
                continue
            # Validate the three existing sides
            supports = [
                side_support(base, p1, p2),
                side_support(l1, p1, q1),
                side_support(l2, p2, q2)
            ]
            if min(supports) < 0.60:
                continue
            candidates.append((np.mean(supports), approx))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [
        approx for score, approx in candidates[:max_candidates]
    ]


# 5. Corner ordering and perspective transform
def order_corners(approx):
    points = np.float32(approx).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ring = points[np.argsort(angles)]
    start = np.lexsort((ring[:, 0], ring[:, 1], ring.sum(axis=1)))[0]
    ring = np.roll(ring, -start, axis=0)
    return ring[[0, 1, 3, 2]].copy()


def rectify(img, pts1, width, height, interpolation=cv.INTER_LINEAR, border_value=0):
    pts2 = np.float32([[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]])
    M = cv.getPerspectiveTransform(pts1, pts2)
    dst = cv.warpPerspective(img, M, (width, height), flags=interpolation, borderValue=border_value)
    return dst, M


# 6. Grid validation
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


def count_periods(profile, minimum=8):
    position = (np.arange(profile.size) + 0.5) / profile.size
    counts = np.arange(minimum, 17)
    scores = []
    for count in counts:
        weights = -np.cos(2 * np.pi * count * position)
        scores.append(np.dot(profile, weights) / max(1, profile.sum()))
    best = int(np.argmax(scores))
    return int(counts[best]), float(scores[best])


def grid_core_visible(binary, corners, rows, cols):
    mask = np.full(binary.shape, 255, dtype=np.uint8)
    visible, _ = rectify(mask, corners, 320, 320, cv.INTER_NEAREST)
    mx = max(1, round(0.20 * 320 / cols))
    my = max(1, round(0.20 * 320 / rows))
    return bool(np.all(visible[my:-my, mx:-mx] == 255))


def _has_inner_border(preview, rows, cols):
    # A single long line well inside the crop can separate a title or a
    # word list from the grid. Repeated rulings can be ordinary cell lines.
    for axis, count in ((1, rows), (0, cols)):
        profile = cv.reduce(preview, axis, cv.REDUCE_AVG).ravel()
        margin = round(0.6 * profile.size / count)
        lines = profile[margin:-margin] > 0.75 * 255
        runs = np.count_nonzero(lines[1:] & ~lines[:-1]) + int(lines[0])
        if 0 < runs <= 2:
            return True
    return False


def _checked_dimensions(preview, rows, cols):
    # A title or a bent sheet can give a strong but misleading projection peak.
    # Check letter bodies in the original preview, before clipping the margins.
    h, w = preview.shape
    _, _, stats, centers = cv.connectedComponentsWithStats(preview)
    widths, heights, areas = stats[1:, 2:].T
    cw, ch = w / cols, h / rows
    bodies = ((widths < 0.95 * cw) & (heights < 0.95 * ch) &
              (areas > 0.025 * cw * ch) &
              ((widths > 0.25 * cw) | (heights > 0.25 * ch)))
    x, y = ((centers[1:][bodies] + 0.5) / [cw, ch]).T

    def check_axis(positions, bands, count, n_bands):
        # A nearly empty band often lies between a heading and the actual grid.
        bands = bands.astype(int)
        sizes = np.bincount(bands, minlength=n_bands)
        if sizes.min() < 0.5 * count:
            return None
        # Correct a shifted peak only if most perpendicular bands agree and
        # their letters span the candidate at roughly one cell per step.
        n = int(np.bincount(sizes).argmax())
        if n == count or np.count_nonzero(sizes == n) < 0.6 * n_bands:
            return count
        if not 4 <= n <= 16 or (n < 8) != (count < 8):
            return None
        lines = positions[np.lexsort((positions, bands))]
        starts = (sizes.cumsum() - sizes)[sizes == n]
        points = lines[starts[:, None] + np.arange(n)] * (n / count)
        gaps = np.diff(points, axis=1)
        regular = ((points[:, 0] < 0.95) & (points[:, -1] > n - 0.95) &
                   ((gaps > 0.5) & (gaps < 1.5)).all(axis=1))
        return n if regular.mean() >= 0.6 else None

    return check_axis(y, x, rows, cols), check_axis(x, y, cols, rows)


def choose_grid(binary, candidates, *, partial=False):
    best = None
    for approx in candidates:
        corners = order_corners(approx)
        preview, _ = rectify(binary, corners, 320, 320, cv.INTER_NEAREST)
        ink = letter_ink(preview)
        rows, row_score = count_periods(ink.sum(axis=1), 4 if partial else 8)
        cols, col_score = count_periods(ink.sum(axis=0), 4 if partial else 8)
        if partial and not (min(rows, cols) < 8 <= max(rows, cols)):
            continue
        if min(row_score, col_score) < (0.36 if partial else 0.22):
            continue

        if _has_inner_border(preview, rows, cols):
            continue
        # Strong projections tolerate localized occlusion. Cross-check weaker
        # peaks and partial crops before constructing the cell map.
        if partial or min(row_score, col_score) < 0.5:
            rows, cols = _checked_dimensions(preview, rows, cols)
            if rows is None or cols is None:
                continue

        # Sum the same central rectangles for all cells in one pass.
        offsets = np.array([[0.18], [0.82]])
        y1, y2 = np.rint((np.arange(rows) + offsets) * 320 / rows).astype(int)
        x1, x2 = np.rint((np.arange(cols) + offsets) * 320 / cols).astype(int)
        sums = cv.integral(ink.astype(np.uint8))
        bands = sums[y2] - sums[y1]
        density = (bands[:, x2] - bands[:, x1]) / np.outer(y2 - y1, x2 - x1)
        coverage = float(np.mean((density > 0.025) & (density < 0.88)))
        score = min(row_score, col_score) * coverage
        if coverage >= (0.80 if partial else 0.62) and (best is None or score > best["score"]):
            h, w = binary.shape
            outside = ((corners[:, 0] < 0).any() or (corners[:, 0] >= w).any()
                       or (corners[:, 1] < 0).any() or (corners[:, 1] >= h).any())
            if outside and coverage < 0.70:
                continue
            best = dict(corners=corners, coverage=coverage, rows=rows,
                        cols=cols, score=score, ink=ink)
    return best


# 7. Full-resolution rectification and cell map
def rectify_full_image(image, small, best, binary, cell_size=40):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    ratio = np.float32([
        image.shape[1] / small.shape[1],
        image.shape[0] / small.shape[0]
    ])
    pts1 = np.float32(
        (best["corners"] + 0.5) * ratio - 0.5
    )
    criteria = (
        cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER,
        30, 0.01
    )
    # Refine only corners safely inside the image
    h, w = gray.shape
    valid = (
        (pts1[:, 0] >= 4) &
        (pts1[:, 0] < w - 4) &
        (pts1[:, 1] >= 4) &
        (pts1[:, 1] < h - 4)
    )
    if np.any(valid):
        pts1[valid] = cv.cornerSubPix(
            gray, pts1[valid].copy(),
            (4, 4), (-1, -1), criteria
        )
    width = best["cols"] * cell_size
    height = best["rows"] * cell_size
    dst, M = rectify(image, pts1, width, height, border_value=(255, 255, 255))
    sx, sy = ratio
    S = np.array([
        [sx, 0, (sx - 1) / 2],
        [0, sy, (sy - 1) / 2],
        [0, 0, 1]
    ], dtype=np.float64)
    dst_binary = cv.warpPerspective(
        binary, M @ S, (width, height),
        flags=cv.INTER_NEAREST
    )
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
                rows=rows, cols=cols, cell_size=cell_size, cells=cells,
                coverage=best["coverage"], score=best["score"])


# 8. T2 entry point
def detect_grid(image, small, binary, *, thorough=True, allow_partial=True):
    _, candidates = find_candidates(binary)
    best = choose_grid(binary, candidates)
    method = "Contours"

    if best is None:
        kernel = np.ones((5, 5), dtype=np.uint8)
        closed = cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel)
        _, candidates = find_candidates(closed)
        best = choose_grid(binary, candidates)
        method = "Closing"

    if best is None and thorough:
        complete, incomplete = [], []
        max_lines = 28 if allow_partial else 14
        for gap in ((3, 8) if allow_partial else (5,)):
            lines = cv.HoughLinesP(
                binary, rho=1, theta=np.pi / 180, threshold=25,
                minLineLength=round(0.055 * min(binary.shape)), maxLineGap=gap
            )
            complete.extend(find_hough_candidates(binary, lines, outside_ratio=0.30, max_lines=max_lines))
            incomplete.extend(find_three_side_candidates(binary, lines, max_candidates=100 if allow_partial else 25, max_lines=max_lines))
        best = choose_grid(binary, complete)
        method = "Hough"
        if best is None:
            best = choose_grid(binary, incomplete)
            method = "Hough 3 Sides"
        if best is None and allow_partial:
            best = choose_grid(binary, incomplete, partial=True)
            method = "Visible partial grid"

    result = finish_grid(image, small, best, binary)
    if result is not None:
        result["method"] = method
        result["partial"] = method == "Visible partial grid"
    return result
