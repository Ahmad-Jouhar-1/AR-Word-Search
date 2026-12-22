from collections import deque
from datetime import datetime
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

cv = cv2


TESTS_CAMERA = 0
TESTS_IMAGES = Path("Tests/Images")
TESTS_VIDEOS = Path("Tests/Videos")

SNAPSHOTS = Path("artifacts/t1/snapshots")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}

MAX_SKIPS_PER_READ = 8


# ======================================================================
# T1 - Video Source and Preprocessing
# ======================================================================

class VideoSource:
    def __init__(self, source):
        self.capture = None
        self.index = 0
        self.skipped_frames = 0
        self.playback_start = None
        self.is_camera = isinstance(source, int) or str(source).isdigit()

        if self.is_camera:
            self.files = []
            self.open_camera(int(source))
        else:
            path = Path(source)
            extensions = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
            if path.is_dir():
                self.files = sorted(
                    p for p in path.iterdir() if p.is_file() and p.suffix.lower() in extensions
                )
            else:
                self.files = [path] if path.suffix.lower() in extensions else []
            if not self.files or not self.files[0].is_file():
                raise ValueError(f'No supported media found: {path}')
            self.open_file()

    def open_camera(self, index):
        self.name = f'Camera {index}'
        self.is_image = False
        self.capture = cv2.VideoCapture(index)
        self.check_capture()
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)

    def open_file(self):
        self.release()
        path = self.files[self.index]
        self.name = path.name
        self.is_image = path.suffix.lower() in IMAGE_EXTENSIONS
        self.image_pending = self.is_image
        self.fps = 0
        self.next_frame = 0
        self.skipped_frames = 0
        self.playback_start = None

        if not self.is_image:
            self.capture = cv2.VideoCapture(str(path))
            self.check_capture()
            self.fps = self.capture.get(cv2.CAP_PROP_FPS)
            if not isfinite(self.fps) or self.fps <= 0:
                self.fps = 30
            self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))

    def check_capture(self):
        if not self.capture.isOpened():
            self.release()
            raise RuntimeError(f'Cannot open {self.name}')

    def read(self, realtime=False):
        if self.is_image:
            if not self.image_pending:
                return False, None
            self.image_pending = False
            frame = cv2.imread(str(self.files[self.index]))
            return frame is not None, frame
        if self.is_camera:
            return self.capture.read()

        if realtime and self.playback_start is not None:
            target = int((perf_counter() - self.playback_start) * self.fps)
            if self.frame_count > 0:
                target = min(target, self.frame_count - 1)
            to_skip = min(MAX_SKIPS_PER_READ, max(0, target - self.next_frame))
            for _ in range(to_skip):
                if not self.capture.grab():
                    return False, None
                self.next_frame += 1
                self.skipped_frames += 1

        ok, frame = self.capture.read()
        if ok:
            self.next_frame += 1
            if realtime and self.playback_start is None:
                self.playback_start = perf_counter() - (self.next_frame - 1) / self.fps
        return ok, frame

    def wait_ms(self):
        if self.playback_start is None:
            return 1
        deadline = self.playback_start + self.next_frame / self.fps
        return max(1, round((deadline - perf_counter()) * 1000))

    def move(self, step):
        if len(self.files) < 2:
            return False
        self.index = (self.index + step) % len(self.files)
        self.open_file()
        return True

    def release(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None


def fit_preview(frame, max_width=1280, max_height=720):
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return frame.copy()


def save_snapshot(frame):
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    path = SNAPSHOTS / f'{datetime.now():%Y%m%d_%H%M%S_%f}.jpg'
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f'Cannot save snapshot: {path}')
    print(f'Saved: {path}')


def motion_quality(frame, previous):
    thumbnail = fit_preview(frame, 320, 180)
    gray = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2GRAY) if thumbnail.ndim == 3 else thumbnail
    if previous is None or previous.shape != gray.shape:
        return gray, 0.0, None, False

    difference = cv2.absdiff(gray, previous)
    motion = float(difference.mean())
    if motion < 3.5:
        return gray, motion, None, False

    moving = difference > 12
    if not moving.any():
        return gray, motion, None, False
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    sharpness = float(np.mean(laplacian[moving] ** 2))
    return gray, motion, sharpness, sharpness < 850


def preprocess(frame, motion_blur=False):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    denoised = cv2.bilateralFilter(gray, 3, 15, 2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
    background = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel)
    normalized = cv2.divide(denoised, cv2.max(background, 60), scale=255)
    block_size, c = (31, 6) if motion_blur else (15, 12)
    binary = cv2.adaptiveThreshold(
        normalized, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV, block_size, c
    )
    binary = cv2.bitwise_and(binary, cv2.compare(background, 45, cv2.CMP_GE))
    return gray, normalized, binary


# ======================================================================
# T2 - Grid Detection and Perspective Transform
# ======================================================================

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

        # Opposite sides should be nearly parallel
        if angle_difference(a1, a2) > np.deg2rad(25):
            continue

        p1 = l1.reshape(2, 2).mean(axis=0)
        p2 = l2.reshape(2, 2).mean(axis=0)

        normal = np.array([-np.sin(a1), np.cos(a1)])

        distance = abs(np.dot(p2 - p1, normal))

        # Ignore very close duplicate lines
        if distance < min_distance:
            continue

        pairs.append((l1, l2))

    return pairs

def remove_duplicate_lines(lines,angle_threshold=3,distance_threshold=3):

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

    for i in indices:

        line = lines[i]
        angle = line_angle(line)

        midpoint = line.reshape(2, 2).mean(axis=0)

        duplicate = False

        for other in unique_lines:

            other_angle = line_angle(other)

            diff = angle_difference(
                angle, other_angle
            )

            if diff > np.deg2rad(angle_threshold):
                continue

            other_midpoint = other.reshape(2, 2).mean(axis=0)

            normal = np.array([
                -np.sin(other_angle),
                np.cos(other_angle)
            ])

            distance = abs(
                np.dot(midpoint - other_midpoint, normal)
            )

            if distance < distance_threshold:

                duplicate = True
                break

        if not duplicate:
            unique_lines.append(line)

    return np.asarray(unique_lines, dtype=np.int32)


def side_support(line, p1, p2):

    edge = p2 - p1
    length = np.linalg.norm(edge)

    if length < 1:
        return 0.0

    direction = edge / length

    endpoints = line.reshape(2, 2)
    positions = (endpoints - p1) @ direction

    overlap = max(
        0,
        min(length, positions.max()) -
        max(0, positions.min())
    )

    return overlap / length


def find_hough_candidates(binary, lines, max_candidates=40):

    print("Original Lines:",
          0 if lines is None else len(lines))

    lines = remove_duplicate_lines(lines)

    print("Unique Lines:",
          0 if lines is None else len(lines))

    if lines is None or len(lines) < 4:
        return []

    pairs = line_pairs(lines, binary)

    print("Line Pairs:", len(pairs))

    if len(pairs) < 2:
        return []

    h, w = binary.shape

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
        (points[:, :, 0] >= 0).all(axis=1) &
        (points[:, :, 0] < w).all(axis=1) &
        (points[:, :, 1] >= 0).all(axis=1) &
        (points[:, :, 1] < h).all(axis=1)
    )

    points = points[valid]

    a, b, c, d = (
        a[valid], b[valid],
        c[valid], d[valid]
    )

    # 7. Evaluate remaining quadrilaterals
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

    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    print("Valid Candidates:", len(candidates))

    return [
        approx
        for score, approx in candidates[:max_candidates]
    ]


def order_corners(approx):
    points = np.float32(approx).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ring = points[np.argsort(angles)]
    start = np.lexsort((ring[:, 0], ring[:, 1], ring.sum(axis=1)))[0]
    ring = np.roll(ring, -start, axis=0)
    return ring[[0, 1, 3, 2]].copy()

def rectify(img, pts1, width, height):
    pts2 = np.float32([[0, 0], [width-1, 0], [0, height-1], [width-1, height-1]])
    M = cv.getPerspectiveTransform(pts1, pts2)
    dst = cv.warpPerspective(img, M, (width, height))
    return dst, M


def letter_ink(dst, adaptive=False):

    gray = cv.cvtColor(dst, cv.COLOR_BGR2GRAY)

    if adaptive:
        binary = cv.adaptiveThreshold(gray, 255,
        cv.ADAPTIVE_THRESH_MEAN_C,cv.THRESH_BINARY_INV,
            31,9 )
    else:
        _, binary = cv.threshold(
            gray, 0, 255,
            cv.THRESH_BINARY_INV | cv.THRESH_OTSU
        )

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


def choose_grid(small, candidates, adaptive=False):
    best = None
    for approx in candidates:
        corners = order_corners(approx)
        preview, _ = rectify(small, corners, 320, 320)
        ink = letter_ink(preview, adaptive=adaptive)
        rows, row_score = count_periods(ink.sum(axis=1))
        cols,col_score = count_periods(ink.sum(axis=0))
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
            best = dict(corners=corners, rows=rows, cols=cols, score=score, ink=ink)
    return best


def rectify_full_image(image, small, best,
                       cell_size=40, binary_mask=None):

    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    ratio = np.float32([
        image.shape[1] / small.shape[1],
        image.shape[0] / small.shape[0]
    ])

    pts1 = (best["corners"] + 0.5) * ratio - 0.5

    criteria = (
        cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER,
        30, 0.01
    )

    pts1 = cv.cornerSubPix(
        gray, pts1, (4, 4), (-1, -1), criteria
    )

    width = best["cols"] * cell_size
    height = best["rows"] * cell_size

    dst, M = rectify(image, pts1, width, height)

    # NEW: Rectify the preprocessed binary image
    dst_binary = None

    if binary_mask is not None:

        sx = image.shape[1] / binary_mask.shape[1]
        sy = image.shape[0] / binary_mask.shape[0]

        S = np.array([
            [sx, 0, (sx - 1) / 2],
            [0, sy, (sy - 1) / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        M_binary = M @ S

        dst_binary = cv.warpPerspective(
            binary_mask,
            M_binary,
            (width, height),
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
            neighbors = [(rr, cc) for rr in range(max(0, r-1), min(rows, r+2))
                         for cc in range(max(0, c-1), min(cols, c+2)) if (rr, cc) != (r, c)]
            cells[r, c] = dict(row=r, col=c, bounds=(x1, y1, x2, y2),
                               center=center, center_image=center_image, neighbors=neighbors)
    return cells

def finish_grid(image, small, best, binary_mask=None):

    if best is None:
        return None

    cell_size = 40

    dst, M, M_inv, corners, dst_binary = rectify_full_image(
        image, small, best, cell_size, binary_mask
    )

    rows, cols = best["rows"], best["cols"]

    cells = make_cell_map(
        rows, cols, cell_size, M_inv
    )

    return dict(dst=dst, dst_binary=dst_binary,
        M=M,
        M_inv=M_inv,
        corners=corners,
        rows=rows,
        cols=cols,
        cells=cells
    )


def detect_grid(image, small, binary):

    # 1. Original Contour Detection
    _, candidates = find_candidates(binary)
    best = choose_grid(small, candidates)
    method = "Contours + Otsu"

    # 2. Adaptive Threshold Validation
    if best is None:

        best = choose_grid(
            small, candidates, adaptive=True
        )

        method = "Contours + Adaptive"

    # 3. Closing - Lab 2_3
    if best is None:

        k = 5
        kernel = np.ones((k, k), dtype=np.uint8)

        closed = cv.morphologyEx(
            binary, cv.MORPH_CLOSE, kernel
        )

        _, candidates = find_candidates(closed)

        best = choose_grid(
            small, candidates, adaptive=True
        )

        method = "Closing + Adaptive"

   # 4. Hough Transform - Lab 5 concept
    if best is None:

        t0 = perf_counter()

        lines = cv.HoughLinesP(
            binary,
            rho=1,
            theta=np.pi / 180,
            threshold=25,
            minLineLength=round(0.14 * min(binary.shape)),
            maxLineGap=3
        )

        t1 = perf_counter()

        candidates = find_hough_candidates(binary, lines)

        t2 = perf_counter()

        best = choose_grid(
            small, candidates, adaptive=True
        )

        t3 = perf_counter()

        print("Hough Transform:",
            round((t1 - t0) * 1000, 2), "ms")

        print("Candidate Generation:",
            round((t2 - t1) * 1000, 2), "ms")

        print("Choose Grid:",
            round((t3 - t2) * 1000, 2), "ms")

        method = "Hough + Adaptive"

    # 5. Final Result
    result = finish_grid(
        image, small, best,
        binary_mask=binary
    )

    if result is not None:
        result["method"] = method

    return result


# ======================================================================
# Final Integration - T1, T2, T3, T4, T5
# ======================================================================


def process_pipeline(frame, previous_motion_gray=None):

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
    # To be integrated
    # ==========================================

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

        "timings_ms": {
            "T1": t1_ms,
            "T2": t2_ms,
            "Total": total_ms
        }
    }


def draw_pipeline_preview(
    pipeline_result,
    show_binary=False,
    status_lines=()
):

    t1 = pipeline_result["t1"]
    grid = pipeline_result["t2"]
    timings = pipeline_result["timings_ms"]

    display = fit_preview(t1["small"])

    height, width = display.shape[:2]

    if show_binary:

        mask = cv2.resize(
            t1["binary"],
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

        display = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    elif grid is not None:

        # Convert original coordinates to display coordinates
        scale = np.array([
            width / t1["image"].shape[1],
            height / t1["image"].shape[0]
        ])

        # Draw grid boundaries
        corners = np.rint(
            (grid["corners"][[0, 1, 3, 2]] + 0.5) * scale - 0.5
        ).astype(np.int32)

        cv2.polylines(
            display, [corners], True, (0, 255, 0), 2
        )

        # Draw cell centers
        for cell in grid["cells"].values():

            point = tuple(np.rint(
                (cell["center_image"] + 0.5) * scale - 0.5
            ).astype(int))

            cv2.circle(display, point, 2, (0, 0, 255), -1)

    # Detection status
    grid_status = (
        f'Grid: {grid["rows"]}x{grid["cols"]} | {grid["method"]}'
        if grid is not None
        else "Grid Not Detected"
    )

    lines = [
        *status_lines,
        f'View: {"Binary" if show_binary else "Original"}',
        grid_status,
        f'T1: {timings["T1"]:.1f} ms | '
        f'T2: {timings["T2"]:.1f} ms | '
        f'Total: {timings["Total"]:.1f} ms'
    ]

    # Draw status information
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.60
    line_height = 25
    padding = 10

    panel_height = min(
        height, len(lines) * line_height + padding
    )

    # Dark background
    cv2.rectangle(
        display,
        (0, 0),
        (width - 1, panel_height - 1),
        (25, 25, 25),
        -1
    )

    # Draw clean text
    for i, line in enumerate(lines):

        text_width = cv2.getTextSize(
            line, font, font_scale, 1
        )[0][0]

        scale = font_scale * min(
            1.0, (width - 2 * padding) / max(1, text_width)
        )

        cv2.putText(
            display,
            line,
            (padding, 23 + i * line_height),
            font,
            scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return display


def run(source=TESTS_CAMERA):

    media = VideoSource(source)
    window = "AR Word Search"

    frame_times = deque(maxlen=30)
    frame_intervals = deque(maxlen=30)

    last_frame_time = None
    previous_motion_gray = None

    pipeline_result = None

    paused = False
    finished = False
    show_binary = False

    read_ms = 0.0

    print("N/P: Next/Previous | Space: Pause")
    print("B: Binary | S: Snapshot | Q/Esc: Quit")

    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

        while True:

            # 1. Read and process a new frame
            if not paused and not finished:

                start = perf_counter()

                ok, frame = media.read(realtime=True)

                read_ms = (perf_counter() - start) * 1000

                if ok:

                    pipeline_result = process_pipeline(
                        frame,
                        previous_motion_gray
                    )

                    previous_motion_gray = (
                        pipeline_result["t1"]["motion_gray"]
                    )

                    now = perf_counter()

                    frame_times.append((now - start) * 1000)

                    if last_frame_time is not None:
                        frame_intervals.append(
                            (now - last_frame_time) * 1000
                        )

                    last_frame_time = now

                    finished = media.is_image

                elif media.is_camera or pipeline_result is None:
                    raise RuntimeError(f"Cannot read {media.name}")

                else:
                    finished = True

            # 2. Performance information
            processing_fps = (
                1000 / median(frame_times)
                if frame_times else 0
            )

            display_fps = (
                1000 / median(frame_intervals)
                if frame_intervals and not paused and not finished
                else 0
            )

            # 3. Determine playback state
            if media.is_image:
                state = "IMAGE"
            elif finished:
                state = "END"
            elif paused:
                state = "PAUSED"
            else:
                state = "PLAYING"

            position = (
                f"{media.index + 1}/{len(media.files)} "
                if media.files else ""
            )

            status_lines = [
                f"{position}{media.name} | {state}",

                f"Display FPS: {display_fps:.1f} | "
                f"Processing FPS: {processing_fps:.1f}"
                if not media.is_image
                else "Image Source",

                f"Read: {read_ms:.1f} ms | "
                f"Skipped: {media.skipped_frames}"
            ]

            # 4. Prepare and display the result
            display = draw_pipeline_preview(
                pipeline_result,
                show_binary=show_binary,
                status_lines=status_lines
            )

            cv2.imshow(window, display)

            # 5. Control playback timing
            delay = 30 if paused or finished else media.wait_ms()

            key = cv2.waitKey(delay) & 0xFF

            # 6. Handle user controls
            if key in (ord("q"), 27):
                break

            try:
                if cv2.getWindowProperty(
                    window, cv2.WND_PROP_VISIBLE
                ) < 1:
                    break
            except cv2.error:
                break

            if key == ord(" "):

                paused = not paused

                media.playback_start = None
                previous_motion_gray = None

                frame_intervals.clear()
                last_frame_time = None

            elif key == ord("b"):

                show_binary = not show_binary

            elif key == ord("s"):

                save_snapshot(pipeline_result["t1"]["image"])

            elif key in (ord("n"), ord("p")):

                if media.move(1 if key == ord("n") else -1):

                    pipeline_result = None
                    previous_motion_gray = None

                    frame_times.clear()
                    frame_intervals.clear()

                    last_frame_time = None
                    paused = finished = False

    finally:

        media.release()
        cv2.destroyAllWindows()


# ======================================================================
# Application Execution
# ======================================================================


if __name__ == "__main__":
    SOURCE = TESTS_IMAGES
    RUN_LIVE = True

    if RUN_LIVE:
        run(SOURCE)
