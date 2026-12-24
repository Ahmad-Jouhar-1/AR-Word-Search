"""Tracking, temporal voting and state transitions"""
import io
from collections import Counter, deque
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from .T1 import VideoSource, fit_preview, motion_quality, preprocess
from .T2 import detect_grid, make_cell_map
from .T3 import format_word_results, run_t3, search_words
from .T5 import fit_preview_size, save_snapshot, window_is_open

# The notebook calls the repository detector through this alias.
T2_detect_grid = detect_grid

class T4VideoSource:
    """Context-manager adapter; wraps the original T1 VideoSource unchanged."""
    def __init__(self, source):
        self._source = VideoSource(source)

    def __enter__(self):
        return self

    def read(self):
        ok, frame = self._source.read()
        return frame if ok else None

    def __exit__(self, exc_type, exc_value, traceback):
        self._source.release()


_T4_PREVIOUS_MOTION_GRAY = None

def reset_t1_motion_state():
    global _T4_PREVIOUS_MOTION_GRAY
    _T4_PREVIOUS_MOTION_GRAY = None

def prepare_frame_for_t4(frame):
    """Run original T1 preprocessing and expose fields expected by T4."""
    global _T4_PREVIOUS_MOTION_GRAY
    small = fit_preview(frame, 1280, 720)
    motion_gray, motion, sharpness, motion_blur = motion_quality(
        small, _T4_PREVIOUS_MOTION_GRAY
    )
    _T4_PREVIOUS_MOTION_GRAY = motion_gray
    gray, normalized, binary = preprocess(small, motion_blur)
    return SimpleNamespace(
        full_bgr=frame,
        small_bgr=small,
        gray=gray,
        normalized=normalized,
        ink_mask=binary,
        detail_mask=binary,
        motion_gray=motion_gray,
        motion=motion,
        sharpness=sharpness,
        motion_blur=motion_blur
    )


def detect_grid_for_t4(prepared):
    """Call the original T2 detect_grid(image, small, binary) unchanged."""
    return T2_detect_grid(
        prepared.full_bgr,
        prepared.small_bgr,
        prepared.ink_mask
    )


# Lucas-Kanade / Homography thresholds
MAX_CORNERS = 250
QUALITY_LEVEL = 0.01
MIN_DISTANCE = 7
MIN_TRACKED_POINTS = 15
MIN_INLIERS = 10
RANSAC_REPROJ_THRESHOLD = 4.0
MAX_REPROJECTION_ERROR = 5.0

# Spatial point distribution / reseeding
TRACKING_GRID_ROWS = 4
TRACKING_GRID_COLS = 4
MAX_POINTS_PER_REGION = 16
RESEED_BELOW_POINTS = 65
RESEED_MIN_COVERAGE = 0.50

# Adaptive Full Detection (T2 refresh)
# No fixed 15-frame refresh: refresh is triggered by tracking quality,
# with a maximum interval as a safety net.
REFRESH_MIN_FRAMES = 5
REFRESH_MAX_FRAMES = 30
REFRESH_RETRY_INTERVAL = 5
REFRESH_BAD_QUALITY_FRAMES = 3
REFRESH_MIN_INLIERS = 30
REFRESH_MIN_INLIER_RATIO = 0.40
REFRESH_MAX_REPROJECTION_ERROR = 2.5
REFRESH_MIN_POINT_COVERAGE = 0.50

# Temporal stability
LOCK_STABLE_FRAMES = 3
VOTING_FRAMES = 5
MIN_LAPLACIAN_VARIANCE = 45.0
REREAD_SHARPNESS_RATIO = 1.5  # Relative to the last completed vote on this grid.

# Paper replacement check
PAPER_CHANGE_THRESHOLD = 0.22
PAPER_CHANGE_CONFIRM_FRAMES = 3

CELL_SIZE = 40
DISPLAY_SCALE_MAX = 1100


# Convert to grayscale and apply CLAHE.

def tracking_gray(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def polygon_mask(frame_shape, corners):
    """Create a mask for the paper polygon (corner order: TL, TR, BL, BR)."""
    h, w = frame_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    polygon = np.rint(corners[[0, 1, 3, 2]]).astype(np.int32)
    cv.fillConvexPoly(mask, polygon, 255)
    return mask


def _canonical_transform(corners, rows, cols):
    width = max(2, int(cols * CELL_SIZE))
    height = max(2, int(rows * CELL_SIZE))
    target = np.float32([
        [0, 0], [width - 1, 0],
        [0, height - 1], [width - 1, height - 1]
    ])
    M = cv.getPerspectiveTransform(np.float32(corners), target)
    return M, width, height


def tracking_point_coverage(points, corners, rows, cols):
    """Fraction of 4x4 canonical paper regions containing at least 2 points."""
    if points is None or len(points) == 0:
        return 0.0
    M, width, height = _canonical_transform(corners, rows, cols)
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    canonical = cv.perspectiveTransform(pts, M).reshape(-1, 2)
    counts = np.zeros((TRACKING_GRID_ROWS, TRACKING_GRID_COLS), dtype=np.int32)
    for x, y in canonical:
        if 0 <= x < width and 0 <= y < height:
            c = min(TRACKING_GRID_COLS - 1, int(x * TRACKING_GRID_COLS / width))
            r = min(TRACKING_GRID_ROWS - 1, int(y * TRACKING_GRID_ROWS / height))
            counts[r, c] += 1
    return float(np.count_nonzero(counts >= 2) / counts.size)


def detect_tracking_points(gray, corners, rows, cols):
    """Detect features independently in 4x4 paper regions, then map them back."""
    M, width, height = _canonical_transform(corners, rows, cols)
    M_inv = np.linalg.inv(M)
    canonical_gray = cv.warpPerspective(gray, M, (width, height))
    per_region = max(4, min(MAX_POINTS_PER_REGION,
                           int(np.ceil(MAX_CORNERS / (TRACKING_GRID_ROWS * TRACKING_GRID_COLS)))))
    all_points = []

    for r in range(TRACKING_GRID_ROWS):
        y1 = int(round(r * height / TRACKING_GRID_ROWS))
        y2 = int(round((r + 1) * height / TRACKING_GRID_ROWS))
        for c in range(TRACKING_GRID_COLS):
            x1 = int(round(c * width / TRACKING_GRID_COLS))
            x2 = int(round((c + 1) * width / TRACKING_GRID_COLS))
            region_mask = np.zeros((height, width), dtype=np.uint8)
            region_mask[y1:y2, x1:x2] = 255
            region_points = cv.goodFeaturesToTrack(
                canonical_gray,
                maxCorners=per_region,
                qualityLevel=QUALITY_LEVEL,
                minDistance=MIN_DISTANCE,
                mask=region_mask,
                blockSize=7
            )
            if region_points is not None:
                all_points.append(region_points)

    if not all_points:
        return None

    canonical_points = np.vstack(all_points).astype(np.float32)
    image_points = cv.perspectiveTransform(canonical_points, M_inv)
    return image_points.astype(np.float32)


def warp_from_corners(frame, corners, rows, cols):
    width, height = cols * CELL_SIZE, rows * CELL_SIZE
    target = np.float32([
        [0, 0], [width - 1, 0],
        [0, height - 1], [width - 1, height - 1]
    ])
    M = cv.getPerspectiveTransform(np.float32(corners), target)
    warped = cv.warpPerspective(frame, M, (width, height))
    return warped, M


def initialize_tracking(frame, grid_result):
    gray = tracking_gray(frame)
    corners = np.float32(grid_result["corners"]).reshape(4, 2)
    rows, cols = grid_result["rows"], grid_result["cols"]
    points = detect_tracking_points(gray, corners, rows, cols)
    warped, M = warp_from_corners(frame, corners, rows, cols)
    coverage = tracking_point_coverage(points, corners, rows, cols)
    return {
        "prev_gray": gray,
        "points": points,
        "corners": corners,
        "rows": rows,
        "cols": cols,
        "M": M,
        "warped": warped,
        "reference_warp": tracking_gray(warped),
        "last_reprojection_error": 0.0,
        "last_inliers": 0,
        "bad_quality_streak": 0,
        "point_coverage": coverage,
    }


def track_one_frame(frame, tracker):
    """Track distributed paper features and estimate a robust frame homography."""
    gray = tracking_gray(frame)
    old_points = tracker["points"]
    if old_points is None or len(old_points) < MIN_TRACKED_POINTS:
        old_points = detect_tracking_points(
            tracker["prev_gray"], tracker["corners"],
            tracker["rows"], tracker["cols"]
        )
    if old_points is None or len(old_points) < MIN_TRACKED_POINTS:
        return None

    new_points, status, _ = cv.calcOpticalFlowPyrLK(
        tracker["prev_gray"], gray, old_points, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.01)
    )
    if new_points is None or status is None:
        return None

    good_old = old_points[status.ravel() == 1].reshape(-1, 2)
    good_new = new_points[status.ravel() == 1].reshape(-1, 2)
    if len(good_old) < MIN_TRACKED_POINTS:
        return None

    H, inlier_mask = cv.findHomography(
        good_old, good_new, cv.RANSAC, RANSAC_REPROJ_THRESHOLD
    )
    if H is None or inlier_mask is None:
        return None

    inliers = inlier_mask.ravel().astype(bool)
    inlier_count = int(inliers.sum())
    if inlier_count < MIN_INLIERS:
        return None

    projected = cv.perspectiveTransform(good_old.reshape(-1, 1, 2), H).reshape(-1, 2)
    errors = np.linalg.norm(projected[inliers] - good_new[inliers], axis=1)
    reprojection_error = float(np.median(errors)) if len(errors) else float("inf")
    if not np.isfinite(reprojection_error) or reprojection_error > MAX_REPROJECTION_ERROR:
        return None

    new_corners = cv.perspectiveTransform(
        tracker["corners"].reshape(-1, 1, 2), H
    ).reshape(4, 2)
    h, w = frame.shape[:2]
    if (not np.isfinite(new_corners).all() or
        (new_corners[:, 0] < -0.2*w).any() or (new_corners[:, 0] > 1.2*w).any() or
        (new_corners[:, 1] < -0.2*h).any() or (new_corners[:, 1] > 1.2*h).any()):
        return None

    warped, M = warp_from_corners(frame, new_corners, tracker["rows"], tracker["cols"])
    blur_score = float(cv.Laplacian(cv.cvtColor(warped, cv.COLOR_BGR2GRAY), cv.CV_64F).var())
    inlier_ratio = float(inlier_count / max(1, len(good_new)))
    point_coverage = tracking_point_coverage(
        good_new, new_corners, tracker["rows"], tracker["cols"]
    )

    # Update tracking state only after a valid homography has been obtained.
    tracker["prev_gray"] = gray
    tracker["corners"] = new_corners
    tracker["M"] = M
    tracker["warped"] = warped
    tracker["last_reprojection_error"] = reprojection_error
    tracker["last_inliers"] = inlier_count
    tracker["point_coverage"] = point_coverage

    # Reseed not only when points are few, but also when they are clustered.
    if (len(good_new) < RESEED_BELOW_POINTS or
            point_coverage < RESEED_MIN_COVERAGE):
        reseeded = detect_tracking_points(
            gray, new_corners, tracker["rows"], tracker["cols"]
        )
        if reseeded is not None and len(reseeded) >= MIN_TRACKED_POINTS:
            tracker["points"] = reseeded
            point_coverage = tracking_point_coverage(
                reseeded, new_corners, tracker["rows"], tracker["cols"]
            )
            tracker["point_coverage"] = point_coverage
        else:
            tracker["points"] = good_new.reshape(-1, 1, 2)
    else:
        tracker["points"] = good_new.reshape(-1, 1, 2)

    # Consecutive weak-quality frames trigger adaptive T2 refresh in run_t4().
    bad_quality = (
        inlier_count < REFRESH_MIN_INLIERS or
        inlier_ratio < REFRESH_MIN_INLIER_RATIO or
        reprojection_error > REFRESH_MAX_REPROJECTION_ERROR or
        point_coverage < REFRESH_MIN_POINT_COVERAGE
    )
    tracker["bad_quality_streak"] = (
        tracker.get("bad_quality_streak", 0) + 1 if bad_quality else 0
    )

    return {
        "warped": warped,
        "corners": new_corners,
        "inliers": inlier_count,
        "tracked_points": len(good_new),
        "inlier_ratio": inlier_ratio,
        "point_coverage": point_coverage,
        "bad_quality_streak": tracker["bad_quality_streak"],
        "reprojection_error": reprojection_error,
        "blur_score": blur_score,
    }


def normalized_paper_difference(reference_gray, current_warp):
    current_gray = tracking_gray(current_warp)
    if current_gray.shape != reference_gray.shape:
        current_gray = cv.resize(current_gray, (reference_gray.shape[1], reference_gray.shape[0]))
    diff = cv.absdiff(reference_gray, current_gray)
    return float(np.mean(diff) / 255.0)



# Keep the last five character matrices.
# The deque drops the oldest matrix automatically.
vote_history = deque(maxlen=VOTING_FRAMES)
ROWS = COLS = None
T3_RESOURCES = None

def get_t3_candidate(warped_frame, *, include_word_results=False, recognize=None):
    """Read the tracked grid using T3 or the supplied recognizer."""
    cell_map = make_cell_map(ROWS, COLS, CELL_SIZE, np.eye(3, dtype=np.float32))
    grid_data = {"rows": ROWS, "cols": COLS, "cells": cell_map}
    if recognize is None:
        result = run_t3(
            warped_image=warped_frame,
            grid_data=grid_data,
            words=T3_RESOURCES["words"],
            templates=T3_RESOURCES["templates"],
            template_holes=T3_RESOURCES["template_holes"],
            input_mode="bgr"
        )
    else:
        result = recognize(warped_frame, grid_data, T3_RESOURCES)
    if include_word_results:
        return result["character_grid"], result["word_results"]
    return result["character_grid"]


def validate_letter_matrix(matrix, rows, cols):
    if matrix is None:
        return None
    if len(matrix) != rows or any(len(row) != cols for row in matrix):
        raise ValueError(f"T3 character grid must be {rows}x{cols}.")
    return [[str(ch).strip().upper() for ch in row] for row in matrix]

def add_vote(candidate):
    if candidate is None:
        return
    candidate = validate_letter_matrix(candidate, ROWS, COLS)
    vote_history.append(candidate)

# Choose the most frequent letter in each cell.
def voted_matrix():
    if not vote_history:
        return None
    rows, cols = ROWS, COLS
    output = []
    for r in range(rows):
        row = []
        for c in range(cols):
            counts = Counter(grid[r][c] for grid in vote_history)
            row.append(counts.most_common(1)[0][0])
        output.append(row)
    return output


def matrix_changed(a, b):
    return a is not None and b is not None and a != b


def find_voted_word_paths(matrix):
    if matrix is None:
        return None

    candidates = {
        (r, c): [{"letter": matrix[r][c], "score": 0.0}]
        for r in range(ROWS)
        for c in range(COLS)
    }

    return search_words(
        candidates,
        T3_RESOURCES["words"],
        ROWS,
        COLS,
        max_mismatches=0,
        max_score_gap=0
    )


def draw_t4_overlay(frame, state, info, current_matrix):
    output = frame.copy()

    corners = info.get("corners")
    if corners is not None:
        polygon = np.rint(corners[[0, 1, 3, 2]]).astype(np.int32)
        cv.polylines(output, [polygon], True, (0, 255, 0), 2)

    lines = [f"STATE: {state}"]

    for key in (
        "tracked_points",
        "inliers",
        "inlier_ratio",
        "point_coverage",
        "bad_quality_streak",
        "reprojection_error",
        "blur_score",
        "paper_diff"
    ):
        if key in info:
            val = info[key]
            lines.append(
                f"{key}: {val:.2f}"
                if isinstance(val, (float, np.floating))
                else f"{key}: {val}"
            )

    if info.get("paper_changed"):
        lines.append("PAPER CHANGED")

    if info.get("tracking_correction"):
        lines.append(f"T2 ADAPTIVE REFRESH: {info.get('refresh_reason', 'APPLIED')}")
    if info.get("refresh_failed"):
        lines.append("T2 REFRESH FAILED - WILL RETRY")

    if current_matrix is not None:
        lines.append(f"Voting frames: {len(vote_history)}/{VOTING_FRAMES}")

    y = 28
    for line in lines:
        cv.putText(
            output, line, (15, y),
            cv.FONT_HERSHEY_SIMPLEX, 0.65,
            (0, 0, 0), 4, cv.LINE_AA
        )
        cv.putText(
            output, line, (15, y),
            cv.FONT_HERSHEY_SIMPLEX, 0.65,
            (0, 255, 255), 2, cv.LINE_AA
        )
        y += 27

    return output


def run_t4(video, *, t3_resources, view, mirror, debug, recognize=None):
    """Run the notebook state machine with the open T1 source and the T5 display."""
    global ROWS, COLS, T3_RESOURCES
    T3_RESOURCES = t3_resources
    media = video._source
    occ = view.mask_fn
    vote_history.clear()
    grid = None
    words = []
    show_binary = False
    reset_t1_motion_state()

    # State Machine
    state = "SEARCH"
    tracker = None
    lock_count = 0
    paper_change_count = 0

    # General metrics
    full_detection_calls = 0
    processed_frames = 0
    frame_times = []

    # Tracking metrics
    tracking_attempts = 0
    tracking_successes = 0
    tracking_failures = 0
    inlier_values = []
    reprojection_values = []

    # Robustness metrics
    blur_rejected_frames = 0
    paper_change_events = 0

    # State distribution
    state_counts = {
        "SEARCH": 0,
        "LOCK": 0,
        "READ": 0,
        "TRACK": 0,
        "LOST": 0
    }

    # Adaptive T2 refresh counters (quality-based + maximum safety interval)
    frames_since_refresh = 0
    quality_refresh_calls = 0
    max_interval_refresh_calls = 0
    refresh_failures = 0

    stable_matrix = None
    exact_word_results = None
    stable_word_results = None
    vote_scores = []
    voted_sharpness = None
    sharper_streak = 0
    saved_votes = None

    window = "AR Word Search"
    paused = False
    last_size = None
    times = deque(maxlen=31)
    rates = []
    previous = None
    t5_ms = None
    print("C calibrate clear grid | 1 C9_D95_wide | 2 Missing_print")
    print("D debug | R reset | M mirror | Space pause | S snapshot | Q or Esc quit")
    print("B binary | N/P next/previous file")
    cv.namedWindow(window, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)

    try:
        while True:
            frame_start = perf_counter()
            if not paused:
                frame = video.read()
                if frame is None:
                    break
                if mirror:
                    frame = cv.flip(frame, 1)
                times.append(frame_start)
                fps = (len(times) - 1) / (frame_start - times[0]) if frame_start > times[0] else None

                processed_frames += 1
                before = perf_counter()
                prepared = prepare_frame_for_t4(frame)
                ready = perf_counter()
                t2_ms = t3_ms = t4_ms = 0.0
                info = {}

                # --------------------------------
                # SEARCH: Full Detection using T2
                # --------------------------------
                if state == "SEARCH":

                    full_detection_calls += 1

                    t2_start = perf_counter()
                    with redirect_stdout(io.StringIO()):
                        grid = detect_grid_for_t4(prepared)
                    t2_ms = (perf_counter() - t2_start) * 1000

                    if grid is not None:
                        ROWS, COLS = grid["rows"], grid["cols"]
                        tracker = initialize_tracking(frame, grid)

                        frames_since_refresh = 0
                        lock_count = 1

                        state = "LOCK"

                        info.update({
                            "corners": tracker["corners"],
                            "tracked_points": 0
                        })

                # --------------------------------
                # LOCK / READ / TRACK
                # --------------------------------
                elif state in ("LOCK", "READ", "TRACK"):

                    tracking_attempts += 1

                    t4_start = perf_counter()
                    tracked = (
                        track_one_frame(frame, tracker)
                        if tracker is not None else None
                    )
                    t4_ms = (perf_counter() - t4_start) * 1000

                    if tracked is None:

                        tracking_failures += 1

                        state = "LOST"
                        tracker = None
                        frames_since_refresh = 0

                        vote_history.clear()
                        words = []
                        grid = None

                    else:

                        tracking_successes += 1
                        frames_since_refresh += 1

                        info.update(tracked)
                        info["corners"] = tracked["corners"]

                        inlier_values.append(tracked["inliers"])
                        reprojection_values.append(
                            tracked["reprojection_error"]
                        )

                        stable = (
                            tracked["inliers"] >= MIN_INLIERS
                            and tracked["reprojection_error"]
                            <= MAX_REPROJECTION_ERROR
                        )

                        sharp = (
                            tracked["blur_score"]
                            >= MIN_LAPLACIAN_VARIANCE
                        )

                        # Paper replacement detection
                        paper_diff = normalized_paper_difference(
                            tracker["reference_warp"],
                            tracked["warped"]
                        )

                        info["paper_diff"] = paper_diff

                        if paper_diff > PAPER_CHANGE_THRESHOLD:
                            paper_change_count += 1
                        else:
                            paper_change_count = 0

                        if (
                            paper_change_count
                            >= PAPER_CHANGE_CONFIRM_FRAMES
                        ):
                            info["paper_changed"] = True

                            paper_change_events += 1
                            vote_history.clear()
                            words = []
                            occ.reset()
                            view.reset()

                            tracker["reference_warp"] = tracking_gray(
                                tracked["warped"]
                            )

                            paper_change_count = 0
                            state = "READ"

                        # A new lock or a different sheet has no focus reference yet.
                        if state == "LOCK" or info.get("paper_changed"):
                            vote_scores.clear()
                            voted_sharpness = None
                            sharper_streak = 0
                            saved_votes = None

                        # LOCK
                        if state == "LOCK":

                            lock_count = (
                                lock_count + 1 if stable else 0
                            )

                            if lock_count >= LOCK_STABLE_FRAMES:
                                state = "READ"

                        # Reuse READ only after a sustained improvement in focus.
                        if voted_sharpness is not None:
                            improved = (
                                stable and sharp and not prepared.motion_blur
                                and paper_change_count == 0
                                and tracked["bad_quality_streak"] == 0
                                and tracked["blur_score"] >= voted_sharpness * REREAD_SHARPNESS_RATIO
                            )
                            if state == "TRACK":
                                sharper_streak = sharper_streak + 1 if improved else 0
                            elif saved_votes is not None and not improved:
                                # Discard an interrupted reread without mixing voting batches.
                                vote_history.clear()
                                vote_history.extend(saved_votes)
                                saved_votes = None
                                vote_scores.clear()
                                state = "TRACK"

                        # READ
                        if state == "READ":

                            if stable and sharp:

                                t3_start = perf_counter()
                                candidate, last_word_results = get_t3_candidate(
                                    tracked["warped"], include_word_results=True,
                                    recognize=recognize
                                )
                                t3_ms = (perf_counter() - t3_start) * 1000

                                add_vote(candidate)
                                vote_scores.append(tracked["blur_score"])

                                if len(vote_history) >= VOTING_FRAMES:

                                    voted_sharpness = float(np.median(vote_scores))
                                    vote_scores.clear()
                                    saved_votes = None
                                    new_matrix = voted_matrix()

                                    if (
                                        matrix_changed(stable_matrix, new_matrix)
                                        or stable_matrix is None
                                    ):
                                        stable_matrix = new_matrix

                                        exact_word_results = find_voted_word_paths(
                                            stable_matrix
                                        )

                                    # Keep the exact cache separate when the same grid is reacquired.
                                    # Only fill missing words from the last T3 read in this vote.
                                    stable_word_results = exact_word_results.copy()
                                    for word, exact in exact_word_results.items():
                                        if exact["matches"]:
                                            continue
                                        last = last_word_results.get(word)
                                        if last and last["matches"]:
                                            stable_word_results[word] = {
                                                **last,
                                                "display_status": "Found with Doubt",
                                                "matches": [
                                                    {**match, "display_status": "Found with Doubt"}
                                                    for match in last["matches"]
                                                ],
                                            }

                                    words = format_word_results(stable_word_results)
                                    # Even an exact single-frame match is uncertain without a voted match.
                                    for item in words:
                                        if item["found"] and not exact_word_results[item["word"]]["matches"]:
                                            item["uncertain"] = True
                                    state = "TRACK"

                            elif stable and not sharp:
                                blur_rejected_frames += 1

                        # --------------------------------
                        # Adaptive T2 correction
                        # --------------------------------
                        # Recheck the corners on the clearer image before voting again.
                        reread_due = state == "TRACK" and sharper_streak >= LOCK_STABLE_FRAMES
                        quality_refresh_due = reread_due or (
                            tracker is not None and
                            tracker.get("bad_quality_streak", 0)
                            >= REFRESH_BAD_QUALITY_FRAMES
                        )
                        max_interval_due = (
                            frames_since_refresh >= REFRESH_MAX_FRAMES
                        )
                        refresh_due = (
                            state == "TRACK" and
                            frames_since_refresh >= REFRESH_MIN_FRAMES and
                            (quality_refresh_due or max_interval_due)
                        )

                        if refresh_due:
                            full_detection_calls += 1
                            refresh_reason = (
                                "QUALITY" if quality_refresh_due else "MAX INTERVAL"
                            )
                            if quality_refresh_due:
                                quality_refresh_calls += 1
                            else:
                                max_interval_refresh_calls += 1

                            t2_start = perf_counter()
                            with redirect_stdout(io.StringIO()):
                                correction_grid = detect_grid_for_t4(prepared)
                            t2_ms = (perf_counter() - t2_start) * 1000

                            if correction_grid is not None:
                                grid = correction_grid
                                # T2 starts at the screen's top left. Match the four
                                # cyclic orders to the tracked corners in this frame.
                                ring = [0, 1, 3, 2]  # TL, TR, BR, BL
                                detected = grid["corners"][ring]
                                orders = [np.roll(detected, -k, axis=0)[ring] for k in range(4)]
                                turns = int(np.argmin([
                                    np.linalg.norm(order - tracked["corners"])
                                    for order in orders
                                ]))
                                shape = (grid["rows"], grid["cols"])
                                aligned_shape = shape[::-1] if turns % 2 else shape
                                realign = turns != 0 and aligned_shape == (ROWS, COLS)
                                if realign:
                                    grid = correction_grid.copy()
                                    grid["corners"] = orders[turns]
                                    grid["rows"], grid["cols"] = aligned_shape
                                    grid["dst"] = np.rot90(grid["dst"], turns).copy()
                                    grid["dst_binary"] = np.rot90(grid["dst_binary"], turns).copy()

                                ROWS, COLS = grid["rows"], grid["cols"]
                                tracker = initialize_tracking(frame, grid)
                                if realign:
                                    # Keep the refreshed grid in the same coordinates as the voted paths.
                                    grid["M"] = tracker["M"]
                                    grid["M_inv"] = np.linalg.inv(grid["M"])
                                    grid["cells"] = make_cell_map(ROWS, COLS, grid["cell_size"], grid["M_inv"])
                                info["corners"] = tracker["corners"]
                                info["tracking_correction"] = True
                                info["refresh_reason"] = refresh_reason
                                frames_since_refresh = 0
                            else:
                                refresh_failures += 1
                                info["refresh_failed"] = True
                                # Retry after a short cooldown instead of every frame.
                                frames_since_refresh = max(
                                    0, REFRESH_MAX_FRAMES - REFRESH_RETRY_INTERVAL
                                )

                        if reread_due:
                            # Keep the displayed solution until all new votes are ready.
                            saved_votes = vote_history.copy()
                            vote_history.clear()
                            sharper_streak = 0
                            state = "READ"

                # --------------------------------
                # LOST
                # --------------------------------
                elif state == "LOST":

                    state = "SEARCH"
                    tracker = None
                    frames_since_refresh = 0

                # --------------------------------
                # Metrics and display
                # --------------------------------
                elapsed_ms = (
                    perf_counter() - frame_start
                ) * 1000

                frame_times.append(elapsed_ms)

                if info.get("corners") is None and tracker is not None:
                    info["corners"] = tracker["corners"]

                state_counts[state] += 1

                # The T4 homography maps the full frame into the rectified grid.
                valid = tracker is not None and grid is not None
                if valid:
                    M = tracker["M"]
                    M_inv = np.linalg.inv(M)
                    signature = (grid["rows"], grid["cols"], prepared.full_bgr.shape)
                    if occ.signature is not None and signature != occ.signature:
                        occ.reset()
                        words = []
                        # Votes from a different grid cannot be restored.
                        if saved_votes is not None:
                            saved_votes = None
                            voted_sharpness = None
                    occ.signature = signature
                else:
                    M_inv = None
                    occ.reset()

                render_start = perf_counter()
                timing = (f"T1 {1000*(ready-before):.0f} ms  T2 {t2_ms:.0f} ms  "
                          f"T3 {t3_ms:.0f} ms  T4 {t4_ms:.0f} ms")
                if t5_ms is not None:
                    timing += f"  T5 prev {t5_ms:.0f} ms"
                output = view.render(
                    prepared.full_bgr, grid, words, M_inv=M_inv, state=state,
                    valid=valid, fps=fps, debug=debug, timings=timing
                )
                t5_ms = 1000 * (perf_counter() - render_start)

                if debug:
                    output = draw_t4_overlay(output, state, info, stable_matrix)

                if show_binary:
                    preview = cv.cvtColor(prepared.ink_mask, cv.COLOR_GRAY2BGR)
                else:
                    preview = output

                cv.setWindowTitle(window, f"AR Word Search | {occ.status()} | C calibrate | 1 / 2 switch")
                size = fit_preview_size(preview, (1280, 816))
                if size != last_size:
                    cv.resizeWindow(window, *size)
                    last_size = size
                cv.imshow(window, preview)
                now = perf_counter()
                if previous is not None and now > previous:
                    rates.append(1 / (now - previous))
                previous = now
                height, width = frame.shape[:2]

            period = 0 if media.is_camera else 1 / (media.fps or 0.5)
            delay = 30 if paused else max(1, round(1000 * (period - (perf_counter() - frame_start))))
            key = cv.waitKeyEx(delay)
            if key in (27, ord("q"), ord("Q")) or not window_is_open(window):
                break
            if key in (ord("1"), ord("2")):
                occ.select(key - ord("1"))
                paused = False
                times.clear()
                previous = None
            if key in (ord("c"), ord("C")):
                occ.calibrate()
                view.reset()
                times.clear()
                paused, previous = False, None
            if key in (ord("d"), ord("D")):
                debug = not debug
            if key in (ord("b"), ord("B")):
                show_binary = not show_binary
            if key == ord(" "):
                paused = not paused
                previous = None
                times.clear()
            if key in (ord("s"), ord("S")):
                print(save_snapshot(frame, Path("results/raw")))
                print(save_snapshot(output, Path("results/ar")))
            moved = False
            if key in (ord("n"), ord("N"), ord("p"), ord("P")):
                moved = media.move(1 if key in (ord("n"), ord("N")) else -1)
            if moved or key in (ord("m"), ord("M"), ord("r"), ord("R")):
                if key in (ord("m"), ord("M")):
                    mirror = not mirror
                # Start a new tracking session without reopening the camera.
                reset_t1_motion_state()
                vote_history.clear()
                state = "SEARCH"
                tracker = None
                lock_count = 0
                paper_change_count = 0
                frames_since_refresh = 0
                stable_matrix = None
                exact_word_results = None
                stable_word_results = None
                grid = None
                words = []
                occ.reset()
                view.reset()
                times.clear()
                paused, previous, t5_ms = False, None, None

    finally:
        cv.destroyAllWindows()

    if rates:
        print(f"Median display FPS at {width}x{height} input: {np.median(rates):.2f}")

    # --------------------------------
    # Final metrics
    # --------------------------------
    detection_ratio = (
        100 * full_detection_calls / max(1, processed_frames)
    )

    mean_ms = (
        float(np.mean(frame_times))
        if frame_times else 0.0
    )

    estimated_fps = (
        1000 / mean_ms if mean_ms > 0 else 0.0
    )

    tracking_rate = (
        100 * tracking_successes / max(1, tracking_attempts)
    )

    mean_inliers = (
        float(np.mean(inlier_values))
        if inlier_values else 0.0
    )

    mean_reprojection = (
        float(np.mean(reprojection_values))
        if reprojection_values else 0.0
    )

    print("\n========== T4 TEST RESULTS ==========")

    print(f"Processed Frames: {processed_frames}")
    print(f"Full Detection Calls (T2): {full_detection_calls}")
    print(f"Full Detection Ratio: {detection_ratio:.2f}%")
    print(f"Mean Processing Time: {mean_ms:.2f} ms/frame")
    print(f"Estimated FPS: {estimated_fps:.2f}")

    print("\n--- Tracking Metrics ---")
    print(f"Tracking Attempts: {tracking_attempts}")
    print(f"Tracking Successes: {tracking_successes}")
    print(f"Tracking Failures: {tracking_failures}")
    print(f"Tracking Success Rate: {tracking_rate:.2f}%")
    print(f"Mean Inliers: {mean_inliers:.2f}")
    print(f"Mean Reprojection Error: {mean_reprojection:.2f} px")
    print(f"Adaptive Refreshes (quality): {quality_refresh_calls}")
    print(f"Adaptive Refreshes (max interval): {max_interval_refresh_calls}")
    print(f"Failed Refresh Attempts: {refresh_failures}")

    print("\n--- Robustness Metrics ---")
    print(f"Blur Rejected Frames: {blur_rejected_frames}")
    print(f"Paper Change Events: {paper_change_events}")

    print("\n--- State Distribution ---")
    for state_name, count in state_counts.items():
        print(f"{state_name}: {count}")

    print("\nFinal voted matrix:")

    if stable_matrix is None:
        print("No stable matrix was produced.")
    else:
        for row in stable_matrix:
            print(" ".join(row))

    print("====================================")

    return {
        "processed_frames": processed_frames,
        "full_detection_calls": full_detection_calls,
        "full_detection_ratio_percent": detection_ratio,
        "mean_time_ms": mean_ms,
        "estimated_fps": estimated_fps,
        "tracking_attempts": tracking_attempts,
        "tracking_successes": tracking_successes,
        "tracking_failures": tracking_failures,
        "tracking_success_rate_percent": tracking_rate,
        "mean_inliers": mean_inliers,
        "mean_reprojection_error": mean_reprojection,
        "quality_refresh_calls": quality_refresh_calls,
        "max_interval_refresh_calls": max_interval_refresh_calls,
        "refresh_failures": refresh_failures,
        "blur_rejected_frames": blur_rejected_frames,
        "paper_change_events": paper_change_events,
        "state_distribution": state_counts,
        "final_matrix": stable_matrix,
        "word_results": stable_word_results
    }
