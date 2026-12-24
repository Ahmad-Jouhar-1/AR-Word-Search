import argparse
import sys
from collections import deque
from datetime import datetime
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np


TESTS_CAMERA = 0
TESTS_IMAGES = Path('Tests/Images')
TESTS_VIDEOS = Path('Tests/Videos')
SNAPSHOTS = Path('artifacts/t1/snapshots')
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.m4v'}
MAX_SKIPS_PER_READ = 8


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
                    p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in extensions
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
        if not self.capture.isOpened() and sys.platform == "win32":
            for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
                self.capture.release()
                self.capture = cv2.VideoCapture(index, backend)
                if self.capture.isOpened():
                    break
        self.check_capture()
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(self.fps) or self.fps <= 0:
            self.fps = 30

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
            frame = cv2.imdecode(np.fromfile(self.files[self.index], dtype=np.uint8), cv2.IMREAD_COLOR)
            return frame is not None, frame
        if self.is_camera:
            for _ in range(3):
                ok, frame = self.capture.read()
                if ok:
                    return True, frame
            return False, None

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
    """Extract ink with one fixed threshold profile for still and moving frames.

    motion_blur is accepted for existing callers. Motion quality remains
    available separately for tracking and recognition decisions.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    denoised = cv2.bilateralFilter(gray, 3, 15, 2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
    background = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel)
    # Normalize the ink contrast against the local paper brightness. A small
    # denominator floor limits noise amplification even in deep shadow.
    contrast = cv2.subtract(background, denoised)
    normalized = cv2.subtract(
        255, cv2.divide(contrast, cv2.max(background, 12), scale=255)
    )
    # A wider neighborhood and a low offset retain weak, blurred strokes.
    # Keep the profile fixed so motion classification cannot flash the mask.
    block_size, c = 27, 8
    binary = cv2.adaptiveThreshold(
        normalized, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV, block_size, c
    )
    # Require actual intensity contrast instead of discarding dark regions.
    # The absolute margin rejects small fluctuations amplified by normalization.
    min_contrast = 3
    binary = cv2.bitwise_and(binary, cv2.compare(contrast, min_contrast, cv2.CMP_GE))
    # In very dark regions, also require stronger relative contrast to avoid
    # turning dim background texture and sensor noise into foreground ink.
    dark_contrast_limit = 190
    reliable = cv2.bitwise_or(
        cv2.compare(background, 45, cv2.CMP_GE),
        cv2.compare(normalized, dark_contrast_limit, cv2.CMP_LE)
    )
    binary = cv2.bitwise_and(binary, reliable)
    return gray, normalized, binary


def save_snapshot(frame):
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    path = SNAPSHOTS / f'{datetime.now():%Y%m%d_%H%M%S_%f}.jpg'
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f'Cannot save snapshot: {path}')
    print(f'Saved: {path}')


def run(source=TESTS_CAMERA):
    media = VideoSource(source)
    window = 'AR Word Search'
    frame_times = deque(maxlen=30)
    frame_intervals = deque(maxlen=30)
    last_frame_time = None
    paused = finished = False
    show_binary = False
    previous_gray = None
    motion = 0.0
    motion_blur = False
    frame = None
    read_ms = preview_ms = preprocess_ms = 0.0

    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        while True:
            start = perf_counter()
            new_frame = False
            if not paused and not finished:
                ok, current = media.read(realtime=True)
                if ok:
                    read_ms = (perf_counter() - start) * 1000
                    frame = current
                    preview_start = perf_counter()
                    processing_frame = fit_preview(frame, 1280, 1280)
                    preview = fit_preview(processing_frame)
                    preview_ms = (perf_counter() - preview_start) * 1000
                    preprocess_start = perf_counter()
                    previous_gray, motion, _, motion_blur = motion_quality(processing_frame, previous_gray)
                    _, _, binary = preprocess(processing_frame, motion_blur)
                    preprocess_ms = (perf_counter() - preprocess_start) * 1000
                    new_frame = True
                    finished = media.is_image
                elif media.is_camera or frame is None:
                    raise RuntimeError(f'Cannot read {media.name}')
                else:
                    finished = True

            display = cv2.cvtColor(fit_preview(binary), cv2.COLOR_GRAY2BGR) if show_binary else preview.copy()
            fps = 1000 / median(frame_times) if frame_times else 0
            display_fps = 0
            if frame_intervals and not paused and not finished:
                display_fps = 1000 / median(frame_intervals)
            state = 'PLAYING'
            if media.is_image:
                state = 'IMAGE'
            elif finished:
                state = 'END'
            elif paused:
                state = 'PAUSED'
            position = f'{media.index + 1}/{len(media.files)} ' if media.files else ''
            lines = [
                f'{position}{media.name} | {state}',
                f'Display: {display_fps:.1f} | Processing: {fps:.1f} | Source: {media.fps:.1f} FPS' if not media.is_image else 'Image source',
                f'Read: {read_ms:.1f} ms | Preview: {preview_ms:.1f} ms | Prep: {preprocess_ms:.1f} ms',
                f'Proc: {processing_frame.shape[1]}x{processing_frame.shape[0]} | Skipped: {media.skipped_frames} | View: {"BINARY" if show_binary else "ORIGINAL"}',
                f'Motion: {motion:.1f} | {"MOTION BLUR" if motion_blur else "NORMAL"}',
                'N/P: next/previous | Space: pause | B: binary | S: save | Q: quit',
            ]
            for i, line in enumerate(lines):
                point = (8, 20 + i * 19)
                width = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
                scale = 0.45 * min(1, max(1, display.shape[1] - 16) / width)
                cv2.putText(display, line, point, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3)
                cv2.putText(display, line, point, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1)
            cv2.imshow(window, display)

            now = perf_counter()
            elapsed_ms = (now - start) * 1000
            if new_frame:
                frame_times.append(elapsed_ms)
                if last_frame_time is not None:
                    frame_intervals.append((now - last_frame_time) * 1000)
                last_frame_time = now
            if paused or finished:
                delay = 30
            else:
                delay = media.wait_ms()

            key = cv2.waitKey(delay) & 0xFF
            if key in (ord('q'), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(' '):
                paused = not paused
                media.playback_start = None
                previous_gray = None
                frame_intervals.clear()
                last_frame_time = None
            elif key == ord('s'):
                save_snapshot(frame)
            elif key == ord('b'):
                show_binary = not show_binary
            elif key in (ord('n'), ord('p')):
                if media.move(1 if key == ord('n') else -1):
                    frame = None
                    previous_gray = None
                    frame_times.clear()
                    frame_intervals.clear()
                    last_frame_time = None
                    paused = finished = False
    finally:
        media.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AR Word Search')
    parser.add_argument('--source', default='camera', help='camera, images, videos, camera index or path')
    args = parser.parse_args()
    sources = {'camera': TESTS_CAMERA, 'images': TESTS_IMAGES, 'videos': TESTS_VIDEOS}
    run(sources.get(args.source, args.source))
