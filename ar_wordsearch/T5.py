"""AR projection, occlusion and display"""
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np

LIVE_OCCLUSION = "YCrCb_Occlusion_Detection"  # Or "Missing_print"
MIRROR = False               # Use True only if input letters are mirrored
DEBUG = True                # Press D in the live window
BAR_HEIGHT = 96              # Pixels BELOW the frame, e.g. 80, 96 or 112

# AR lines and occlusion
LINE_OPACITY = 0.45          # 0 = invisible, 1 = opaque
LINE_WIDTH = 0.35            # Fraction of a cell
SMOOTH_ALPHA = 0.60          # Higher = follows motion faster
# Legacy mask for static tests
OCCLUSION_THRESHOLD = 12
VIDEO_MASK_SIDE = 160        # Smaller working grid for live video

WORD_COLORS = [
    (60, 76, 231),   # red
    (224, 135, 47),  # blue
    (96, 174, 39),   # green
    (18, 156, 243),  # orange
    (173, 68, 142),  # purple
    (133, 160, 22),  # teal
    (147, 67, 232),  # pink
    (42, 110, 141),  # ochre
    (197, 108, 78),
    (70, 92, 175),
]

if not isinstance(BAR_HEIGHT, int) or BAR_HEIGHT < 60:
    raise ValueError("Use an integer BAR_HEIGHT of at least 60 pixels.")


def png_bytes(frame: np.ndarray) -> bytes:
    success, data = cv2.imencode(".png", frame)
    if not success:
        raise OSError("Could not encode the frame as PNG.")
    return data.tobytes()


def save_snapshot(frame: np.ndarray, directory: Path) -> Path:
    data = png_bytes(frame)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = directory / f"snapshot_{stamp}_{uuid4().hex[:8]}.png"
    with path.open("xb") as file:
        file.write(data)
    return path


def fit_preview_size(frame, bounds=(960, 740)):
    height, width = frame.shape[:2]
    scale = min(1.0, bounds[0] / width, bounds[1] / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def window_is_open(title):
    try:
        return cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


# 05 | Draw one transparent BGRA layer
def create_overlay(grid, words):
    h, w = grid["dst"].shape[:2]
    canvas = np.zeros((h, w, 4), np.uint8)
    thickness = max(2, round(min(w / grid["cols"], h / grid["rows"]) * LINE_WIDTH))
    palette = {word: i for i, word in enumerate(dict.fromkeys(item["word"] for item in words))}
    for item in words:
        i = palette[item["word"]]
        if not item["found"]:
            continue
        path = item["path"]
        if not len(path):
            continue
        start, end = [
            tuple(np.rint(grid["cells"][tuple(rc)]["center"]).astype(int))
            for rc in (path[0], path[-1])
        ]
        color = (*WORD_COLORS[i % len(WORD_COLORS)], round(255 * LINE_OPACITY))
        cv2.line(canvas, start, end, color, thickness, cv2.LINE_AA)
        for point in (start, end):
            cv2.circle(canvas, point, thickness // 2, color, -1, cv2.LINE_AA)
    return canvas


# 06 | Rebuild only when the solution, grid size or style changes
class OverlayCache:
    def __init__(self):
        self.reset()

    def reset(self):
        self.overlay = self.last_signature = None
        self.redraw_count = 0

    def get_overlay(self, grid, words):
        paths = tuple(
            (v["word"], v["found"], tuple(map(tuple, v["path"])) if v["found"] else ())
            for v in words
        )
        geometry = (grid["dst"].shape[:2], grid["rows"], grid["cols"])
        style = (LINE_OPACITY, LINE_WIDTH, tuple(WORD_COLORS))
        key = (geometry, paths, style)
        if key != self.last_signature:
            self.overlay = create_overlay(grid, words)
            self.last_signature = key
            self.redraw_count += 1
        return self.overlay


# 07 | Inverse projection and alpha blending
def grid_corners(shape):
    h, w = shape[:2]
    return np.float32([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])


def transform(points, matrix):
    return cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2),
                                    np.asarray(matrix, np.float64)).reshape(-1, 2)


def project_overlay(frame, overlay, M_inv):
    """Warp premultiplied BGRA once, within the on-screen grid bounding box."""
    output = frame.copy()
    h, w = frame.shape[:2]
    corners = transform(grid_corners(overlay.shape), M_inv)
    x, y, bw, bh = cv2.boundingRect(corners)
    x0, y0 = max(0, x - 2), max(0, y - 2)
    x1, y1 = min(w, x + bw + 2), min(h, y + bh + 2)
    if x0 >= x1 or y0 >= y1:
        return output

    local = np.float64([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ M_inv
    layer = overlay.astype(np.float32)
    layer[:, :, 3] /= 255.0
    layer[:, :, :3] *= layer[:, :, 3:4]
    warped = cv2.warpPerspective(layer, local, (x1 - x0, y1 - y0))
    roi = output[y0:y1, x0:x1]
    blended = roi * (1.0 - warped[:, :, 3:4]) + warped[:, :, :3]
    roi[:] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return output


# 08 | Smooth small movements and follow large ones immediately
class PoseSmoother:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None

    def update(self, corners, cell_size):
        # Prevent averaging two different poses during fast motion or re-acquisition.
        if self.last is None or np.linalg.norm(corners - self.last, axis=1).max() > 0.4 * cell_size:
            self.last = corners.copy()
        else:
            self.last += SMOOTH_ALPHA * (corners - self.last)
        return self.last.copy()


# ==================================================
# 09 | Occlusion Detection using YCrCb
# ==================================================

def video_mask(grid_bgr):

    h, w = grid_bgr.shape[:2]

    # 1. Reduce image size for faster processing
    scale = min(1.0, VIDEO_MASK_SIDE / max(h, w))

    small = cv2.resize(
        grid_bgr,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA
    )

    # 2. Convert BGR to YCrCb
    ycrcb = cv2.cvtColor(
        small, cv2.COLOR_BGR2YCrCb
    )

    # Extract Cr and Cb channels
    chroma = ycrcb[:, :, 1:].astype(np.float32)

    # 3. Estimate the paper color
    paper = np.median(chroma, axis=(0, 1))

    # Calculate color difference
    distance = np.linalg.norm(
        chroma - paper,
        axis=2
    )

    # 4. Create binary occlusion mask
    raw = (
        distance > OCCLUSION_THRESHOLD
    ).astype(np.uint8) * 255

    # 5. Remove noise
    opening_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)
    )

    raw = cv2.morphologyEx(
        raw,
        cv2.MORPH_OPEN,
        opening_kernel
    )

    # 6. Close small gaps
    closing_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (7, 7)
    )

    raw = cv2.morphologyEx(
        raw,
        cv2.MORPH_CLOSE,
        closing_kernel
    )

    # 7. Find occluded regions
    contours, _ = cv2.findContours(
        raw,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    mask = np.zeros_like(raw)

    min_area = 0.005 * raw.size

    # Keep significant regions only
    for contour in contours:

        if cv2.contourArea(contour) > min_area:

            cv2.drawContours(
                mask,
                [contour],
                -1,
                255,
                cv2.FILLED
            )

    # 8. Restore original grid size
    return cv2.resize(
        mask,
        (w, h),
        interpolation=cv2.INTER_NEAREST
    )


# ==================================================
# Apply Occlusion Mask
# ==================================================

def apply_occlusion_mask(overlay, mask):

    visible = overlay.copy()

    # Remove drawing over occluded regions
    visible[mask > 0] = 0

    return visible

# Standalone factory. Supply a clean, rectified 256 x 256 BGR reference.
def make_t5_occlusion(reference):
    import numpy as np
    import cv2 as cv
    def split(img):
        return cv.split(cv.cvtColor(img,cv.COLOR_BGR2YCrCb))
    small=cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3))
    wide=cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9))
    y0,r0,b0=split(reference)
    low,high=cv.erode(y0,small),cv.dilate(y0,small)
    def mask(aligned):
        y,r,b=split(aligned)
        chroma=cv.max(cv.absdiff(r,r0),cv.absdiff(b,b0))
        light=cv.max(cv.subtract(low,y),cv.subtract(y,high))
        m=cv.inRange(chroma,9,255)|cv.inRange(light,95,255)
        m=cv.morphologyEx(m,cv.MORPH_CLOSE,wide)
        m=cv.morphologyEx(m,cv.MORPH_OPEN,small)
        _,labels,stats,_=cv.connectedComponentsWithStats(m)
        keep=np.uint8(stats[:,cv.CC_STAT_AREA]>=25)*255
        keep[0]=0
        return cv.dilate(keep[labels],small)
    return mask

# Exploratory extension for large light objects. Not part of model selection.
def missing_print(base, ref):
    import cv2 as cv
    def gray(x): return cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    def ellipse(k): return cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    dark=cv.inRange(gray(ref),0,130)
    def step(x):
        m=base(x)
        lost=dark & cv.inRange(cv.erode(gray(x),ellipse(7)),145,255)
        _,l,stats,_=cv.connectedComponentsWithStats(lost)
        keep=np.uint8(stats[:,4]>=15)*255
        keep[0]=0
        region=cv.morphologyEx(keep[l],cv.MORPH_CLOSE,np.ones((31,31),np.uint8))
        _,l,stats,_=cv.connectedComponentsWithStats(region)
        keep=np.uint8(stats[:,4]>=3000)*255
        keep[0]=0
        blob=keep[l]
        if cv.countNonZero(blob):
            near=cv.dilate(blob,np.ones((61,61),np.uint8))
            hull=cv.convexHull(cv.findNonZero(blob|(near&m)))
            cv.fillConvexPoly(m,hull,255)
        return m
    return step

class LiveOcclusion:
    """Mask colored objects, thick dark objects and cells with missing print."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.reference = None

    def status(self):
        return "Occlusion mask"

    def __call__(self, grid):
        h, w = grid.shape[:2]
        # The canonical grid has 40 pixels per cell; 20 is enough for masks.
        rows, cols = max(1, h // 40), max(1, w // 40)
        size = (cols*20, rows*20)
        small = cv2.resize(grid, size, interpolation=cv2.INTER_AREA)
        y, cr, cb = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb))
        background = cv2.morphologyEx(y, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
        ink = cv2.divide(cv2.subtract(background, y), cv2.max(background, 12), scale=255)
        # Skin, phones and other colored objects form contiguous regions.
        chroma = np.column_stack((cr.ravel(), cb.ravel())).astype(np.float32)
        paper = np.median(chroma[y.ravel() >= np.percentile(y, 50)], axis=0)
        distance = np.linalg.norm(chroma-paper, axis=1).reshape(y.shape)
        mask = np.uint8(distance > 17)*255
        thick = cv2.morphologyEx(np.uint8(ink > 80)*255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask |= thick
        # Inside a large black object the local background is also black.
        # Compare with paper brightness and discard thin strokes and isolated letters.
        dark = np.uint8(y < .63 * np.percentile(y, 75))*255
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
        keep = np.uint8(stats[:, cv2.CC_STAT_AREA] >= 100)*255
        keep[0] = 0
        mask |= keep[labels]
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        if self.reference is not None and self.reference.shape == grid.shape:
            ref = cv2.cvtColor(cv2.resize(self.reference, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            ref_bg = cv2.morphologyEx(ref, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
            ref_ink = cv2.divide(cv2.subtract(ref_bg, ref), cv2.max(ref_bg, 12), scale=255)
            # Missing print (e.g. white paper covering the letters) is assessed per cell.
            def density(m):
                return (m > 35).reshape(rows, 20, cols, 20)[:, 3:17, :, 3:17].mean((1, 3))
            missing = (density(ref_ink) > .035) & (density(ink) < .20*density(ref_ink))
            # Ignore isolated missing letters from blur; contiguous blank cells are occlusion.
            neighbors = cv2.filter2D(missing.astype(np.float32), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
            missing &= neighbors >= 2
            mask |= np.repeat(np.repeat(missing.astype(np.uint8)*255, 20, axis=0), 20, axis=1)
        return cv2.resize(cv2.dilate(mask, np.ones((3, 3), np.uint8)), (w, h), interpolation=cv2.INTER_NEAREST)


def align_to_print(overlay, current, mask, rows, cols):
    """Correct small non-planar offsets using the visible printed cell centers."""
    h, w = overlay.shape[:2]
    size = (cols*32, rows*32)
    gray = cv2.cvtColor(cv2.resize(current, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contrast = cv2.divide(cv2.subtract(background, gray), cv2.max(background, 12), scale=255)
    tiles = (contrast > 35).reshape(rows, 32, cols, 32).transpose(0, 2, 1, 3)
    tiles[:, :, :2] = tiles[:, :, -2:] = False
    tiles[:, :, :, :2] = tiles[:, :, :, -2:] = False
    x, y = tiles.any(axis=2), tiles.any(axis=3)
    left, right = x.argmax(axis=2), 31-x[:, :, ::-1].argmax(axis=2)
    top, bottom = y.argmax(axis=2), 31-y[:, :, ::-1].argmax(axis=2)
    dx = (left+right-31)/2
    dy = (top+bottom-31)/2
    covered = cv2.resize(mask, (cols, rows), interpolation=cv2.INTER_AREA) > 40
    valid = (tiles.mean((2, 3)) > .015) & (right-left < 27) & (bottom-top < 27)
    valid &= (np.abs(dx) < 10) & (np.abs(dy) < 10) & ~covered
    weight = cv2.blur(valid.astype(np.float32), (3, 3))
    dx = cv2.blur((dx*valid).astype(np.float32), (3, 3))/np.maximum(weight, .1)
    dy = cv2.blur((dy*valid).astype(np.float32), (3, 3))/np.maximum(weight, .1)
    if np.max(np.hypot(dx, dy)) < 1.4:
        return overlay
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    xx -= cv2.resize(dx, (w, h))*w/(cols*32)
    yy -= cv2.resize(dy, (w, h))*h/(rows*32)
    return cv2.remap(overlay, xx, yy, cv2.INTER_LINEAR)


# 10 | Append a full-width status bar below the image
_NAVY = (93, 55, 24)
_WHITE = (255, 255, 255)
_GRAY = (130, 118, 110)
_CORAL = (125, 128, 240)
_FONT = cv2.FONT_HERSHEY_DUPLEX


def _rounded_box(image, x, y, w, h, color, radius=9):
    x2, y2 = x + w - 1, y + h - 1
    r = min(radius, w // 2, h // 2)
    cv2.rectangle(image, (x + r, y), (x2 - r, y2), color, -1)
    cv2.rectangle(image, (x, y + r), (x2, y2 - r), color, -1)
    for cx in (x + r, x2 - r):
        for cy in (y + r, y2 - r):
            cv2.circle(image, (cx, cy), r, color, -1, cv2.LINE_AA)


def _text(panel, text, x, cy, scale, color=_WHITE):
    height = cv2.getTextSize(text, _FONT, scale, 1)[0][1]
    cv2.putText(panel, text, (x, cy + height // 2), _FONT, scale, color, 1, cv2.LINE_AA)


# Arabic labels for the T5 status bar.
class ArabicWordFont:
    def __init__(self):
        from arabic_reshaper import reshape
        from bidi.algorithm import get_display
        from PIL import ImageFont

        self.reshape = reshape
        self.get_display = get_display
        for name in ("arial.ttf", "DejaVuSans.ttf", "Geeza Pro.ttc", "Arial Unicode.ttf"):
            try:
                self.font = ImageFont.truetype(name, 38, layout_engine=ImageFont.Layout.BASIC)
                break
            except OSError:
                continue
        else:
            raise RuntimeError("Arabic labels need an installed Arabic font such as Arial.")

    def width(self, word):
        text = self.get_display(self.reshape(word), base_dir="R")
        left, _, right, _ = self.font.getbbox(text)
        return right - left

    def draw(self, panel, word, x, center_y, scale):
        if scale <= 0:
            return
        text = self.get_display(self.reshape(word), base_dir="R")
        font = self.font.font_variant(size=max(1, round(self.font.size * scale)))
        mask = font.getmask(text, mode="L")
        width, height = mask.size
        y = center_y - height // 2
        width = min(width, panel.shape[1] - x)
        if width <= 0 or height == 0:
            return
        alpha = np.asarray(mask, dtype=np.float32).reshape(height, -1)[:, :width, None] / 255
        region = panel[y:y + height, x:x + width]
        region += np.rint((255 - region) * alpha).astype(np.uint8)


@lru_cache(maxsize=8)
def _word_panel(width, height, entries, palette, word_font=None):
    # Cache only the words. FPS and state are drawn on a fresh copy.
    panel = np.full((height, width, 3), _NAVY, np.uint8)
    pad = max(4, round(width * 0.015))
    start = round(width * 0.17)
    box_h = round(height * 0.29)
    gap = max(3, round(min(height / 13, width / 145)))
    if not entries:
        _text(panel, "Waiting for word results...", pad, round(0.61 * height), min(0.6, width / 550))
        return panel
    count = sum(found for _, found in entries)

    for found, title, cy in [(True, f"FOUND {count}/{len(entries)}", round(height * 0.44)),
                             (False, "NOT FOUND", round(height * 0.80))]:
        row = [(i, word) for i, (word, ok) in enumerate(entries) if ok == found]
        label_scale = min(height / 142, (start - 2 * pad) / 186)
        _text(panel, title, pad, cy, label_scale)

        # Fit the text and padding to the available row, keeping the bar full width.
        lengths = [
            cv2.getTextSize(word, _FONT, 1, 1)[0][0] if word_font is None
            else word_font.width(word)
            for _, word in row
        ]
        space = width - start - pad - len(row) * (3 * gap + 1)
        scale = max(.05, min(height / 152, space / max(1, sum(lengths))))
        x, y = start, cy - box_h // 2
        for (index, word), length in zip(row, lengths):
            box_w = round(length * scale) + 2 * gap
            if found:
                _rounded_box(panel, x, y, box_w, box_h, palette[index % len(palette)], 5)
            else:
                _rounded_box(panel, x, y, box_w, box_h, _CORAL, 5)
                _rounded_box(panel, x + 2, y + 2, box_w - 4, box_h - 4, _GRAY, 4)
            if word_font is None:
                _text(panel, word, x + gap, cy, scale)
            else:
                word_font.draw(panel, word, x + gap, cy, scale)
            x += box_w + gap
    return panel


def draw_status_bar(frame, word_results, state, fps=None, *, extra="", word_font=None):
    width = frame.shape[1]
    h = BAR_HEIGHT
    grouped = {}
    for item in word_results:
        grouped.setdefault(item["word"], []).append(item)
    entries = tuple((word + ("?" if all(x.get("uncertain") for x in items) else ""),
                     any(x["found"] for x in items)) for word, items in grouped.items())
    panel = _word_panel(width, h, entries, tuple(WORD_COLORS), word_font).copy()
    title = state
    if fps is not None:
        title += f"   |   FPS {fps:.1f}"
    if extra:
        title += "   |   " + extra
    pad = max(4, round(width * 0.015))
    length = cv2.getTextSize(title, _FONT, 1, 1)[0][0]
    scale = min(h / 190, (width - 2 * pad) / max(length, 1))
    _text(panel, title, pad, round(h * 0.14), scale, (255, 227, 181))
    return np.vstack((frame, panel))


# 11 | T5Renderer | One call per frame
class T5Renderer:
    """Create one renderer per stream. Call reset() when the paper changes."""

    def __init__(self, mask_fn=video_mask, *, word_font=None):
        self.cache = OverlayCache()
        self.smoother = PoseSmoother()
        self.mask_fn = mask_fn
        self.word_font = word_font
        self.reset()

    def reset(self):
        self.cache.reset()
        self.smoother.reset()
        self.geometry = self.M_inv = self.mask = None

    def render(
        self,
        frame,
        grid,
        words,
        *,
        M_inv=None,
        state="DETECTED",
        valid=True,
        fps=None,
        mask=None,
        debug=False,
        demo=False,
        show_bar=True,
        timings="",
    ):
        """Use a fresh T4 grid-to-frame M_inv when available.

        mask is optional and must match grid['dst']. On a tracked frame, the
        original T2 image may be stale, so sample the current camera frame.
        """
        state = str(state).upper()
        label = f"DEMO / {state}" if demo else state
        if isinstance(self.mask_fn, LiveOcclusion):
            label += " | " + self.mask_fn.status()
        if not valid or grid is None or state in ("SEARCH", "LOST"):
            self.reset()
            if show_bar:
                return draw_status_bar(frame, [], label, fps, extra=timings if debug else "")
            return frame.copy()

        # Reset when the image or grid dimensions change.
        h, w = grid["dst"].shape[:2]
        geometry = (h, w, grid["rows"], grid["cols"], frame.shape[:2])
        if self.geometry != geometry:
            self.reset()
            self.geometry = geometry

        # Use the current pose and smooth its four corners.
        pose = grid["M_inv"] if M_inv is None else M_inv
        pose = np.asarray(pose, dtype=np.float64)
        if pose.shape != (3, 3) or not np.isfinite(pose).all():
            raise ValueError("Expected a finite 3x3 grid-to-frame homography")
        src = grid_corners((h, w))
        corners = transform(src, pose)
        ring = corners[[0, 1, 3, 2]]
        if (
            not np.isfinite(ring).all()
            or not cv2.isContourConvex(ring)
            or cv2.contourArea(ring) < 1
        ):
            return self.render(frame, None, [], state="LOST", fps=fps, demo=demo, show_bar=show_bar)
        cell_size = min(
            np.linalg.norm(corners[1] - corners[0]) / grid["cols"],
            np.linalg.norm(corners[2] - corners[0]) / grid["rows"],
        )
        smooth = self.smoother.update(corners, cell_size)
        self.M_inv = cv2.getPerspectiveTransform(src, smooth)

        # Re-sample the live frame if the tracker or smoothing changed the pose.
        current = grid["dst"]
        if mask is None and not any(word["found"] for word in words):
            mask = np.zeros((h, w), np.uint8)
        if mask is None:
            if M_inv is not None or not np.array_equal(corners, smooth):
                current = cv2.warpPerspective(
                    frame, self.M_inv, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
                )
            mask = self.mask_fn(current)
        self.mask = np.asarray(mask)

        # Hide only the covered pixels, leaving the cached layer intact.
        base = self.cache.get_overlay(grid, words)
        if any(word["found"] for word in words):
            base = align_to_print(base, current, self.mask, grid["rows"], grid["cols"])
        visible = apply_occlusion_mask(base, self.mask)
        output = project_overlay(frame, visible, self.M_inv)

        extra = ""
        if debug:
            border = np.rint(smooth[[0, 1, 3, 2]]).astype(np.int32)
            cv2.polylines(output, [border], True, (80, 235, 70), 2, cv2.LINE_AA)
            contours, _ = cv2.findContours(
                (self.mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for curve in contours:
                pts = np.rint(transform(curve, self.M_inv)).astype(np.int32)
                cv2.polylines(output, [pts], True, (0, 190, 255), 2, cv2.LINE_AA)
            covered = 100 * np.count_nonzero(self.mask) / self.mask.size
            extra = (
                f"Mask {covered:.1f}%   Draws {self.cache.redraw_count}   "
                f"{grid.get('method', '')}   {timings}"
            )
        return draw_status_bar(
            output, words, label, fps, extra=extra, word_font=self.word_font
        ) if show_bar else output


def reprojection_error(grid_shape, M_inv, reference):
    """Corner order: TL, TR, BL, BR. Do not pass T2's own detected corners."""
    predicted = transform(grid_corners(grid_shape), M_inv)
    reference = np.asarray(reference, np.float64)
    if reference.shape != (4, 2) or not np.isfinite(reference).all():
        raise ValueError("Provide four finite (x, y) reference points")
    errors = np.linalg.norm(predicted - reference, axis=1)
    return {
        "projected": predicted,
        "per_corner_px": errors,
        "mean_px": float(errors.mean()),
        "rmse_px": float(np.sqrt(np.mean(errors ** 2))),
        "max_px": float(errors.max()),
    }
