"""Arabic word labels for the OpenCV status bar."""
import numpy as np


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
