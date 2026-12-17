"""Reading pictures and videos, and matching each "after" frame to its "before" frame."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
THUMB = (64, 36)


def read_image(path, flags=cv2.IMREAD_COLOR) -> np.ndarray:
    """cv2.imread that also works with non-ASCII paths on Windows."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), flags)
    if img is None:
        raise ValueError(f"cannot read the picture {path}")
    return img


class Clip:
    """A video, or a picture treated as a one-frame video. Frames are read forwards only."""

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        self.still = read_image(path) if self.path.suffix.lower() in IMAGES else None
        self.cap, self.pos, self.frame = None, -1, self.still
        if self.still is not None:
            self.fps, self.count = 1.0, 1
            self.size = self.still.shape[1], self.still.shape[0]
            return
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise ValueError(f"cannot read the video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.size = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def at(self, i: int) -> np.ndarray | None:
        """Frame i (the last readable one if the video ends early), or None past the end."""
        if self.still is not None:
            return self.still
        if i < self.pos:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.pos = -1
        while self.pos < i:
            if not self.cap.grab():
                return None
            self.pos += 1
            if self.pos == i:
                ok, self.frame = self.cap.retrieve()
                if not ok:
                    return None
        return self.frame


def fit(img: np.ndarray, size: tuple[int, int], mirror: bool = False) -> np.ndarray:
    """Centre-crop to the target shape, then resize."""
    w, h = size
    sh, sw = img.shape[:2]
    if sw * h > w * sh:
        cw = round(sh * w / h)
        x = (sw - cw) // 2
        img = img[:, x:x + cw]
    elif sw * h < w * sh:
        ch = round(sw * h / w)
        y = (sh - ch) // 2
        img = img[y:y + ch]
    if img.shape[1] != w or img.shape[0] != h:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if img.shape[1] > w else cv2.INTER_LINEAR)
    return cv2.flip(img, 1) if mirror else img


def _thumb(img, mirror=False) -> np.ndarray:
    """Small, brightness-normalised picture: keeps pose and layout, ignores most colour changes."""
    g = cv2.cvtColor(fit(img, THUMB, mirror), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return (g - g.mean()) / (g.std() + 4)


@dataclass
class Sync:
    offset: float = 0.0  # seconds to add to the "after" time to get the "before" time
    mirror: bool = False
    auto: bool = False


def find_sync(before: Clip, after: Clip, search: float = 2.0) -> Sync:
    """Find the time shift (and mirroring) that lines the two videos up best."""
    if before.count <= 1 or after.count <= 1:
        a = _thumb(after.at(0))
        plain, flipped = (float(np.abs(a - _thumb(before.at(0), m)).mean()) for m in (False, True))
        return Sync(0.0, flipped < plain * 0.8, True)
    picks = np.unique(np.linspace(0, after.count - 1, 24).astype(int))
    a = [(i / after.fps, t) for i in picks if (f := after.at(int(i))) is not None for t in [_thumb(f)]]
    last = a[-1][0] + search
    b = []
    for i in range(before.count):
        if i / before.fps > last or (f := before.at(i)) is None:
            break
        b.append((_thumb(f), _thumb(f, True)))
    if not a or not b:
        return Sync()
    stack = [np.stack([x[m] for x in b]) for m in (0, 1)]
    best = {}
    step = 1 / before.fps
    for m in (0, 1):
        for k in range(-int(search / step), int(search / step) + 1):
            cost, n = 0.0, 0
            for t, th in a:
                j = round((t + k * step) * before.fps)
                if 0 <= j < len(b):
                    cost += float(np.abs(th - stack[m][j]).mean())
                    n += 1
            if n >= max(2, len(a) * 0.6):
                best[m, k] = cost / n
    m, k = min(best, key=best.get)
    # Only leave the simple answer (no shift, no mirror) when something else is clearly better.
    if best[m, k] > best.get((0, 0), np.inf) * 0.95:
        m, k = 0, 0
    return Sync(k * step, bool(m), True)
