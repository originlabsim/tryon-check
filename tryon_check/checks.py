"""The checks. Each one compares the "after" video with the "before" video, frame by frame.

Only the clothes may change. Everything outside the clothes of *both* pictures is "protected":
background, hair, face and bare skin. A long sleeve that becomes a short one is therefore fine.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import models
from .video import Clip, Sync, find_sync, fit

MAX_SIDE = 960  # pictures are analysed at no more than this size
VISIBLE = 10.0  # colour difference (CIE76 delta E) that counts as "changed"; about 2.3 is just noticeable
REGIONS = {"background": models.BACKGROUND, "hair": models.HAIR, "face": models.FACE, "skin": models.SKIN}


# ---------------------------------------------------------------- what changed

def lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)


def change_map(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Colour difference per pixel that a small shift or re-drawn fine texture cannot explain.

    Each "after" pixel is compared with the range of colours found near the same place in "before".
    """
    s = before.shape[1] / 640
    k = 2 * max(1, round(3 * s)) + 1  # about 7 px wide at 640 px
    a, b = (cv2.GaussianBlur(lab(x), (0, 0), 1.2 * s) for x in (after, before))
    box = np.ones((k, k), np.uint8)
    d = np.maximum(cv2.erode(b, box) - a, a - cv2.dilate(b, box)).clip(0)
    return cv2.GaussianBlur(np.sqrt((d ** 2).sum(-1)), (0, 0), 1.2 * s)


def clothes(seg: np.ndarray) -> np.ndarray:
    """Where the clothes are, without stray specks (a pattern that leaks into the sky, for example)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((seg == models.CLOTHES).astype(np.uint8))
    if n < 2:
        return np.zeros(seg.shape, bool)
    area = stats[:, cv2.CC_STAT_AREA].copy()
    area[0] = 0
    return (area >= 0.1 * area.max())[labels] & (labels > 0)


def clothes_zone(seg_before: np.ndarray, seg_after: np.ndarray) -> np.ndarray:
    """Where changes are allowed: the clothes of either picture, plus a margin for soft edges."""
    zone = (clothes(seg_before) | clothes(seg_after)).astype(np.uint8)
    k = 2 * max(2, round(zone.shape[1] * 0.02)) + 1
    return cv2.dilate(zone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)


# ---------------------------------------------------------------- garment colour

def palette(img: np.ndarray, mask: np.ndarray, colours: int = 6) -> np.ndarray | None:
    """Main colours inside the mask: rows of [share, L, a, b]."""
    px = lab(img)[mask]
    if len(px) < 200:
        return None
    px = px[:: max(1, len(px) // 4000)].astype(np.float32)
    cv2.setRNGSeed(0)
    _, who, centre = cv2.kmeans(px, colours, None, (3, 30, 0.5), 2, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(who.ravel(), minlength=colours) / len(px)
    return np.column_stack([share, centre]).astype(np.float32)


def palette_distance(a: np.ndarray, b: np.ndarray) -> float:
    """How far one set of colours must move to become the other (earth mover's distance).

    Lightness counts half: a studio photo and a dim room light the same garment differently.
    """
    a, b = a.copy(), b.copy()
    a[:, 1] *= 0.5
    b[:, 1] *= 0.5
    return float(cv2.EMD(a, b, cv2.DIST_L2)[0])


def garment_mask(photo: np.ndarray, seg: np.ndarray | None = None) -> np.ndarray:
    """The garment in a product photo: worn clothes if a person is in it, else whatever is not backdrop."""
    if photo.ndim == 3 and photo.shape[2] == 4 and (photo[..., 3] < 128).mean() > 0.02:
        return photo[..., 3] >= 128
    if seg is not None and (seg == models.FACE).mean() > 0.005 and (seg == models.CLOTHES).mean() > 0.02:
        return seg == models.CLOTHES
    img = lab(cv2.GaussianBlur(photo[..., :3], (0, 0), 1))
    edge = np.concatenate([img[:4].reshape(-1, 3), img[-4:].reshape(-1, 3), img[:, :4].reshape(-1, 3), img[:, -4:].reshape(-1, 3)])
    backdrop = np.sqrt(((img - np.median(edge, axis=0)) ** 2).sum(-1)) < 8
    # Only backdrop that touches the border: a white stripe inside the garment stays garment.
    n, labels = cv2.connectedComponents(backdrop.astype(np.uint8))
    rim = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    mask = ~(backdrop & np.isin(labels, rim[rim > 0]))
    return mask if mask.mean() > 0.02 else np.ones_like(mask)


# ---------------------------------------------------------------- the run

@dataclass
class Frame:
    time: float
    same_face: float | None = None  # cosine similarity; None when "before" has no usable face
    face_lost: bool = False
    changed: dict = field(default_factory=dict)  # region -> % of its pixels that visibly changed
    outside: float = 0.0  # the same, over everything outside the clothes
    clothes: float | None = None  # % of the original clothes that visibly changed
    motion_before: float | None = None
    motion_after: float | None = None
    garment: float | None = None


def _near(face, others):
    """The face closest to the given one, if it is close enough to be the same head."""
    c = face[:2] + face[2:4] / 2
    dist = [float(np.hypot(*(c - (o[:2] + o[2:4] / 2)))) for o in others]
    if not dist or min(dist) > max(face[2], face[3]):
        return None
    return others[int(np.argmin(dist))]


class Motion:
    """Average frame-to-frame movement outside the clothes, over every frame of the video.

    Every frame matters: these models work in groups of 4 or 8 frames, so looking at each 4th frame
    would see only the joins, or none of them.
    """

    def __init__(self, size):
        s = min(1.0, 320 / max(size))
        self.size = max(1, round(size[0] * s)), max(1, round(size[1] * s))
        self.last, self.seen, self.mask = None, [], None

    def add(self, *pair):
        now = [cv2.GaussianBlur(cv2.cvtColor(cv2.resize(x, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), (0, 0), 0.8)
               for x in pair]
        if self.last is not None and self.mask is not None and self.mask.any():
            self.seen.append([float(cv2.absdiff(n, p)[self.mask].mean()) for n, p in zip(now, self.last)])
        self.last = now

    def protect(self, zone):
        self.mask = cv2.resize((~zone).astype(np.uint8), self.size, interpolation=cv2.INTER_NEAREST).astype(bool)

    def take(self):
        """Mean movement (before, after) since the last call."""
        got, self.seen = self.seen, []
        return tuple(np.mean(got, axis=0).tolist()) if got else (None, None)


def analyse(before: Clip, after: Clip, garment=None, sync: Sync | None = None, max_frames: int = 150, on_frame=None):
    """Run every check. `on_frame(i, before, after, change, zone)` is called for each analysed frame."""
    segment, faces = models.Segmenter(), models.Faces()
    sync = sync or find_sync(before, after)
    s = min(1.0, MAX_SIDE / max(after.size))
    size = round(after.size[0] * s), round(after.size[1] * s)

    target = None
    if garment is not None:
        rgb = garment[..., :3]
        target = palette(rgb, garment_mask(garment, segment(np.ascontiguousarray(rgb))))

    def pair(i):
        a = after.at(i)
        j = round((i / after.fps + sync.offset) * before.fps) if before.count > 1 else 0
        b = before.at(j) if 0 <= j else None
        return (None, None) if a is None or b is None else (fit(b, size, sync.mirror), fit(a, size))

    step = max(1, -(-after.count // max_frames))
    frames: list[Frame] = []
    motion = Motion(size)
    for i in range(max(1, after.count)):
        b, a = pair(i)
        if b is None:
            continue
        motion.add(b, a)
        if i % step:
            continue
        f = Frame(i / after.fps)
        seg_b, seg_a = segment(b), segment(a)
        zone = clothes_zone(seg_b, seg_a)
        change = change_map(b, a)
        bad = (change > VISIBLE) & ~zone
        f.outside = 100 * float(bad.sum() / max(1, (~zone).sum()))
        worn_before = clothes(seg_b)
        if worn_before.mean() > 0.003:
            f.clothes = 100 * float((change[worn_before] > VISIBLE / 2).mean())
        for name, c in REGIONS.items():
            area = (seg_b == c) & ~zone
            if area.mean() > 0.003:  # skip regions too small to judge
                f.changed[name] = 100 * float(bad[area].mean())

        found = faces.find(b)
        if found and min(found[0][2:4]) >= 24:
            twin = _near(found[0], faces.find(a))
            f.face_lost = twin is None
            if twin is not None:
                f.same_face = faces.similarity(b, found[0], a, twin)
        f.motion_before, f.motion_after = motion.take()
        motion.protect(zone)
        if target is not None:
            worn = palette(a, clothes(seg_a))
            f.garment = None if worn is None else palette_distance(worn, target)
        frames.append(f)
        if on_frame:
            on_frame(len(frames) - 1, b, a, change, zone)
    if not frames:
        raise ValueError("the two videos do not overlap in time: check --offset")
    return frames, sync
