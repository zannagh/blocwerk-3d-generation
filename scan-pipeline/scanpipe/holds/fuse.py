"""One outline from an image tracer's outline and the 3D shape: the image decides, the 3D shape limits how far it goes."""

import cv2
import numpy as np

from .outlines import label_holds, largest_piece, polygon

FLOOR_MM, FLOOR_SHARE, REACH = 3.0, 0.1, 1.6  # the 3D shape that limits the image outline: lower and wider than the 3D outline
LIMIT_MM, SMOOTH_MM, CLOSE_MM = 16.0, 8.0, 10.0  # radii
EDGE = 14  # grid cells round everything, so the smoothing has room
KEEP_SHARE = 0.6  # a fused outline covering less than this share of the hold's 3D shape does not replace the 3D outline
OFF_CENTRE = 0.6  # of the hold's half size: an image outline whose middle is further off belongs elsewhere
SIZE_LIMIT = 1.4  # an image outline taken alone may be at most this much wider than the hold


def disc(hm, mm: float) -> np.ndarray:  # mm: radius
    r = int(round(mm / hm.cell))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def smoothed(hm, mask: np.ndarray) -> np.ndarray:
    k = disc(hm, SMOOTH_MM)
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k)
    return cv2.morphologyEx(closed, cv2.MORPH_OPEN, k) > 0


def window_of(hm, det, ring):
    """Grid slices that hold both the detection's reach and the image outline (ring: grid columns and rows)."""
    x, y = hm.xy(det.a, det.b)
    r = det.half / hm.cell * (REACH + 0.1)
    lo = np.minimum(ring.min(0), [x - r, y - r]) - EDGE
    hi = np.maximum(ring.max(0), [x + r, y + r]) + EDGE
    x0, y0 = (int(max(0, v)) for v in lo)
    x1, y1 = (int(min(n, v)) for n, v in zip(hm.height.shape[::-1], hi))
    return None if x0 >= x1 or y0 >= y1 else (slice(y0, y1), slice(x0, x1))


def limited(hm, labels, index: int, win, ring, sure: bool) -> np.ndarray:
    """The grid mask the fused outline may cover: within LIMIT_MM of the 3D shape and off the neighbours."""
    shape = largest_piece(labels[win] == index + 2)
    if not shape.any():
        return shape
    if sure:
        image = np.zeros(shape.shape, np.uint8)
        cv2.fillPoly(image, [np.round(ring - [win[1].start, win[0].start]).astype(np.int32)], 1)
        mask = (image > 0) & (cv2.dilate(shape.astype(np.uint8), disc(hm, LIMIT_MM)) > 0)
    else:
        mask = cv2.morphologyEx(shape.astype(np.uint8), cv2.MORPH_CLOSE, disc(hm, CLOSE_MM)) > 0
    mask = smoothed(hm, mask & ~((labels[win] > 1) & (labels[win] != index + 2)))
    covered = (mask & shape).sum()
    return mask if covered >= KEEP_SHARE * shape.sum() else np.zeros_like(mask)


def fused(hm, labels, index: int, det, image_outline, sure: bool):
    """The fused outline in facet mm, or None where the surface does not support one.

    sure: False when the tracer only guessed (a circle or a rough shape); then the 3D shape is used instead."""
    if sure and not on_hold(det, image_outline):
        return None
    ring = np.stack(hm.xy(*np.asarray(image_outline, float).T), 1)
    win = window_of(hm, det, ring)
    if win is None:
        return None
    mask = limited(hm, labels, index, win, ring, sure)
    return polygon(hm, largest_piece(mask), win[1].start, win[0].start) if mask.any() else None


def on_hold(det, image_outline) -> bool:
    """Whether the outline's middle lies on the hold."""
    points = np.asarray(image_outline, float)
    centre = (points.min(0) + points.max(0)) / 2
    return bool(np.hypot(*(centre - (det.a, det.b))) <= det.half * OFF_CENTRE)


def usable_alone(det, image_outline, dets) -> bool:
    """Whether an image outline may stand for a hold without a 3D outline: on the hold, about its size, and not
    over another hold's middle."""
    points = np.asarray(image_outline, float)
    if not on_hold(det, image_outline) or np.ptp(points, axis=0).max() > 2 * det.half * SIZE_LIMIT:
        return False
    ring = points.astype(np.float32)
    return not any(o is not det and cv2.pointPolygonTest(ring, (float(o.a), float(o.b)), False) > 0 for o in dets)


def by_id(dets, image_outlines: dict) -> dict:
    """{detection id as text: traced outline}; refuses ids that more than one detection or entry carries."""
    traced = {str(k): v for k, v in image_outlines.items()}
    if len(traced) != len(image_outlines):
        raise ValueError("image outlines carry an id twice")
    seen = [str(d.id) for d in dets if str(d.id) in traced]
    twice = sorted({i for i in seen if seen.count(i) > 1})
    if twice:
        raise ValueError(f"image outlines cannot be matched: several detections have the id {', '.join(twice[:5])}")
    return traced


def fuse_outlines(hm, dets, image_outlines: dict) -> dict:
    """Fuses each detection's 3D outline with its image outline ({id: {"outlineMm", "sure"}}). Where nothing can be
    fused the 3D outline stays; a hold without one takes the image outline only when the tracer was sure and it lies
    on the hold. Returns how many were fused, kept as they were, taken from the image, and entries matching nothing."""
    traced = by_id(dets, image_outlines)
    labels = label_holds(hm, dets, FLOOR_MM, FLOOR_SHARE, REACH)
    count = {"fused": 0, "kept_3d": 0, "image_only": 0, "unmatched": len(set(traced) - {str(d.id) for d in dets})}
    for i, d in enumerate(dets):
        entry = traced.get(str(d.id))
        if not entry or len(entry.get("outlineMm") or []) < 3:
            continue
        sure = entry.get("sure", True)
        outline = fused(hm, labels, i, d, entry["outlineMm"], sure)
        if outline:
            d.outline, kind = outline, "fused"
        elif not d.outline and sure and usable_alone(d, entry["outlineMm"], dets):
            d.outline, kind = entry["outlineMm"], "image_only"
        else:
            kind = "kept_3d"
        count[kind] += 1
    return count
