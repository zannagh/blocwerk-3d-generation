"""One outline from an image tracer's outline and the 3D shape: the image decides, the 3D shape limits how far it goes."""

import cv2
import numpy as np

from .outlines import label_holds, largest_piece, polygon

FLOOR_MM, FLOOR_SHARE, REACH = 3.0, 0.1, 1.6  # the 3D shape that limits the image outline: lower and wider than the 3D outline
LIMIT_MM, SMOOTH_MM, CLOSE_MM = 16.0, 8.0, 10.0  # radii
EDGE = 14  # grid cells round everything, so the smoothing has room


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


def fused(hm, labels, index: int, det, image_outline, sure: bool):
    """The fused outline in facet mm, or the image outline itself where the surface shows nothing there.

    sure: False when the tracer only guessed (a circle or a rough shape); then the 3D shape is used instead."""
    ring = np.stack(hm.xy(*np.asarray(image_outline, float).T), 1)
    win = window_of(hm, det, ring)
    if win is None:
        return image_outline
    shape = largest_piece(labels[win] == index + 2)
    if not shape.any():
        return image_outline
    if sure:
        image = np.zeros(shape.shape, np.uint8)
        cv2.fillPoly(image, [np.round(ring - [win[1].start, win[0].start]).astype(np.int32)], 1)
        mask = (image > 0) & (cv2.dilate(shape.astype(np.uint8), disc(hm, LIMIT_MM)) > 0)
    else:
        mask = cv2.morphologyEx(shape.astype(np.uint8), cv2.MORPH_CLOSE, disc(hm, CLOSE_MM)) > 0
    mask = smoothed(hm, mask & ~((labels[win] > 1) & (labels[win] != index + 2)))
    if not mask.any():
        return image_outline
    return polygon(hm, largest_piece(mask), win[1].start, win[0].start) or image_outline


def fuse_outlines(hm, dets, image_outlines: dict) -> None:
    """Replaces the 3D outline of every detection that has an image outline ({id: {"outlineMm", "sure"}})."""
    labels = label_holds(hm, dets, FLOOR_MM, FLOOR_SHARE, REACH)
    for i, d in enumerate(dets):
        traced = image_outlines.get(d.id)
        if traced and len(traced["outlineMm"]) >= 3:
            d.outline = fused(hm, labels, i, d, traced["outlineMm"], traced.get("sure", True))
