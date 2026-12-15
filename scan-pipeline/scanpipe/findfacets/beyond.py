"""The main wall's edge from its holds: a wide part of the found plane far beyond the holds (a room wall flush with the
climbing wall, found as one plane with it) is split off, so that a person can decide about it."""

import cv2
import numpy as np

from .regions import CELL
from .surface import Surface

MIN_HOLDS = 30  # cells with holds
REACH_M = 0.35  # holds closer than twice this belong to one field; the field reaches this far past its outer holds
WIDE_M = 0.6  # only parts at least this wide and deep are split off; thin strips at the edge stay, unless they lie
# within half that of a part: then they are the part's rim
MIN_M2 = 0.5


def hold_field(holds: np.ndarray, lo: np.ndarray, shape) -> np.ndarray:
    """Convex hull of the biggest group of holds, grown by REACH_M; a grid mask."""
    grid = np.zeros(shape, np.uint8)
    ij = np.clip(((holds - lo) / CELL).astype(int), 0, np.array(shape) - 1)
    grid[ij[:, 0], ij[:, 1]] = 1
    r = int(round(REACH_M / CELL))
    grown = cv2.dilate(grid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    _, label, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    group = np.argwhere(label == 1 + int(np.argmax(stats[1:, 4])))
    field = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(field, cv2.convexHull(group[:, ::-1].astype(np.int32)), 1)
    return field


def beyond_holds(s: Surface) -> tuple[np.ndarray, np.ndarray] | None:
    """(grid with the wide parts beyond the hold field numbered 1, 2, .., the grid's corner) or None."""
    if s.holds is None or len(s.holds) < MIN_HOLDS:
        return None
    lo = s.solid.min(0) - CELL
    ij = np.round((s.solid - lo) / CELL).astype(int)
    shape = tuple(ij.max(0) + 2)
    grid = np.zeros(shape, np.uint8)
    grid[ij[:, 0], ij[:, 1]] = 1
    outside = grid & (1 - hold_field(s.holds, lo, shape))
    k = int(round(WIDE_M / CELL))
    wide = cv2.morphologyEx(outside, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    count, label, stats, _ = cv2.connectedComponentsWithStats(wide, connectivity=8)
    big = [i for i in range(1, count) if stats[i, 4] * CELL ** 2 >= MIN_M2]
    parts = np.zeros(label.shape, int)
    r = int(round(WIDE_M / 2 / CELL))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    for k, i in enumerate(big):
        near = cv2.dilate((label == i).astype(np.uint8), disc) & outside  # the strips the opening left at its rim
        parts[(near > 0) & (parts == 0)] = k + 1
    return (parts, lo) if big else None


def split(s: Surface) -> list[np.ndarray] | None:
    """[points on the wall side, points of each part beyond the holds] or None when nothing wide lies beyond."""
    found = beyond_holds(s)
    if found is None:
        return None
    cut, lo = found
    a, b, _ = s.local(s.points)
    ij = np.floor((np.stack([a, b], 1) - lo) / CELL + 0.5).astype(int)
    ok = (ij >= 0).all(1) & (ij[:, 0] < cut.shape[0]) & (ij[:, 1] < cut.shape[1])
    part = np.zeros(len(ij), int)
    part[ok] = cut[ij[ok, 0], ij[ok, 1]]
    return [s.points[part == k] for k in range(cut.max() + 1)]
