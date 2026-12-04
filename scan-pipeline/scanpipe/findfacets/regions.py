"""What a surface covers: its solid cells, hold relief, how often it was filmed, and its convex outline."""

import cv2
import numpy as np

from .surface import Surface

CELL = 0.03
FRONT = (0.015, 0.20)  # m in front of the plane that count as relief
MAX_VIEW = 3.0
CLOSE, JOIN, FILL = 7, 13, 17  # cells: close small gaps, join near parts, fill what volumes hide
TRIM = 5  # cells: whiskers thinner than this are not part of the outline
OUTLINE_TOL = 0.04  # m, simplification of the outline
SOLID = 5  # cells: relief this wide all round is a block, not holds


def rasterise(a, b, lo, shape) -> np.ndarray:
    i, j = ((a - lo[0]) / CELL).astype(int), ((b - lo[1]) / CELL).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < shape[0]) & (j < shape[1])
    grid = np.zeros(shape, np.uint8)
    grid[i[ok], j[ok]] = 1
    return grid


def padded(op, grid, kernel):
    """A closing or opening that does not stick to the grid's border."""
    k = kernel.shape[0]
    return cv2.morphologyEx(np.pad(grid, k), op, kernel)[k:-k, k:-k]


def body(on: np.ndarray) -> np.ndarray:
    """The largest patch plus near patches (the surface goes on behind volumes), with gaps filled."""
    solid = padded(cv2.MORPH_CLOSE, on, np.ones((CLOSE, CLOSE), np.uint8))
    count, label, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    keep = label == 1 + int(np.argmax(stats[1:, 4]))
    reach = cv2.dilate(keep.astype(np.uint8), np.ones((JOIN, JOIN), np.uint8)) > 0
    for k in range(1, count):
        part = label == k
        if stats[k, 4] > 30 and reach[part].any():
            keep |= part
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (FILL, FILL))
    return padded(cv2.MORPH_CLOSE, keep.astype(np.uint8), disc)


def measure(s: Surface, points: np.ndarray) -> Surface:
    """Fills in solid, area, support and relief from all scan points."""
    a, b, _ = s.local(s.points)
    lo = np.array([a.min(), b.min()]) - 0.1
    shape = tuple(((np.array([a.max(), b.max()]) + 0.1 - lo) / CELL).astype(int) + 1)
    on = rasterise(a, b, lo, shape)
    full = body(on)
    s.solid = (np.argwhere(full) + 0.5) * CELL + lo
    s.area = float(full.sum() * CELL ** 2)
    s.support = float((on & full).sum() / full.sum())
    a, b, h = s.local(points)
    near = (h > FRONT[0]) & (h < FRONT[1])
    inner = cv2.erode(full, np.ones((5, 5), np.uint8))
    relief = rasterise(a[near], b[near], lo, shape) & inner
    s.relief = float(relief.sum() / max(inner.sum(), 1))
    s.holds = hold_centres(relief) * CELL + lo
    return s


def hold_centres(relief: np.ndarray) -> np.ndarray:
    """Centres (cells) of the relief that is not a solid block: holds, alone or close together. A block at least
    SOLID cells wide all round (a radiator, a shelf, a big volume) is not counted."""
    solid = padded(cv2.MORPH_OPEN, relief, np.ones((SOLID, SOLID), np.uint8))
    lace = relief & (1 - cv2.dilate(solid, np.ones((3, 3), np.uint8)))
    return np.argwhere(lace) + 0.5


def count_views(s: Surface, c2w: np.ndarray) -> int:
    """Keyframes whose optical axis meets the surface from the front within MAX_VIEW."""
    centre, look = c2w[:, :3, 3], -c2w[:, :3, 2]
    facing = look @ s.n
    t = -((centre - s.c) @ s.n) / np.minimum(facing, -1e-6)
    a, b, _ = s.local(centre + t[:, None] * look)
    x = s.box()
    inside = (a > x[0]) & (a < x[1]) & (b > x[2]) & (b < x[3])
    return int(((facing < -0.3) & (t > 0) & (t < MAX_VIEW) & inside).sum())


def outline(solid: np.ndarray) -> np.ndarray:
    """Convex, simplified polygon (k, 2) around the cells, whiskers left out."""
    lo = solid.min(0) - CELL
    ij = np.round((solid - lo) / CELL).astype(int)
    grid = np.zeros(ij.max(0) + 2, np.uint8)
    grid[ij[:, 0], ij[:, 1]] = 1
    trimmed = padded(cv2.MORPH_OPEN, grid, np.ones((TRIM, TRIM), np.uint8))
    cells = np.argwhere(trimmed if trimmed.any() else grid)
    corners = np.concatenate([cells + d for d in ((-.5, -.5), (-.5, .5), (.5, -.5), (.5, .5))])
    hull = cv2.convexHull(corners.astype(np.float32))[:, 0]
    poly = cv2.approxPolyDP(hull, OUTLINE_TOL / CELL, True)[:, 0]
    return (poly if len(poly) >= 3 else hull).astype(float) * CELL + lo
