"""Holds found in the scan by their relief: per facet, the surface's mean height over the facet plane on a 1 cm grid,
the wall behind it (a grey opening wider than a hold), and the peaks that stand out of it, one per hold.

Real walls carry a hold every 10-15 cm (a home wall: 53 per m^2 on the main wall), so neighbouring holds touch: each
peak is a hold, its centre the relief-weighted middle of the cells around it above half its height, and a weaker peak
closer than MIN_APART to a stronger one is the same hold. Positions are in the facet's coordinates of the model frame
the points were brought into (metres).
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from ..facets import Facet

CELL = 0.01
BASE_RADIUS = 0.09  # m: bumps narrower than about twice this stand out of the opening
NEAR = (-0.04, 0.25)  # m over the facet plane that count as this facet's surface
SMOOTH = 1.0  # cells: the relief is smoothed this much before peaks are taken
MIN_PEAK = 0.012  # m: a hold stands out at least this much
MIN_APART = 0.04  # m between two holds' peaks
REACH = 0.07  # m around a peak that can belong to its hold
MIN_AREA, MAX_AREA = 0.0006, 0.09  # m^2 above half the peak (6 cm^2 to 30 x 30 cm): noise, or a volume or a ledge
MIN_SEEN = 0.6  # share of the cells around a peak that must have data (a peak at a hole's rim is not a hold)


@dataclass
class Found:
    ab: np.ndarray  # (k, 2) relief-weighted centre on the facet, metres
    peak: np.ndarray  # (k,) highest relief, metres
    area: np.ndarray  # (k,) m^2 above half the peak
    base: np.ndarray  # (k,) height of the wall behind the hold over the facet plane, metres

    @classmethod
    def none(cls) -> "Found":
        return cls(np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(0))


def grid(points, facet: Facet) -> tuple[np.ndarray, float, float]:
    """(mean surface height per cell over the facet plane, nan where none; a0; b0). Rows along b, columns along a."""
    a, b, h = facet.to_abn(points)
    cols, rows = int(np.ceil((facet.a1 - facet.a0) / CELL)), int(np.ceil((facet.b1 - facet.b0) / CELL))
    ok = (a >= facet.a0) & (a < facet.a1) & (b >= facet.b0) & (b < facet.b1) & (h > NEAR[0]) & (h < NEAR[1])
    col = np.minimum(((a[ok] - facet.a0) / CELL).astype(int), cols - 1)
    row = np.minimum(((b[ok] - facet.b0) / CELL).astype(int), rows - 1)
    total = np.bincount(row * cols + col, h[ok], rows * cols)
    count = np.bincount(row * cols + col, minlength=rows * cols)
    out = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return out.reshape(rows, cols), facet.a0, facet.b0


def relief(height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(height over the wall behind, smoothed, nan where unseen; that wall's height)."""
    seen = np.isfinite(height)
    if not seen.any():
        return np.full_like(height, np.nan), np.full_like(height, np.nan)
    low = float(np.nanpercentile(height, 5))
    h = cv2.GaussianBlur(np.where(seen, height, low).astype(np.float32), (0, 0), SMOOTH)
    k = 2 * int(round(BASE_RADIUS / CELL)) + 1
    base = cv2.morphologyEx(h, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    base = cv2.blur(base, (k // 2, k // 2))
    return np.where(seen, h - base, np.nan), base


def peaks(rel: np.ndarray) -> np.ndarray:
    """(k, 2) row, column of the highest cell within MIN_APART, at least MIN_PEAK high; strongest first."""
    r = np.nan_to_num(rel, nan=-1.0)
    size = 2 * int(round(MIN_APART / CELL)) + 1
    top = (r == ndimage.maximum_filter(r, size=size, mode="nearest")) & (r >= MIN_PEAK)
    rows, cols = np.nonzero(top)
    order = np.argsort(-r[rows, cols])
    return np.c_[rows[order], cols[order]]


def nearest_peak(shape, top: np.ndarray) -> np.ndarray:
    """Per cell, the index of the nearest peak: a hold's cells are never claimed by its touching neighbour."""
    marks = np.ones(shape, bool)
    marks[top[:, 0], top[:, 1]] = False
    _, (rows, cols) = ndimage.distance_transform_edt(marks, return_indices=True)
    index = np.full(shape, -1)
    index[top[:, 0], top[:, 1]] = np.arange(len(top))
    return index[rows, cols]


def around(rel: np.ndarray, seen: np.ndarray, owner: np.ndarray, k: int, row: int, col: int):
    """(centre row, centre column, area in cells, share seen) of hold k at its peak: its own cells near it above half
    its height that join it."""
    n = int(round(REACH / CELL))
    cut = np.s_[max(row - n, 0):row + n + 1, max(col - n, 0):col + n + 1]
    r0, c0 = cut[0].start, cut[1].start
    win = np.nan_to_num(rel[cut])
    labels, _ = ndimage.label((win >= 0.5 * win[row - r0, col - c0]) & (owner[cut] == k))
    mine = labels == labels[row - r0, col - c0]
    w = np.where(mine, win, 0.0)
    rr, cc = np.indices(win.shape)
    return r0 + (w * rr).sum() / w.sum(), c0 + (w * cc).sum() / w.sum(), int(mine.sum()), float(seen[cut].mean())


def holds(rel: np.ndarray, base: np.ndarray, seen: np.ndarray, a0: float, b0: float) -> Found:
    """One entry per hold-sized peak."""
    out, top = [], peaks(rel)
    if len(top) == 0:
        return Found.none()
    owner = nearest_peak(rel.shape, top)
    for k, (row, col) in enumerate(top):
        cy, cx, cells, seen_share = around(rel, seen, owner, k, row, col)
        area = cells * CELL ** 2
        if MIN_AREA <= area <= MAX_AREA and seen_share >= MIN_SEEN:
            out.append((a0 + (cx + 0.5) * CELL, b0 + (cy + 0.5) * CELL, rel[row, col], area, base[row, col]))
    if not out:
        return Found.none()
    x = np.array(out, float)
    return Found(x[:, :2], x[:, 2], x[:, 3], x[:, 4])


def find(points_model, facet: Facet) -> Found:
    """Hold-like peaks on one facet; `points_model` are the scan's surface points in model metres."""
    height, a0, b0 = grid(points_model, facet)
    if height.size == 0:
        return Found.none()
    rel, base = relief(height)
    return holds(rel, base, np.isfinite(height), a0, b0)
