"""Holds found in the scan by their relief: per facet, the surface's height over the facet plane on a 1 cm grid, the
wall behind it (a grey opening wider than a hold), and what stands out of it as blobs with a relief-weighted centre.

Positions are in the facet's coordinates of the model frame the points were brought into (metres).
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from ..facets import Facet

CELL = 0.01
BASE_RADIUS = 0.09  # m: bumps narrower than about twice this stand out of the opening
NEAR = (-0.04, 0.25)  # m over the facet plane that count as this facet's surface
MIN_RELIEF = 0.008  # m: a cell belongs to a blob from here
MIN_PEAK = 0.012  # m: a blob needs this much at its highest
MIN_AREA, MAX_AREA = 0.0006, 0.09  # m^2 (6 cm^2 to 30 x 30 cm): smaller is noise, larger a volume or a ledge
MIN_SEEN = 0.5  # share of a blob's surrounding cells that must have data (a blob at a hole's rim is not a hold)


@dataclass
class Found:
    ab: np.ndarray  # (k, 2) relief-weighted centre on the facet, metres
    peak: np.ndarray  # (k,) highest relief, metres
    area: np.ndarray  # (k,) m^2
    base: np.ndarray  # (k,) height of the wall behind the blob over the facet plane, metres

    @classmethod
    def none(cls) -> "Found":
        return cls(np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(0))


def grid(points, facet: Facet) -> tuple[np.ndarray, float, float]:
    """(highest surface per cell over the facet plane, nan where none; a0; b0). Rows along b, columns along a."""
    a, b, h = facet.to_abn(points)
    cols, rows = int(np.ceil((facet.a1 - facet.a0) / CELL)), int(np.ceil((facet.b1 - facet.b0) / CELL))
    ok = (a >= facet.a0) & (a < facet.a1) & (b >= facet.b0) & (b < facet.b1) & (h > NEAR[0]) & (h < NEAR[1])
    out = np.full(rows * cols, -np.inf)
    col = np.minimum(((a[ok] - facet.a0) / CELL).astype(int), cols - 1)
    row = np.minimum(((b[ok] - facet.b0) / CELL).astype(int), rows - 1)
    np.maximum.at(out, row * cols + col, h[ok])
    out[~np.isfinite(out)] = np.nan
    return out.reshape(rows, cols), facet.a0, facet.b0


def relief(height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(height over the wall behind, nan where unseen; that wall's height)."""
    seen = np.isfinite(height)
    if not seen.any():
        return np.full_like(height, np.nan), np.full_like(height, np.nan)
    low = float(np.nanpercentile(height, 5))
    h = np.where(seen, height, low).astype(np.float32)
    h = cv2.GaussianBlur(h, (0, 0), 0.8)
    k = 2 * int(round(BASE_RADIUS / CELL)) + 1
    base = cv2.morphologyEx(h, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    base = cv2.blur(base, (k // 2, k // 2))
    return np.where(seen, h - base, np.nan), base


def blobs(rel: np.ndarray, base: np.ndarray, seen: np.ndarray, a0: float, b0: float) -> Found:
    """The parts standing out of the wall that are hold sized."""
    labels, count = ndimage.label(np.nan_to_num(rel) > MIN_RELIEF)
    if count == 0:
        return Found.none()
    index = np.arange(1, count + 1)
    w = np.clip(np.nan_to_num(rel), 0, None)
    area = ndimage.sum(np.ones_like(w), labels, index) * CELL ** 2
    peak = ndimage.maximum(w, labels, index)
    mass = np.maximum(ndimage.sum(w, labels, index), 1e-12)
    rows, cols = np.indices(rel.shape)
    cy = ndimage.sum(w * rows, labels, index) / mass
    cx = ndimage.sum(w * cols, labels, index) / mass
    ring = ndimage.grey_dilation(labels, size=(5, 5))
    seen_share = ndimage.mean(seen.astype(float), ring, index)
    keep = (area >= MIN_AREA) & (area <= MAX_AREA) & (peak >= MIN_PEAK) & (seen_share >= MIN_SEEN)
    ab = np.c_[a0 + (cx + 0.5) * CELL, b0 + (cy + 0.5) * CELL]
    bases = base[np.clip(np.round(cy).astype(int), 0, rel.shape[0] - 1), np.clip(np.round(cx).astype(int), 0, rel.shape[1] - 1)]
    return Found(ab[keep], peak[keep], area[keep], bases[keep].astype(float))


def find(points_model, facet: Facet) -> Found:
    """Hold-like blobs on one facet; `points_model` are the scan's surface points in model metres."""
    height, a0, b0 = grid(points_model, facet)
    if height.size == 0:
        return Found.none()
    rel, base = relief(height)
    return blobs(rel, base, np.isfinite(height), a0, b0)
