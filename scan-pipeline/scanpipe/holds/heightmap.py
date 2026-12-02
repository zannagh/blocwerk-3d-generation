"""Surface height over a facet and the relief (how far it stands out from the wall or volume around it).

Works on a 2 mm grid made from ortho/height-<id>.png (see the README for its encoding).
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

STEP = 4  # height-map pixels per grid cell
FOREIGN_MM = 250.0  # higher than this is not the wall: the floor, another wall, something in front
BASE_CELL = 5  # grid cells per cell of the base surface
BASE_RADIUS = 9  # base opening radius in base cells (90 mm): bumps narrower than this stand out


@dataclass
class HeightMap:
    """Row 0 is b1 (top). `height` keeps NaN where nothing was seen; `relief` is NaN there and on foreign surface."""

    height: np.ndarray
    relief: np.ndarray
    a0: float
    b1: float
    cell: float

    def xy(self, a, b):
        """Grid coordinates (column, row) of a facet position in mm."""
        return (a - self.a0) / self.cell, (self.b1 - b) / self.cell

    def ab(self, x, y):
        return self.a0 + x * self.cell, self.b1 - y * self.cell


def decode(raw: np.ndarray) -> np.ndarray:
    return np.where(raw == 0, np.nan, raw.astype(np.float32) / 10 - 50).astype(np.float32)


def block(grid: np.ndarray, k: int) -> np.ndarray:
    h, w = (s // k for s in grid.shape)
    return grid[:h * k, :w * k].reshape(h, k, w, k).swapaxes(1, 2).reshape(h, w, k * k)


def block_median(grid: np.ndarray, k: int) -> np.ndarray:
    """Median of k x k blocks, NaN only where a whole block is NaN."""
    cells = block(grid, k)
    out = np.full(cells.shape[:2], np.nan, np.float32)
    some = np.isfinite(cells).any(2)
    out[some] = np.nanmedian(cells[some], axis=1)
    return out


def disc(r: int) -> np.ndarray:
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def base_surface(filled: np.ndarray) -> np.ndarray:
    """The wall or volume under the holds: a wide grey opening, smoothed, at the input's size."""
    coarse = ndimage.median_filter(np.median(block(filled, BASE_CELL), axis=2), 3)
    base = ndimage.gaussian_filter(ndimage.grey_opening(coarse, footprint=disc(BASE_RADIUS)), 3)
    return cv2.resize(base.astype(np.float32), filled.shape[::-1], interpolation=cv2.INTER_LINEAR)


def from_heights(height: np.ndarray, a0: float, b1: float, cell: float) -> HeightMap:
    wall = np.isfinite(height) & (height < FOREIGN_MM)
    if not wall.any() or min(height.shape) < BASE_CELL:  # nothing seen, or too small to tell a base from a hold
        return HeightMap(height, np.full(height.shape, np.nan, np.float32), a0, b1, cell)
    nearest = ndimage.distance_transform_edt(~wall, return_distances=False, return_indices=True)
    filled = height[tuple(nearest)]
    relief = np.where(wall, filled - base_surface(filled), np.nan).astype(np.float32)
    return HeightMap(height, relief, a0, b1, cell)


def smooth_relief(hm: HeightMap) -> np.ndarray:
    """The relief with single-cell noise removed; NaN (no wall surface) counts as flat wall (0), so it neither
    leaks into the median nor spreads."""
    return ndimage.median_filter(np.nan_to_num(hm.relief, nan=0.0), 3).astype(np.float32)


def load(path: Path, a0: float, b1: float, mm_per_px: float = 0.5) -> HeightMap:
    """a0 and b1: facet position (mm) of the image's top left corner."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"no readable height map at {path}")
    if min(raw.shape[:2]) < STEP:
        raise ValueError(f"height map {path} is {raw.shape[1]} x {raw.shape[0]} px: too small for {STEP} px cells")
    return from_heights(block_median(decode(raw), STEP), a0, b1, STEP * mm_per_px)
