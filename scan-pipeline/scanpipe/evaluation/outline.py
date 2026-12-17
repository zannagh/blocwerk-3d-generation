"""Where a closing panel really is, for scoring.

The home wall model stores each side facet as a rectangle, but the panel only fills part of it, and for the
right-hand panels most of that part lies behind the overhang plane (in the corner alcove), not in front
of it. The outline is taken from the home wall splat: the facet cells with splat surface in a thin slab
around the facet plane, closed over small gaps.
"""

import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes

from ..facets import Facet

CELL = 0.03
SLAB = 0.03
MIN_POINTS = 2
CLOSING_CELLS = 2
PANEL_FACETS = ("1", "5a", "6", "7a")


def in_front_of_overhang(points: np.ndarray, overhang: Facet) -> np.ndarray:
    return (points - overhang.origin) @ overhang.n > 0.03


def close_outline(mask: np.ndarray) -> np.ndarray:
    """Closes small gaps without eating the rectangle's edges (padded first: the closing's erosion treats
    the border as empty) and fills holes, e.g. under wide holds that hide the plane from the splat."""
    pad = CLOSING_CELLS + 1
    closed = binary_closing(np.pad(mask, pad), iterations=CLOSING_CELLS)
    return binary_fill_holes(closed)[pad:-pad, pad:-pad]


def panel_mask(f: Facet, splat: np.ndarray) -> np.ndarray:
    """Boolean (rows, cols) grid over the facet rectangle: cells with splat surface near the plane."""
    cols = int(np.ceil((f.a1 - f.a0) / CELL))
    rows = int(np.ceil((f.b1 - f.b0) / CELL))
    a, b, n = f.to_abn(splat)
    keep = (np.abs(n) < SLAB) & (a >= f.a0) & (a < f.a1) & (b >= f.b0) & (b < f.b1)
    ia = ((a[keep] - f.a0) // CELL).astype(int)
    ib = ((b[keep] - f.b0) // CELL).astype(int)
    count = np.bincount(ib * cols + ia, minlength=rows * cols).reshape(rows, cols)
    return close_outline(count >= MIN_POINTS)


def region_of(f: Facet, splat: np.ndarray, overhang: Facet, cache: dict | None = None):
    """Returns a function giving, for model-space points, whether they count for facet `f`'s score.

    Side panels use the splat outline. The other facets keep the old rule: the main planes count whole,
    the rest only in front of the overhang. A panel without splat surface falls back to that rule too.
    `cache` (fid -> mask) saves recomputing a panel's mask when the same splat scores several meshes."""
    if f.fid in ("0", "2", "4"):
        return lambda p: np.ones(len(p), bool)
    mask = None
    if f.fid in PANEL_FACETS:
        cache = {} if cache is None else cache
        if f.fid not in cache:
            cache[f.fid] = panel_mask(f, splat)
        mask = cache[f.fid]
    if mask is None or not mask.any():
        return lambda p: in_front_of_overhang(p, overhang)

    def inside(points: np.ndarray) -> np.ndarray:
        a, b, _ = f.to_abn(points)
        ia = np.floor((a - f.a0) / CELL).astype(int)
        ib = np.floor((b - f.b0) / CELL).astype(int)
        ok = (ia >= 0) & (ia < mask.shape[1]) & (ib >= 0) & (ib < mask.shape[0])
        out = np.zeros(len(points), bool)
        out[ok] = mask[ib[ok], ia[ok]]
        return out

    return inside
