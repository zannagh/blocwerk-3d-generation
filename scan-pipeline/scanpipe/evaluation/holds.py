"""Hold relief per facet: the home wall's Gaussian splat as ground truth for where holds are.

A 3 cm cell is a hold cell when the splat stands more than 2 cm proud of a local baseline (20th
percentile over ~33 cm). Against a reconstructed surface: a hole when no surface point lies in the
cell, holdless when there is surface but it stands less than 1 cm proud (flattened), found
otherwise. Ported from the scan-1 analysis (scan-analysis/scan1, holds.py).
"""

import gzip
import json
import struct
from pathlib import Path

import numpy as np
from scipy.ndimage import generic_filter

CELL = 0.03
HOLD_M = 0.02
FLAT_M = 0.010


def read_spz_positions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = gzip.open(path).read()
    _, _, count, _, fraction, _, _ = struct.unpack("<IIIBBBB", data[:16])
    raw = np.frombuffer(data, np.uint8, count * 9, 16).reshape(-1, 3, 3).astype(np.int32)
    value = raw[:, :, 0] | (raw[:, :, 1] << 8) | (raw[:, :, 2] << 16)
    value = np.where(value & 0x800000, value - (1 << 24), value)
    alpha = np.frombuffer(data, np.uint8, count, 16 + count * 9) / 255.0
    return value / float(1 << fraction), alpha


def splat_points(root: Path) -> np.ndarray:
    """Opaque splat centres in model metres (x along, y into the wall, z up)."""
    entry = json.load(open(root / "splat.json", encoding="utf-8"))[0]
    frame = json.loads(entry["FrameJson"])
    positions, alpha = read_spz_positions(root / "files" / entry["StoredPath"])
    matrix = np.array(frame["toWorldMm"])
    keep = alpha > 0.5
    return (positions[keep] @ matrix[:3, :3].T + matrix[:3, 3]) / 1000


def cell_heights(local: np.ndarray, f, percentile: float = 75):
    a, b, n = f.to_abn(local)
    keep = (a > f.a0) & (a < f.a1) & (b > f.b0) & (b < f.b1) & (n > -0.05) & (n < 0.35)
    cols = int(np.ceil((f.a1 - f.a0) / CELL))
    rows = int(np.ceil((f.b1 - f.b0) / CELL))
    index = ((b[keep] - f.b0) // CELL).astype(int) * cols + ((a[keep] - f.a0) // CELL).astype(int)
    count = np.bincount(index, minlength=rows * cols)
    height = np.full(rows * cols, np.nan)
    order = np.argsort(index)
    for i, values in enumerate(np.split(n[keep][order], np.cumsum(count)[:-1])):
        if len(values):
            height[i] = np.percentile(values, percentile)
    return count.reshape(rows, cols), height.reshape(rows, cols)


def relief(height: np.ndarray, window: int = 11) -> np.ndarray:
    base = generic_filter(height, lambda v: np.nanpercentile(v, 20) if np.isfinite(v).any() else np.nan,
                          size=window, mode="constant", cval=np.nan)
    return height - base


def cell_centres(f) -> np.ndarray:
    a = f.a0 + CELL * (np.arange(int(np.ceil((f.a1 - f.a0) / CELL))) + 0.5)
    b = f.b0 + CELL * (np.arange(int(np.ceil((f.b1 - f.b0) / CELL))) + 0.5)
    aa, bb = np.meshgrid(a, b)
    return f.point(aa, bb)


def hold_metrics(f, surface_local: np.ndarray, splat_local: np.ndarray, visible) -> dict:
    f_count, f_height = cell_heights(surface_local, f)
    s_count, s_height = cell_heights(splat_local, f)
    region = visible(cell_centres(f).reshape(-1, 3)).reshape(f_count.shape)
    s_known = (s_count >= 3) & region
    s_relief = relief(np.where(s_known, s_height, np.nan))
    f_relief = relief(np.where(f_count > 0, f_height, np.nan))
    hold = s_known & (s_relief > HOLD_M)
    hole = (f_count == 0) & region
    flat = ~hole & (f_relief < FLAT_M)
    err = (f_relief - s_relief)[hold & ~hole]
    cells = max(int(region.sum()), 1)
    return {
        "hole_share": round(float(hole.sum() / cells), 3),
        "hold_cells_share": round(float(hold.sum() / cells), 3),
        "holds_found_share": round(float((hold & ~hole & ~flat).sum() / max(hold.sum(), 1)), 3),
        "holdless_share_of_holds": round(float((hold & flat).sum() / max(hold.sum(), 1)), 3),
        "holds_in_holes_share": round(float((hold & hole).sum() / max(hold.sum(), 1)), 3),
        "hold_height_error_cm_median": round(float(np.nanmedian(err) * 100), 2) if len(err) else None,
    }
