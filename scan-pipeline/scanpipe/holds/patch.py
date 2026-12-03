"""A compact 3D patch per hold: the surface height over its facet, inside its outline plus a margin, and a summary.

The height map is seen from the front, one height per cell: undercut or hidden surface is not in it.
"""

import base64
import zlib

import cv2
import numpy as np

SCHEMA = "blocwerk-hold-patch/1"
MARGIN_MM = 20.0
STEP_MM, HEIGHT_MM = 2.5, 0.5  # grid spacing and height resolution
NO_DATA = -32768
SMOOTH_MM = 3.0  # heights are smoothed this much before their slope is taken
SECTORS, STEEP_DEG = 8, (15.0, 35.0, 55.0)  # slope histogram: directions, and limits between its steepness classes


def sample(grid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear samples of `grid`; a cell without data takes no part, NaN where most of the weight has none."""
    ok = np.isfinite(grid)
    remap = lambda g: cv2.remap(g.astype(np.float32), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    weight = remap(ok)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(weight > 0.5, remap(np.where(ok, grid, 0)) / weight, np.nan)


def grid_of(ring: np.ndarray):
    """Facet positions of the patch's cells: row 0 at the top (largest b), column 0 at the smallest a."""
    lo, hi = ring.min(0) - MARGIN_MM, ring.max(0) + MARGIN_MM
    cols, rows = (int(n) for n in np.ceil((hi - lo) / STEP_MM) + 1)
    return lo[0], hi[1], *np.meshgrid(lo[0] + np.arange(cols) * STEP_MM, hi[1] - np.arange(rows) * STEP_MM)


def inside_of(ring: np.ndarray, a0: float, b1: float, shape) -> np.ndarray:
    px = np.stack([ring[:, 0] - a0, b1 - ring[:, 1]], 1) / STEP_MM
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(px * 16).astype(np.int32)], 1, shift=4)
    return mask > 0


def pack(height: np.ndarray) -> str:
    """Row by row, int16 little endian in HEIGHT_MM units, each value minus the one before it, deflated, base64."""
    units = np.where(np.isfinite(height), np.clip(np.round(np.nan_to_num(height) / HEIGHT_MM), -32767, 32767), NO_DATA)
    flat = units.astype("<i2").ravel()
    delta = np.diff(flat, prepend=np.int16(0)).astype("<i2")
    return base64.b64encode(zlib.compress(delta.tobytes(), 9)).decode()


def unpack(text: str, rows: int, cols: int) -> np.ndarray:
    delta = np.frombuffer(zlib.decompress(base64.b64decode(text)), "<i2")
    units = np.cumsum(delta, dtype=np.int16).reshape(rows, cols)
    return np.where(units == NO_DATA, np.nan, units * HEIGHT_MM)


def normals_of(height: np.ndarray) -> np.ndarray:
    """Unit surface normals (a, b, out) per cell; NaN where the surface next to it was not seen."""
    ok = np.isfinite(height)
    blur = lambda g: cv2.GaussianBlur(g.astype(np.float32), (0, 0), SMOOTH_MM / STEP_MM)
    with np.errstate(divide="ignore", invalid="ignore"):
        smooth = np.where(ok, blur(np.where(ok, height, 0)) / blur(ok), np.nan)
    if min(height.shape) < 2:
        return np.full((*height.shape, 3), np.nan)
    down, right = np.gradient(smooth, STEP_MM)
    n = np.stack([-right, down, np.ones_like(right)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def slopes(normals: np.ndarray) -> dict:
    """Share of the seen surface by steepness against the facet and by the direction (in the facet) it faces."""
    tilt = np.degrees(np.arccos(np.clip(normals[:, 2], -1, 1)))
    sector = np.round(np.degrees(np.arctan2(normals[:, 1], normals[:, 0])) / (360 / SECTORS)).astype(int) % SECTORS
    steep = np.digitize(tilt, STEEP_DEG)
    share = np.array([[((steep == s + 1) & (sector == d)).mean() for d in range(SECTORS)] for s in range(len(STEEP_DEG))])
    return {"steepDeg": list(STEEP_DEG), "sectors": SECTORS, "flat": round(float((steep == 0).mean()), 3),
            "share": share.round(3).tolist()}


def direction(v: np.ndarray):
    length = np.linalg.norm(v)
    return (v / length).round(3).tolist() if length > 1e-9 else None


def summary(ring, inside, height, relief) -> dict:
    """Sizes in mm, volume in cm3; the mean normal weighs every bit of seen surface by its true area."""
    seen = inside & np.isfinite(relief)
    centre = ring.mean(0)
    _, axes = np.linalg.eigh(np.cov((ring - centre).T))
    along = (ring - centre) @ axes[:, ::-1]
    axis = axes[:, 1] if axes[0, 1] >= 0 else -axes[:, 1]
    out = {"coverage": round(float(seen.sum() / max(inside.sum(), 1)), 3),
           "sizeMm": np.ptp(along, axis=0).round(1).tolist(), "axisDeg": round(float(np.degrees(np.arctan2(axis[1], axis[0]))), 1),
           "areaCm2": round(float(cv2.contourArea(ring.astype(np.float32))) / 100, 2),
           "protrusionMm": None, "volumeCm3": None, "meanNormal": None, "slopes": None}
    if seen.any():
        rise = np.maximum(relief[seen], 0)
        out["protrusionMm"] = round(float(np.percentile(rise, 98)), 1)
        out["volumeCm3"] = round(float(rise.sum()) * STEP_MM ** 2 / 1000, 2)
    n = normals_of(height)[seen]
    n = n[np.isfinite(n).all(1)]
    if len(n):
        out["meanNormal"], out["slopes"] = direction((n / n[:, 2:]).sum(0)), slopes(n)
    return out


def hold_patch(hm, ring) -> dict:
    """The patch of one hold; ring: its outline in facet mm."""
    ring = np.asarray(ring, float)
    a0, b1, a, b = grid_of(ring)
    x, y = hm.xy(a, b)
    x, y = x - 0.5, y - 0.5  # cell centres
    wall = np.where(np.isfinite(hm.relief), hm.height, np.nan)  # foreign surface is no part of the hold
    height, relief = sample(wall, x, y), sample(hm.relief, x, y)
    inside = inside_of(ring, a0, b1, height.shape)
    base = (height - relief)[inside & np.isfinite(relief)]
    grid = {"a0": round(float(a0), 1), "b1": round(float(b1), 1), "stepMm": STEP_MM, "cols": height.shape[1],
            "rows": height.shape[0], "unitMm": HEIGHT_MM, "noData": NO_DATA, "encoding": "i2le-delta-zlib-base64",
            "heights": pack(height)}
    return {**summary(ring, inside, height, relief), "baseMm": round(float(np.median(base)), 1) if base.size else None,
            "grid": grid}


def document(hm, dets, facet: dict, scan_id: str, up=None) -> dict:
    """Every hold's patch, and once the frame they share. up: the direction against gravity in wall-model axes."""
    axes = np.array([facet["u"], facet["v"], np.cross(facet["u"], facet["v"])], float)
    frame = {"facet": str(facet["id"]), "originMm": facet["origin"], "u": facet["u"], "v": facet["v"],
             "out": axes[2].round(6).tolist(), "up": None if up is None else direction(axes @ np.array(up, float))}
    return {"schema": SCHEMA, "scanId": scan_id, "frame": frame, "marginMm": MARGIN_MM,
            "holds": [{"id": d.id, "outlineMm": d.outline, **hold_patch(hm, d.outline)} for d in dets if d.outline]}
