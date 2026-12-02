"""What the surface says about one detection."""

from dataclasses import dataclass

import numpy as np

from .heightmap import FOREIGN_MM


@dataclass
class Evidence:
    """Shares of the detection's circle on foreign or unseen surface; rise over the base; step over the rim.

    rise and step are mm, None when too little surface was seen."""

    foreign: float
    missing: float
    rise: float | None
    step: float | None


def window(shape, x, y, r):
    y0, y1 = max(0, int(y) - r), min(shape[0], int(y) + r + 1)
    x0, x1 = max(0, int(x) - r), min(shape[1], int(x) + r + 1)
    return None if y0 >= y1 or x0 >= x1 else (slice(y0, y1), slice(x0, x1))


def distance(win, x, y):
    yy, xx = np.mgrid[win[0], win[1]]
    return np.hypot(yy - y, xx - x)


def measure(hm, det) -> Evidence:
    x, y = hm.xy(det.a, det.b)
    r = max(det.half / hm.cell, 2.0)
    win = window(hm.height.shape, x, y, int(r * 2 + 12))
    if win is None:
        return Evidence(0.0, 1.0, None, None)
    d = distance(win, x, y)
    height, relief = hm.height[win], hm.relief[win]
    inside, seen = d <= r, np.isfinite(height)
    count = max(int(inside.sum()), 1)
    foreign = float((inside & (height >= FOREIGN_MM)).sum() / count)
    missing = float(1 - (inside & seen).sum() / max(np.pi * r * r * 0.95, count))
    on = relief[inside & np.isfinite(relief)]
    rise = float(np.percentile(on, 80)) if on.size > 5 else None
    rim = height[(d > r * 1.1 + 2) & (d < r * 1.1 + 10) & seen]
    core = height[(d < r * 0.8) & seen]
    step = float(np.percentile(core, 70) - np.percentile(rim, 25)) if core.size > 2 and rim.size > 8 else None
    return Evidence(foreign, missing, rise, step)
