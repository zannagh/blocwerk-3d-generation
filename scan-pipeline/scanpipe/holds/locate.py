"""The true facet position of a detection in a perspective panel.

Projecting the box centre onto the flat facet shifts a hold sideways by its own height, differently in every panel.
Here its viewing ray is followed down to the height map instead.
"""

from dataclasses import replace

import numpy as np

TOP_MM, BOTTOM_MM = 250.0, -40.0


def ray(cam: dict, x: float, y: float, facet: dict):
    """Camera centre and viewing direction in the facet's (a, b, normal) axes; all lengths in mm."""
    R, t = np.array(cam["R"], float).reshape(3, 3), np.array(cam["t"], float)
    f, cx, cy = cam["params"][:3]
    look = R.T @ np.array([(x * cam["width"] - cx) / f, (y * cam["height"] - cy) / f, 1.0])
    axes = np.array([facet["u"], facet["v"], np.cross(facet["u"], facet["v"])], float)
    return axes @ (-R.T @ t - np.array(facet["origin"], float)), axes @ look


def hit(hm, centre, look):
    """First point where the ray meets the surface, as (a, b, height), or None."""
    if abs(look[2]) < 1e-9:
        return None
    levels = np.arange(TOP_MM, BOTTOM_MM, -1.0)
    s = (levels - centre[2]) / look[2]
    a, b = centre[0] + s * look[0], centre[1] + s * look[1]
    x, y = (np.floor(v).astype(int) for v in hm.xy(a, b))
    ok = (s > 0) & (x >= 0) & (x < hm.height.shape[1]) & (y >= 0) & (y < hm.height.shape[0])
    surface = np.full(len(levels), np.nan)
    surface[ok] = hm.height[y[ok], x[ok]]
    surface[surface >= TOP_MM] = np.nan
    below = np.nonzero(surface >= levels)[0]
    return None if not len(below) else np.array([a[below[0]], b[below[0]], levels[below[0]]])


def lift(hm, det, cam: dict, facet: dict):
    """The detection moved to where its ray meets the surface and resized for that distance."""
    centre, look = ray(cam, det.x, det.y, facet)
    point = hit(hm, centre, look)
    if point is None:
        return det
    flat = np.linalg.norm(centre - [det.a, det.b, 0.0])
    scale = np.linalg.norm(centre - point) / flat if flat > 0 else 1.0
    return replace(det, a=float(point[0]), b=float(point[1]), half=det.half * float(scale))
