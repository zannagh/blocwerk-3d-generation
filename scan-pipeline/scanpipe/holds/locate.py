"""The true facet position of a detection in a perspective panel.

Projecting the box centre onto the flat facet shifts a hold sideways by its own height, differently in every panel.
Here its viewing ray is followed down to the height map instead.
"""

from dataclasses import replace

import numpy as np

TOP_MM, BOTTOM_MM = 250.0, -40.0


MIN_CAMERA_MM = 100.0  # a camera closer to the facet origin than this has its t in metres, not mm


def check_camera(cam: dict, facet: dict) -> None:
    """Raises ValueError, naming the problem, unless `cam` is a panels.json entry (x_cam = R X + t, X and t in
    wall-model mm) and `facet` a model.json facet (origin in mm) that can be combined."""
    try:
        R, t = np.array(cam["R"], float), np.array(cam["t"], float)
        params, size = np.array(cam["params"], float), (cam["width"], cam["height"])
        origin = np.array(facet["origin"], float)
    except KeyError as missing:
        raise ValueError(f"camera or facet lacks {missing}") from None
    if R.shape != (9,) and R.shape != (3, 3) or t.shape != (3,) or params.size < 3 or origin.shape != (3,):
        raise ValueError(f"camera needs R (9 numbers), t (3) and params (>= 3); facet origin (3): got R {R.shape}, "
                         f"t {t.shape}, params {params.size}, origin {origin.shape}")
    if not all(size) or params[0] <= 0:
        raise ValueError("camera has no image size or focal length")
    distance = np.linalg.norm(-R.reshape(3, 3).T @ t - origin)
    if distance < MIN_CAMERA_MM:
        raise ValueError(f"camera is {distance:.3g} from the facet origin: camera t looks like metres, "
                         "but panels.json and the facet origin are in mm")


def ray(cam: dict, x: float, y: float, facet: dict):
    """Camera centre and viewing direction in the facet's (a, b, normal) axes; all lengths in mm."""
    check_camera(cam, facet)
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
