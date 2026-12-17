"""`camera.faces` of viewer.json: every wall face a photo shows, with the distance between mesh and photo on it and its
outline in photo pixels. The app turns its magnifier into 3D only on faces with a small known error, and keeps the
photo where a face with a large or unknown one reaches, so outlines err on the large side.
"""

import cv2
import numpy as np
import open3d as o3d

from .photo_lens import DESIGN_PX
from .photo_lens_fit import FACE_MATCHES
from .photo_lens_view import BEHIND, FRONT

STEP = 8.0  # about this many photo px between the rays that find the faces
MIN_RAYS = 4  # a good face needs this many hits; any other is listed from its first, to protect its neighbours
SIMPLIFY = 2.0  # px


def owners(cam, scene, facets):
    """(facet index or -1 per ray, ray x, ray y, cell width, cell height): the photo cut into cells, each given to the
    front-facing facet whose plane is nearest to what the ray through its middle hits."""
    nx, ny = max(round(cam.width / STEP), 1), max(round(cam.height / STEP), 1)
    cw, ch = cam.width / nx, cam.height / ny
    xs, ys = np.meshgrid((np.arange(nx) + 0.5) * cw, (np.arange(ny) + 0.5) * ch)  # (0, 0) = top left corner
    d = cam.rays(xs - 0.5, ys - 0.5)
    rays = np.concatenate([np.broadcast_to(cam.centre, d.shape), d], -1).astype(np.float32)
    t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    hit = np.isfinite(t)
    points = cam.centre + np.where(hit, t, 0)[..., None] * d
    owner, best = np.full(t.shape, -1), np.full(t.shape, np.inf)
    for i, f in enumerate(facets):
        if (cam.centre - f.origin) @ f.n <= 0:
            continue
        a, b, n = f.to_abn(points)
        inside = hit & (a >= f.a0) & (a <= f.a1) & (b >= f.b0) & (b <= f.b1) & (n > BEHIND) & (n < FRONT) \
            & (np.abs(n) < best)
        owner[inside], best[inside] = i, np.abs(n[inside])
    return owner, xs, ys, cw, ch


def outline(x, y, cw: float, ch: float, width: int, height: int) -> list:
    """The convex outline, in whole photo pixels, of the cells with middles (x, y)."""
    corners = np.concatenate([np.stack([x + dx * cw / 2, y + dy * ch / 2], 1) for dx in (-1, 1) for dy in (-1, 1)])
    hull = cv2.convexHull(corners.astype(np.float32))
    simple = cv2.approxPolyDP(hull, SIMPLIFY, True)
    points = (simple if len(simple) >= 3 else hull).reshape(-1, 2)
    return np.clip(points.round(), 0, (width, height)).astype(int).tolist()


def error_of(lens: dict | None, fid: str) -> float | None:
    """The face's median error in photo px with the stored camera; None where the lens stage did not measure it or
    had fewer than FACE_MATCHES patches."""
    row = (lens or {}).get("facet_px_old_new_n", {}).get(fid)
    return None if row is None or row[2] < FACE_MATCHES else row[1 if lens["refined"] else 0]


def faces(cam, scene, facets, lens: dict | None) -> list[dict]:
    """`facets` in the camera's world; `lens` the photo's entry of the photo-lens stage."""
    owner, xs, ys, cw, ch = owners(cam, scene, facets)
    out = []
    for i, f in enumerate(facets):
        on, error = owner == i, error_of(lens, f.fid)
        needed = MIN_RAYS if error is not None and error <= DESIGN_PX else 1
        if on.sum() >= needed:
            out.append({"id": f.fid, "errorPx": error,
                        "outline": outline(xs[on], ys[on], cw, ch, cam.width, cam.height)})
    return out
