"""Perspective panel renders of the textured dense surface: the user-facing 2D wall view.

Like a person photographing the wall with a phone (1x camera, 69 degree horizontal field of view,
4032x3024, no distortion, no roll, eye height 1.55 m, axis horizontal or pitched up at most 10 degrees
and perpendicular to the main wall's horizontal direction):
- panel-0-0: the whole wall from far enough back (about 4.5 m),
- panel--1-0 / panel-1-0: the left and right ends from 3 m.
Each pixel's colour comes from the real keyframes (best effective resolution from a similar direction),
blended like the orthophotos. Writes panels/panel-<col>-<row>.jpg, panel-<col>-<row>.facet.png (facet
index in model order, 255 = none) and panels/panels.json in the app's panel-pose format (world->camera
x_cam = R X + t, X in wall-model millimetres, OpenCV axes).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from . import facets as facet_model
from .ortho_labels import fill_empty_cells, gains, label
from .ortho_render import render
from .ortho_views import ImageCache, open_scene
from .surface_layers import cast, cast_past_thin, thin_in_front

W, H, HFOV = 4032, 3024, 69.0
EYE, NEAR, WIDE, MAX_PITCH = 1.55, 3.0, 4.5, 10.0
UP = np.array([0.0, 1.0, 0.0])
THIN_STEP, THIN_M = 16, 0.30  # px per cell of the thin-things map; their largest width on the wall (m)


@dataclass
class CameraGrid:
    """A virtual pinhole camera exposing the FacetGrid interface used by label() and render()."""
    C: np.ndarray
    Rw: np.ndarray  # world -> camera rows (OpenCV: x right, y down, z forward)
    f: float
    scene: object
    w: int = W
    h: int = H
    g: float = 0.001  # ~mm per px on the wall, for hole sizes
    flat: bool = False
    last_hit: object = None
    facet: object = None
    thin: object = None  # (map, distance behind), built on first use

    @property
    def ref_centre(self):
        return self.C

    def rays(self, x, y):
        d = np.stack([(x + 0.5 - self.w / 2) / self.f, (y + 0.5 - self.h / 2) / self.f, np.ones_like(x)], -1)
        return (d / np.linalg.norm(d, axis=-1, keepdims=True)) @ self.Rw

    def thin_map(self):
        """Coarse map of ropes and poles in front of the wall, and the distance behind them."""
        if self.thin is None:
            xs, ys = np.meshgrid(np.arange(THIN_STEP / 2, self.w, THIN_STEP), np.arange(THIN_STEP / 2, self.h, THIN_STEP))
            t, _ = cast(self.scene, self.C, self.rays(xs, ys))
            self.thin = thin_in_front(t, max(int(THIN_M / self.g / THIN_STEP), 3))
        return self.thin

    def surface(self, x, y):
        d = self.rays(x, y)
        thin, behind = self.thin_map()
        r = np.clip((y // THIN_STEP).astype(int), 0, thin.shape[0] - 1)
        c = np.clip((x // THIN_STEP).astype(int), 0, thin.shape[1] - 1)
        t, nrm = cast_past_thin(self.scene, self.C, d, thin[r, c], behind[r, c])
        nrm = np.where((np.einsum("...i,...i->...", nrm, d) > 0)[..., None], -nrm, nrm)
        ok = np.isfinite(t)
        X = np.where(ok[..., None], self.C + np.where(ok, t, 0)[..., None] * d, np.nan)
        return X, nrm, np.zeros(d.shape[:-1], np.float32)


def camera(C, pitch_deg, out_dir):
    p = np.radians(pitch_deg)
    z = -out_dir * np.cos(p) + UP * np.sin(p)
    x = np.cross(z, UP)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def layout(facets, floor_y):
    """Camera centres and pitches of the three standpoints, from the facets in the scan world."""
    f0 = facets[0]
    out = f0.n.copy()
    out[1] = 0
    out /= np.linalg.norm(out)
    right = np.cross(UP, out)
    eye = floor_y + EYE
    c0 = f0.point((f0.a0 + f0.a1) / 2, (f0.b0 + f0.b1) / 2)
    q = c0 + (eye - c0[1]) / f0.v[1] * f0.v  # main wall plane at eye height
    corners = np.array([f.point(a, b) for f in facets for a in (f.a0, f.a1) for b in (f.b0, f.b1)])
    across = (corners - q) @ right
    lo, hi = across.min(), across.max()
    half = np.tan(np.radians(HFOV / 2))
    stands = {(0, 0): ((lo + hi) / 2, WIDE),
              (-1, 0): (lo - 0.2 + NEAR * half, NEAR), (1, 0): (hi + 0.2 - NEAR * half, NEAR)}
    vhalf = np.degrees(np.arctan(half * H / W))
    result = {}
    for key, (off, dist) in stands.items():
        C = q + right * off + out * dist
        rel = corners - C
        top = np.degrees(np.arctan2(rel[:, 1], np.maximum(-(rel @ out), 0.3))).max()
        result[key] = (C, float(np.clip(top + 2 - vhalf, 0, MAX_PITCH)), dist)
    return result, out


def render_camera(grid: CameraGrid, views, depth, cache, small) -> np.ndarray:
    """The keyframe texture seen through a virtual camera (black where no view sees the surface)."""
    topv, _, samples = label(views, depth, grid, candidates=np.arange(len(views.frames)))
    topv = fill_empty_cells(topv, reach=np.inf)
    gain = gains(views, depth, grid, topv, samples, small)
    canvas = np.zeros((grid.h, grid.w, 3), np.uint8)
    render(grid, views, depth, cache, topv, gain, canvas)
    return canvas


def to_model(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Scan world to model metres; a placement may change the size."""
    return (X - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T


def facet_index(grid: CameraGrid, model_facets, M) -> np.ndarray:
    """Per pixel: index of the model facet the surface point lies on (model order), 255 = none."""
    out = np.full((grid.h, grid.w), 255, np.uint8)
    for y0 in range(0, grid.h, 512):
        ys, xs = np.mgrid[y0:min(y0 + 512, grid.h), 0:grid.w].astype(float)
        X, _, _ = grid.surface(xs, ys)
        Xm = to_model(X, M)
        best = np.full(X.shape[:-1], 0.45)
        for i, f in enumerate(model_facets):
            a, b, n = f.to_abn(Xm)
            inside = (a > f.a0 - 0.01) & (a < f.a1 + 0.01) & (b > f.b0 - 0.01) & (b < f.b1 + 0.01) & (np.abs(n) < best)
            best = np.where(inside, np.abs(n), best)
            out[y0:y0 + len(ys)][inside] = i
    return out


def pose_entry(col, row, Rw, C, f, M, w=W, h=H):
    """The app's panel pose: x_cam = R X + t with X in wall-model millimetres. A placement that changes the size by s
    gives the same picture with camera space divided by s, so R stays a rotation."""
    s = float(np.cbrt(np.linalg.det(M[:3, :3])))
    if s <= 0:
        raise RuntimeError("model_to_world mirrors the model")
    R = Rw @ M[:3, :3] / s
    t = 1000.0 * Rw @ (M[:3, 3] - C) / s
    return {"col": col, "row": row, "width": w, "height": h, "params": [round(f, 3), w / 2, h / 2, 0, 0],
            "R": R.ravel().round(9).tolist(), "t": t.round(3).tolist(), "observations": 0, "rmsPx": 0, "medianPx": 0}


@dataclass
class PanelScene:
    """What every panel render shares: views, occlusion, image caches, photos, model placement."""
    views: object
    depth: object
    caches: tuple
    layers: list
    model_facets: list
    M: np.ndarray
    out: Path


def write_panel(ps: PanelScene, name: str, col: int, row: int, grid: CameraGrid, doc: dict) -> dict:
    from .photos import colour_panel
    d = ps.out / "panels"
    render = render_camera(grid, ps.views, ps.depth, *ps.caches)
    canvas, colour = colour_panel(render, grid, ps.layers)
    idx = facet_index(grid, ps.model_facets, ps.M)
    hitless = idx == 255
    for img in (canvas, render):
        img[hitless & (img.sum(-1) == 0)] = 128
    cv2.imwrite(str(d / f"{name}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if colour is not None:  # the keyframe colours before the photo reference, for comparison
        cv2.imwrite(str(d / f"{name}.keyframes.jpg"), render, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(d / f"{name}.facet.png"), idx)
    doc["panels"][name] = pose_entry(col, row, grid.Rw, grid.C, grid.f, ps.M, grid.w, grid.h)
    stats = {"covered": round(float((~hitless).mean()), 3)}
    if colour is not None:
        stats["photo_colour"] = {k: v for k, v in colour.items() if k != "curve_at_64_128_192"}
    return stats


def photo_layers(out: Path, scene, use_photos: bool) -> list:
    """The registered photos as texture layers, only when this run was given photos."""
    from .photos import load_registered
    return load_registered(out, scene) if use_photos else []


def run(package, out: Path, wall_model: Path, size=(W, H), use_photos: bool = False) -> dict:
    """Writes the standpoint panels and, when the photos stage registered photos, one level panel at
    each photo's camera ("photo view", the photo's lens and size) in the next columns to the right of the end
    panel (the app steps between panels at adjacent columns only). Photos are used only when this run was
    given them (`use_photos`), never from an earlier run's photos/photos.json."""
    from .photos_render import photo_grid
    w, h = size
    (out / "panels").mkdir(exist_ok=True)
    M = np.array(json.load(open(out / "ortho" / "facets-world.json", encoding="utf-8"))["model_to_world"])
    model_facets = facet_model.load_facets(wall_model)
    facets = facet_model.transform(model_facets, M)
    mesh = o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply"))
    floor_y = float(np.percentile(np.asarray(mesh.vertices)[:, 1], 1))
    views, depth = open_scene(package, out, mesh)
    ps = PanelScene(views, depth, (ImageCache(views, 24), ImageCache(views, 2000, reduce=8)),
                    photo_layers(out, depth.scene, use_photos), model_facets, M, out)
    f = (w / 2) / np.tan(np.radians(HFOV / 2))
    stands, out_dir = layout(facets, floor_y)
    doc, stats = {"version": 1, "frame": "wall model (model.json Json), millimetres", "panels": {}}, {}
    for (col, row), (C, pitch, dist) in stands.items():
        grid = CameraGrid(C, camera(C, pitch, out_dir), f, depth.scene, w=w, h=h, g=0.001 * W / w)
        stats[f"panel-{col}-{row}"] = {"distance_m": round(dist, 2), "pitch_deg": round(pitch, 1),
                                       "eye_height_m": round(float(C[1] - floor_y), 2),
                                       **write_panel(ps, f"panel-{col}-{row}", col, row, grid, doc)}
    first = max(col for col, _ in stands) + 1
    for i, layer in enumerate(ps.layers):
        grid = photo_grid(layer.cam, depth.scene, scale=w / layer.cam.width, level=True)
        name = f"panel-{first + i}-0"
        stats[name] = {"photo_view": True, "eye_height_m": round(float(grid.C[1] - floor_y), 2),
                       **write_panel(ps, name, first + i, 0, grid, doc)}
        doc["panels"][name]["photoView"] = True
    (out / "panels" / "panels.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return stats
