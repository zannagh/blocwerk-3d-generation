"""Views for the orthophoto: keyframe poses, projection, occlusion depth and effective resolution.

Effective resolution (px per mm on the surface) = nominal (f / distance * sqrt(cos incidence))
* 1.5 px / max(1.5 px, total blur), total blur = hypot(motion blur, defocus). Defocus follows a
thin-lens model fitted on scan 1's marker edges: 6.6 px * |1/d - 1/d_focus| (d in m). With
autofocus (lens position changes) the focus distance is the frame's centre LiDAR depth; with a
locked lens, or without LiDAR, it is `locked_focus_m`.
"""

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from .lidar_check import LidarDepths, carve, overrule
from .package import ScanPackage

DEFOCUS_PX_DIOPTRE = 6.6
DEPTH_SCALE = 8  # occlusion depth renders at 1/8 of the video resolution


@dataclass
class Views:
    frames: np.ndarray
    c2w: np.ndarray
    w2c: np.ndarray
    K: np.ndarray
    blur: np.ndarray
    focus: np.ndarray
    images: list
    size: tuple
    k1: float = 0.0
    k2: float = 0.0

    def project(self, j: int, X: np.ndarray):
        """Image (u, v), depth along the axis and distance to the camera, for points X (..., 3)."""
        Xc = X @ self.w2c[j, :3, :3].T + self.w2c[j, :3, 3]
        z = -Xc[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = Xc[..., 0] / z, -Xc[..., 1] / z
            r2 = x * x + y * y
            d = 1 + self.k1 * r2 + self.k2 * r2 * r2
            # the radial polynomial folds back beyond the image corners: those points are not seen
            inside = (z > 0) & (r2 < self.r2_max(j))
            u = np.where(inside, self.K[j, 0, 0] * x * d + self.K[j, 0, 2], -1e4)
            v = np.where(inside, self.K[j, 1, 1] * y * d + self.K[j, 1, 2], -1e4)
        return u, v, z, np.linalg.norm(Xc, axis=-1)

    def r2_max(self, j: int) -> float:
        """Squared normalised radius of the image corners (plus 10%), before distortion."""
        W, H = self.size
        cx, cy, f = self.K[j, 0, 2], self.K[j, 1, 2], self.K[j, 0, 0]
        return 1.1 * max((W - cx) ** 2, cx ** 2) / f ** 2 + 1.1 * max((H - cy) ** 2, cy ** 2) / f ** 2

    def effective(self, j: int, dist: np.ndarray, cos_inc: np.ndarray) -> np.ndarray:
        nominal = self.K[j, 0, 0] / (dist * 1000.0) * np.sqrt(np.clip(cos_inc, 0, 1))
        defocus = DEFOCUS_PX_DIOPTRE * np.abs(1.0 / np.maximum(dist, 0.1) - 1.0 / self.focus[j])
        total = np.hypot(self.blur[j], defocus)
        return nominal * 1.5 / np.maximum(1.5, total)


def load_views(package: ScanPackage, out: Path, locked_focus_m: float = 1.95) -> Views:
    with open(out / "keyframes" / "keyframes.json", encoding="utf-8") as handle:
        rows = {r["frame"]: r for r in json.load(handle)["keyframes"]}
    with open(out / "poses.json", encoding="utf-8") as handle:
        doc = json.load(handle)
    poses, dist = doc["frames"], doc.get("distortion", {})
    key = np.load(out / "keyframe-poses.npz")
    frames = np.array([int(f) for f in key["frames"] if int(f) in rows])
    c2w = np.array([np.array(poses[f]["pose"]).reshape(4, 4).T for f in frames])
    K = np.array([[[poses[f]["intrinsics"]["fx"], 0, poses[f]["intrinsics"]["cx"]],
                   [0, poses[f]["intrinsics"]["fy"], poses[f]["intrinsics"]["cy"]], [0, 0, 1]] for f in frames])
    lens = package.lens_position()
    autofocus = np.nanstd(lens) > 0.01
    focus = centre_depths(package, frames) if autofocus and package.depth_entries() else np.full(len(frames), locked_focus_m)
    return Views(frames, c2w, np.linalg.inv(c2w), K, np.array([rows[f]["blur_px"] for f in frames]), focus,
                 [out / "keyframes" / "images" / rows[f]["image"] for f in frames], package.size,
                 dist.get("k1", 0.0), dist.get("k2", 0.0))


def centre_depths(package: ScanPackage, frames: np.ndarray) -> np.ndarray:
    depth_frames = package.depth_frame_indices()
    entries = package.depth_entries()
    out = np.zeros(len(frames))
    for k, f in enumerate(frames):
        depth, conf = package.load_depth(entries[int(np.argmin(np.abs(depth_frames - f)))])
        h, w = depth.shape
        c = depth[h // 3: 2 * h // 3, w // 3: 2 * w // 3]
        ok = c > 0.1
        out[k] = float(np.median(c[ok])) if ok.any() else 1.5
    return out


def frame_projector(out: Path, size: tuple):
    """project(frame, X) -> (u, v, z) for any video frame, with the refined poses in poses.json."""
    with open(out / "poses.json", encoding="utf-8") as handle:
        doc = json.load(handle)
    poses, dist = doc["frames"], doc.get("distortion", {})

    def project(frame, X):
        p = poses[frame]
        c2w, k = np.array(p["pose"]).reshape(4, 4).T[None], p["intrinsics"]
        K = np.array([[[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]]])
        one = Views(np.array([frame]), c2w, np.linalg.inv(c2w), K, np.zeros(1), np.ones(1), [None], size,
                    dist.get("k1", 0.0), dist.get("k2", 0.0))
        return one.project(0, X)[:3]
    return project


def open_scene(package: ScanPackage, out: Path, mesh: o3d.geometry.TriangleMesh, step: int = 3):
    """(views, occlusion) for texturing; the mesh loses the parts the LiDAR looks straight through
    (every `step`-th depth map is asked). Without depth maps the mesh alone decides what is visible."""
    if not package.depth_entries():
        views = load_views(package, out)
        return views, DepthRenders(views, mesh)
    lidar = LidarDepths(package)
    carving = LidarDepths(package, capacity=1)
    share = carve(mesh, [int(f) for f in lidar.frames[::step]], carving, frame_projector(out, package.size))
    print(f"carved {share:.4f} of the mesh vertices", flush=True)
    views = load_views(package, out)
    return views, DepthRenders(views, mesh, lidar=lidar)


class DepthRenders:
    """Distance from each view's camera to the first surface hit, at 1/DEPTH_SCALE resolution."""

    def __init__(self, views: Views, mesh: o3d.geometry.TriangleMesh, capacity: int = 400,
                 lidar: LidarDepths | None = None):
        self.views, self.lidar = views, lidar
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        self.cache = OrderedDict()
        self.capacity = capacity
        self.extra = 0.0  # extra depth tolerance (m); the flat-plane mode ignores relief
        w, h = views.size[0] // DEPTH_SCALE, views.size[1] // DEPTH_SCALE
        uu, vv = np.meshgrid((np.arange(w) + 0.5) * DEPTH_SCALE, (np.arange(h) + 0.5) * DEPTH_SCALE)
        self.pix = (uu, vv)

    def get(self, j: int) -> np.ndarray:
        if j in self.cache:
            self.cache.move_to_end(j)
            return self.cache[j]
        K, c2w = self.views.K[j], self.views.c2w[j]
        uu, vv = self.pix
        # the render's pixels are distorted image positions (like project()): undistort their rays
        xd, yd = (uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1]
        x, y = xd.copy(), yd.copy()
        for _ in range(8):
            r2 = x * x + y * y
            f = 1 + self.views.k1 * r2 + self.views.k2 * r2 * r2
            x, y = xd / f, yd / f
        d = np.stack([x, -y, -np.ones_like(uu)], -1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        dw = d @ c2w[:3, :3].T
        rays = np.concatenate([np.broadcast_to(c2w[:3, 3], dw.shape), dw], -1).astype(np.float32)
        t = self.scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        self.cache[j] = t
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return t

    def visible(self, j: int, u: np.ndarray, v: np.ndarray, dist: np.ndarray, z: np.ndarray | None = None) -> np.ndarray:
        t = self.get(j)
        h, w = t.shape
        iu = np.clip((u / DEPTH_SCALE).astype(int), 0, w - 1)
        iv = np.clip((v / DEPTH_SCALE).astype(int), 0, h - 1)
        hit = t[iv, iu]
        ok = dist <= hit + 0.015 + 0.01 * dist + self.extra
        if self.lidar is None or z is None or self.extra:
            return ok
        return overrule(ok, dist - hit, z, *self.lidar.sample(int(self.views.frames[j]), u, v))


class ImageCache:
    def __init__(self, views: Views, capacity: int = 24, reduce: int = 1):
        self.views, self.capacity, self.reduce = views, capacity, reduce
        self.cache = OrderedDict()

    def get(self, j: int) -> np.ndarray:
        if j in self.cache:
            self.cache.move_to_end(j)
            return self.cache[j]
        flag = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4,
                8: cv2.IMREAD_REDUCED_COLOR_8}[self.reduce]
        img = cv2.imread(str(self.views.images[j]), flag)
        self.cache[j] = img
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return img
