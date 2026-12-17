"""Photos as a texture source: the photo sampled onto any virtual camera's surface points.

PhotoLayer projects surface points into a registered photo, checks visibility against a depth render
from the photo's camera and samples the photo. The keyframe render keeps its detail; the photo
supplies colour and exposure (see photos_colour.py) and fills surface the video never saw.
"""

import cv2
import numpy as np
import open3d as o3d

from .panels import CameraGrid
from .photo_camera import PhotoCamera

DEPTH_REDUCE = 4


class PhotoLayer:
    def __init__(self, cam: PhotoCamera, image: np.ndarray, scene):
        self.cam, self.image = cam, image
        w, h = cam.width // DEPTH_REDUCE, cam.height // DEPTH_REDUCE
        uu, vv = np.meshgrid((np.arange(w) + 0.5) * DEPTH_REDUCE, (np.arange(h) + 0.5) * DEPTH_REDUCE)
        d = cam.rays(uu, vv)
        rays = np.concatenate([np.broadcast_to(cam.centre, d.shape), d], -1).astype(np.float32)
        self.depth = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()

    def sample(self, X: np.ndarray, nrm: np.ndarray):
        """(BGR float32, valid mask) of the photo at surface points X (h, w, 3)."""
        u, v, _, dist = self.cam.project(X)
        inside = (u > 1) & (v > 1) & (u < self.cam.width - 2) & (v < self.cam.height - 2) & np.isfinite(X[..., 0])
        to_cam = self.cam.centre - X
        cos = np.einsum("...i,...i->...", to_cam, nrm) / np.maximum(dist, 1e-6)
        ok = inside & (cos > np.cos(np.radians(80)))
        h, w = self.depth.shape
        iu = np.clip((u / DEPTH_REDUCE).astype(int), 0, w - 1)
        iv = np.clip((v / DEPTH_REDUCE).astype(int), 0, h - 1)
        ok &= dist <= self.depth[iv, iu] + 0.02 + 0.01 * dist
        img = cv2.remap(self.image, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        return img, ok


def sample_layers(layers: list[PhotoLayer], grid, block: int = 512):
    """Average of the photos that see each pixel of a virtual camera; (BGR float32, weight)."""
    acc = np.zeros((grid.h, grid.w, 3), np.float32)
    weight = np.zeros((grid.h, grid.w), np.float32)
    for y0 in range(0, grid.h, block):
        ys, xs = np.mgrid[y0:min(y0 + block, grid.h), 0:grid.w].astype(float)
        X, nrm, _ = grid.surface(xs, ys)
        for layer in layers:
            img, ok = layer.sample(X, nrm)
            acc[y0:y0 + len(ys)] += img * ok[..., None]
            weight[y0:y0 + len(ys)] += ok
    return acc / np.maximum(weight, 1)[..., None], weight


def photo_grid(cam: PhotoCamera, scene, scale: float = 1.0, level: bool = False) -> CameraGrid:
    """A pinhole camera at the photo's pose and focal length (scaled); `level` removes the roll."""
    R = level_rotation(cam.R) if level else cam.R
    w, h = round(cam.width * scale), round(cam.height * scale)
    f = cam.f * scale
    return CameraGrid(cam.centre, R, f, scene, w=w, h=h, g=3.0 / f)


def level_rotation(R: np.ndarray, up: np.ndarray = np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    """Same optical axis, no roll: camera x horizontal, camera y pointing down (world +y is up)."""
    z = R[2]
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        return R
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def undistorted(image: np.ndarray, cam: PhotoCamera, scale: float = 1.0) -> np.ndarray:
    """The photo resampled to the pinhole camera photo_grid() renders (same pose, no lens distortion)."""
    K = np.array([[cam.f, 0, cam.cx], [0, cam.f, cam.cy], [0, 0, 1]])
    Kn = np.array([[cam.f * scale, 0, cam.width * scale / 2], [0, cam.f * scale, cam.height * scale / 2], [0, 0, 1]])
    size = (round(cam.width * scale), round(cam.height * scale))
    mx, my = cv2.initUndistortRectifyMap(K, np.array([cam.k1, cam.k2, 0, 0]), None, Kn, size, cv2.CV_32FC1)
    return cv2.remap(image, mx, my, cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def side_by_side(left: np.ndarray, right: np.ndarray, labels=("photo", "render"), width: int = 2016) -> np.ndarray:
    tiles = []
    for img, text in zip((left, right), labels):
        s = width / img.shape[1]
        t = cv2.resize(img, (width, round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        cv2.putText(t, text, (24, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8, cv2.LINE_AA)
        cv2.putText(t, text, (24, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3, cv2.LINE_AA)
        tiles.append(t)
    gap = np.full((tiles[0].shape[0], 16, 3), 255, np.uint8)
    return np.hstack([tiles[0], gap, tiles[1]])
