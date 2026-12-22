"""photos/<name>.dist: how far the scan's surface is from the photo's camera, one distance per cell of about STEP photo px
along the ray through its middle. The app finds with it the point in space a place in the photo shows, and so the wall
face it is on. "BWD1", columns and rows (uint16), then the cells row by row (uint16, wall-model millimetres, 0 where the
ray meets nothing), little-endian.
"""

import os
import struct
from pathlib import Path

import numpy as np
import open3d as o3d

MAGIC, FARTHEST = b"BWD1", 65535
STEP = 8.0  # about this many photo px between the rays


def cast(cam, scene):
    """(distance per ray, inf without a hit; unit ray; ray x, ray y; cell width, cell height): the photo cut into cells
    with a ray through the middle of each, (0, 0) being the photo's top left corner."""
    nx, ny = max(round(cam.width / STEP), 1), max(round(cam.height / STEP), 1)
    cw, ch = cam.width / nx, cam.height / ny
    xs, ys = np.meshgrid((np.arange(nx) + 0.5) * cw, (np.arange(ny) + 0.5) * ch)
    d = cam.rays(xs - 0.5, ys - 0.5)
    rays = np.concatenate([np.broadcast_to(cam.centre, d.shape), d], -1).astype(np.float32)
    return scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy(), d, xs, ys, cw, ch


def packed(metres: np.ndarray, size: float) -> bytes:
    """The file for distances in scan metres; `size` is the placement's, scan over model."""
    mm = np.where(np.isfinite(metres), metres, 0) * 1000 / size
    cells = np.where(mm <= FARTHEST, mm, 0).round().astype("<u2")
    return MAGIC + struct.pack("<HH", cells.shape[1], cells.shape[0]) + cells.tobytes()


def write(path: Path, cam, scene, M: np.ndarray) -> None:
    """All or nothing. `M` is model to scan world."""
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(packed(cast(cam, scene)[0], float(np.cbrt(np.linalg.det(M[:3, :3])))))
    os.replace(temp, path)
