"""Cloud stage: the scan's cleaned dense point cloud in the wall model's frame, which the server keeps with the scan.

Reads dense/fused.ply (COLMAP's fusion, scan world, metres), cleans it as the surface stage does (2.5 mm grid,
statistical outliers removed, normals facing the cameras), moves it into the wall model's frame (model metres: the
inverse of ortho/facets-world.json's model_to_world) and writes cloud/point-cloud.ply: binary little-endian PLY with
x, y, z, nx, ny, nz and red, green, blue.
"""

import json
from pathlib import Path

import numpy as np
import open3d as o3d

from . import surface

OUT = Path("cloud") / "point-cloud.ply"


def similarity(model_to_world) -> tuple[float, np.ndarray, np.ndarray]:
    """The placement as size s, rotation R and translation t; refused when it mirrors the model, or shears or
    stretches it unevenly (then it is no similarity and the cloud would come out distorted)."""
    M = np.asarray(model_to_world, dtype=float)
    if M.shape != (4, 4) or not np.allclose(M[3], [0, 0, 0, 1]) or not np.isfinite(M).all():
        raise RuntimeError("model_to_world is not a 4x4 placement")
    det = float(np.linalg.det(M[:3, :3]))
    if det <= 0:
        raise RuntimeError("model_to_world mirrors the model")
    s = det ** (1 / 3)
    R = M[:3, :3] / s
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-4):
        raise RuntimeError("model_to_world shears or stretches the model unevenly")
    return s, R, M[:3, 3]


def to_model(pcd: o3d.geometry.PointCloud, model_to_world: np.ndarray) -> o3d.geometry.PointCloud:
    """The cloud in model metres. A placement that changes the size by s is undone for the points; the normals are
    only turned back, so they stay unit length."""
    s, R, t = similarity(model_to_world)
    points = (np.asarray(pcd.points) - t) @ R / s
    moved = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    if pcd.has_normals():
        normals = np.asarray(pcd.normals) @ R
        moved.normals = o3d.utility.Vector3dVector(normals / np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-12))
    if pcd.has_colors():
        moved.colors = pcd.colors
    return moved


def run(out: Path) -> dict:
    fused = out / "dense" / "fused.ply"
    world = json.loads((out / "ortho" / "facets-world.json").read_text(encoding="utf-8"))
    M = np.array(world["model_to_world"])
    similarity(M)  # refused before the dense cloud is read
    pcd = surface.mvs_points(fused)
    if len(pcd.points) == 0:
        raise RuntimeError("the dense cloud has no points left after cleaning")
    surface.orient_to_cameras(pcd, surface.load_poses(out / "poses.json")[::15, :3, 3])
    cloud = to_model(pcd, M)
    target = out / OUT
    target.parent.mkdir(exist_ok=True)
    partial = target.with_name(target.name + ".partial.ply")
    if not o3d.io.write_point_cloud(str(partial), cloud, write_ascii=False, compressed=False):
        raise RuntimeError(f"could not write {partial}")
    partial.replace(target)
    return {"points": len(cloud.points), "bytes": target.stat().st_size, "fused_points": fused_points(fused)}


def fused_points(path: Path) -> int:
    """How many points COLMAP's fusion has, from the PLY header."""
    with open(path, "rb") as handle:
        for line in iter(handle.readline, b""):
            if line.startswith(b"element vertex"):
                return int(line.split()[2])
            if line.strip() == b"end_header":
                break
    return 0
