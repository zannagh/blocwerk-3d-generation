"""Evaluation: reconstructed surfaces against the Attic facet model and its splat (ground truth only).

The model is placed with the marker evaluation's similarity model-to-world (from eval-poses; the
LiDAR scale and the model's scale differ by ~1%, which is not surface error), refined by ICP. Per facet: completeness (model grid points with surface within 3 cm, visible
part only), signed distance of surface points over the facet (median |d|, p90 |d|), and the hold
metrics against the splat. Run for the LiDAR-only TSDF and for the combined MVS+LiDAR mesh.
"""

import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from .. import facets as facet_model
from .holds import hold_metrics, splat_points


def visible_region(f, points: np.ndarray, overhang) -> np.ndarray:
    """Side walls close the overhang profile: only their part in front of the overhang is surface."""
    if f.fid in ("0", "2", "4"):
        return np.ones(len(points), bool)
    return (points - overhang.origin) @ overhang.n > 0.03


def geometry_metrics(f, local: np.ndarray, tree: cKDTree, M: np.ndarray, overhang) -> dict:
    A, B = np.meshgrid(np.arange(f.a0, f.a1, 0.03), np.arange(f.b0, f.b1, 0.03))
    grid = f.point(A.ravel(), B.ravel())
    vis = visible_region(f, grid, overhang)
    near = tree.query(grid[vis] @ M[:3, :3].T + M[:3, 3], distance_upper_bound=0.03)[0] < 0.03
    a, b, n = f.to_abn(local)
    over = (a > f.a0) & (a < f.a1) & (b > f.b0) & (b < f.b1) & (np.abs(n) < 0.10) & visible_region(f, local, overhang)
    d = np.abs(n[over])
    return {"complete_share": round(float(near.mean()), 3) if len(near) else None,
            "median_abs_cm": round(float(np.median(d) * 100), 2) if len(d) else None,
            "p90_abs_cm": round(float(np.percentile(d, 90) * 100), 2) if len(d) else None}


def splat_distance(f, local: np.ndarray, splat_tree: cKDTree, overhang) -> dict:
    """Distance from surface points over the facet to the nearest splat centre (model metres): the
    surface error including holds (the splat is noisy, ~0.5 cm)."""
    a, b, n = f.to_abn(local)
    over = (a > f.a0) & (a < f.a1) & (b > f.b0) & (b < f.b1) & (n > -0.10) & (n < 0.40) & visible_region(f, local, overhang)
    if not over.any():
        return {"to_splat_median_cm": None, "to_splat_p90_cm": None}
    d = splat_tree.query(local[over][::4], distance_upper_bound=0.2)[0]
    d = np.minimum(d, 0.2)
    return {"to_splat_median_cm": round(float(np.median(d) * 100), 2), "to_splat_p90_cm": round(float(np.percentile(d, 90) * 100), 2)}


def evaluate_mesh(path: Path, facets, M: np.ndarray, splat) -> dict:
    mesh = o3d.io.read_triangle_mesh(str(path))
    pts = np.asarray(mesh.sample_points_uniformly(int(mesh.get_surface_area() / 0.004 ** 2)).points)
    scale = np.cbrt(np.linalg.det(M[:3, :3]))
    local = (pts - M[:3, 3]) @ M[:3, :3] / scale ** 2
    tree = cKDTree(pts)
    overhang = facets[0]
    splat_tree = cKDTree(splat)
    rows = {}
    for f in facets:
        vis = lambda p, f=f: visible_region(f, p, overhang)  # noqa: E731
        rows[f.fid] = {"name": f.name, **geometry_metrics(f, local, tree, M, overhang),
                       **splat_distance(f, local, splat_tree, overhang), **hold_metrics(f, local, splat, vis)}
    return rows


def refine(M: np.ndarray, facets, mesh_path: Path) -> np.ndarray:
    from ..facet_fit import model_cloud
    target = o3d.io.read_triangle_mesh(str(mesh_path)).sample_points_uniformly(400000)
    target.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    pts, nrm = model_cloud(facets, 0.02)
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    src.normals = o3d.utility.Vector3dVector(nrm)
    for thr in (0.06, 0.03):
        M = np.asarray(o3d.pipelines.registration.registration_icp(
            src, target, thr, M, o3d.pipelines.registration.TransformationEstimationPointToPlane()).transformation)
    return M


def run(ctx) -> dict:
    with open(ctx.out / "eval" / "eval-markers.json") as handle:
        M = np.array(json.load(handle)["pipeline_similarity"]["model_to_world"])
    facets = facet_model.load_facets(ctx.gt_model())
    lidar, combined = ctx.out / "surface" / "lidar.ply", ctx.out / "surface" / "mesh.ply"
    M = refine(M, facets, lidar)
    splat = splat_points(ctx.ground_truth)
    result = {"lidar_only": evaluate_mesh(lidar, facets, M, splat),
              "mvs_plus_lidar": evaluate_mesh(combined, facets, M, splat)}
    with open(ctx.out / "eval" / "eval-surface.json", "w") as handle:
        json.dump(result, handle, indent=1)
    return result
