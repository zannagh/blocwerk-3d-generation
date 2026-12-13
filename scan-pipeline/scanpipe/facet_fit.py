"""Places the wall model's facets in the scan world without markers: a coarse search plus ICP of
the facet rectangles against the reconstructed surface.

Initial rotation: model x (along the wall) -> `right`, model y (into the wall) -> -`level`, model
z -> +y (gravity). `level` is the horizontal part of the capture's reference-plane normal
(pointing out of the wall), or of the dominant camera viewing direction when the manifest has
none. Both wall directions are tried (proper rotations only), the shift search is centred on the
scan's centroid, and the model's lowest point sits on the floor. Low ICP fitness fails the stage.
"""

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from .facets import Facet

UP = np.array([0.0, 1.0, 0.0])


def model_cloud(facets: list[Facet], step: float) -> tuple[np.ndarray, np.ndarray]:
    pts, nrm = [], []
    for f in facets:
        A, B = np.meshgrid(np.arange(f.a0, f.a1, step), np.arange(f.b0, f.b1, step))
        p = f.point(A.ravel(), B.ravel())
        pts.append(p)
        nrm.append(np.repeat(f.n[None], len(p), 0))
    return np.concatenate(pts), np.concatenate(nrm)


def level_direction(manifest: dict, c2w: np.ndarray) -> np.ndarray:
    ref = manifest.get("referencePlane")
    if ref:
        n = np.array(ref["normal"], float)
    else:
        n = np.median(c2w[:, :3, 2], axis=0)  # cameras look along -z, so +z points out of the wall
    n[1] = 0
    return n / np.linalg.norm(n)


def coarse(points: np.ndarray, target: np.ndarray, level: np.ndarray, floor_y: float):
    """Best (R, t) over both wall directions (proper rotations only) and a 2D shift search around
    the offset between the scan's and the model's centroids."""
    tree = cKDTree(target)
    best = (-1, None)
    for lv in (level, -level):
        right = np.cross(UP, lv)
        R = np.stack([right, -lv, UP], axis=1)
        assert np.linalg.det(R) > 0
        world = points @ R.T
        probe = world[::7]
        centre = np.median(target, axis=0) - np.median(world, axis=0)
        lift = floor_y - world[:, 1].min()
        for dx in np.arange(-2.5, 2.5, 0.08):
            for dz in np.arange(-2.5, 2.5, 0.08):
                t = centre + right * dx - lv * dz
                t[1] = lift
                score = int((tree.query(probe + t, distance_upper_bound=0.06)[0] < 0.06).sum())
                if score > best[0]:
                    best = (score, (R, t))
    return best[1]


def fit(facets: list[Facet], mesh: o3d.geometry.TriangleMesh, manifest: dict, c2w: np.ndarray):
    """4x4 rigid model-to-world and stats. The mesh is sampled the same way on every call."""
    o3d.utility.random.seed(0)
    return fit_cloud(facets, mesh.sample_points_uniformly(400000), manifest, c2w)


def fit_cloud(facets: list[Facet], target: o3d.geometry.PointCloud, manifest: dict, c2w: np.ndarray):
    """As `fit`, on points of the surface (about 400k) instead of its mesh."""
    tpts = np.asarray(target.points)
    floor_y = float(np.percentile(tpts[:, 1], 1))
    pts, nrm = model_cloud(facets, 0.05)
    R, t = coarse(pts, tpts, level_direction(manifest, c2w), floor_y)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    fine, fine_n = model_cloud(facets, 0.02)
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(fine))
    src.normals = o3d.utility.Vector3dVector(fine_n)
    target.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    result = None
    for thr in (0.15, 0.06, 0.03):
        result = o3d.pipelines.registration.registration_icp(
            src, target, thr, M, o3d.pipelines.registration.TransformationEstimationPointToPlane())
        M = np.asarray(result.transformation)
    if np.linalg.det(M[:3, :3]) <= 0 or result.fitness < 0.3:
        raise RuntimeError(f"wall model placement failed (ICP fitness {result.fitness:.2f}); check the wall model")
    return M, {"icp_rmse_cm": round(result.inlier_rmse * 100, 2), "icp_fitness": round(result.fitness, 3)}
