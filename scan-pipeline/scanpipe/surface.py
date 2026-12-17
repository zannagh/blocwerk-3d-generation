"""Stage 3b: the dense wall surface.

- LiDAR TSDF (1 cm voxels) with the refined poses: complete and reliable on the large planes, but
  256x192 depth flattens ordinary holds.
- MVS points from the 4K keyframes: hold relief, but gaps on plain plywood and in the dark.
- Combined: MVS points (2.5 mm grid, outliers removed) plus LiDAR surface samples only where MVS
  has nothing within `fill_gap`, screened Poisson, trimmed where it strays from the data.
Writes surface/lidar.ply, surface/mesh.ply and surface/mesh.glb.
"""

import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

from .geometry import FLIP
from .package import ScanPackage
from .runner import LocalRunner

END_WALL_REACH = 0.45  # m further along the wall's long axis: end walls have few MVS points


def lidar_tsdf(package: ScanPackage, c2w: np.ndarray, voxel=0.01, max_depth=3.5, step=1) -> o3d.geometry.TriangleMesh:
    grid = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight"), (o3d.core.float32, o3d.core.float32), ((1), (1)),
                                         voxel, 16, 60000, o3d.core.Device("CPU:0"))
    frames = package.depth_frame_indices()
    for entry, f in list(zip(package.depth_entries(), frames))[::step]:
        depth, conf = package.load_depth(entry)
        mm = np.where(conf >= 1, depth * 1000, 0).astype(np.float32)
        image = o3d.t.geometry.Image(o3d.core.Tensor(mm))
        K = o3d.core.Tensor(package.depth_K(f, depth.shape), o3d.core.float64)
        ext = o3d.core.Tensor(np.linalg.inv(c2w[f] @ FLIP), o3d.core.float64)
        blocks = grid.compute_unique_block_coordinates(image, K, ext, 1000.0, max_depth, 4.0)
        grid.integrate(blocks, image, K, ext, 1000.0, max_depth, 4.0)
    mesh = grid.extract_triangle_mesh(weight_threshold=3.0).to_legacy()
    mesh.compute_vertex_normals()
    return mesh


def load_poses(path: Path) -> np.ndarray:
    with open(path, encoding="utf-8") as handle:
        frames = json.load(handle)["frames"]
    return np.array([f["pose"] for f in frames]).reshape(-1, 4, 4).transpose(0, 2, 1)


def mvs_points(path: Path, voxel=0.0025) -> o3d.geometry.PointCloud:
    pcd = o3d.io.read_point_cloud(str(path))
    pcd = pcd.voxel_down_sample(voxel)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=16, std_ratio=2.5)
    if not pcd.has_normals():
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))
    return pcd


def lidar_fill(lidar: o3d.geometry.TriangleMesh, mvs: o3d.geometry.PointCloud, fill_gap=0.02) -> o3d.geometry.PointCloud:
    area = lidar.get_surface_area()
    samples = lidar.sample_points_uniformly(int(area / 0.005 ** 2))
    if len(mvs.points) == 0:
        return samples
    dist = np.asarray(samples.compute_point_cloud_distance(mvs))
    keep = np.nonzero(dist > fill_gap)[0]
    fill = samples.select_by_index(keep)
    fill.paint_uniform_color([0.6, 0.6, 0.6])
    return fill


def wall_frame(points: np.ndarray) -> np.ndarray:
    """Rows: long in-plane axis, short in-plane axis, wall normal (plane fit: smallest-variance direction)."""
    centred = points - points.mean(0)
    _, vecs = np.linalg.eigh(np.cov(centred.T))
    return vecs[:, ::-1].T


def crop_box(mvs_points: np.ndarray, margin=0.3, reach=0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The MVS 1-99 % box in the wall's own frame (see `wall_frame`) plus `margin` on every side, and
    `reach` more along the wall's long in-plane axis only. Plain end walls give few MVS points, so they
    can lie beyond the MVS box edge; the depth and the short in-plane axis (floor, ceiling) never grow.
    Returns (lo, hi, frame) with lo/hi in frame coordinates."""
    frame = wall_frame(mvs_points)
    local = (mvs_points - mvs_points.mean(0)) @ frame.T
    lo, hi = np.percentile(local, 1, axis=0), np.percentile(local, 99, axis=0)
    pad = np.array([margin + reach, margin, margin])
    return lo - pad, hi + pad, frame


def crop_to_mvs(mvs: o3d.geometry.PointCloud, fill: o3d.geometry.PointCloud, margin=0.3, reach=0.0):
    """LiDAR fill only inside the MVS region (the wall), so Poisson's box and cell size stay small."""
    mp = np.asarray(mvs.points)
    lo, hi, frame = crop_box(mp, margin, reach)
    local = (np.asarray(fill.points) - mp.mean(0)) @ frame.T
    keep = np.nonzero(((local >= lo) & (local <= hi)).all(1))[0]
    return fill.select_by_index(keep)


def face_cameras(mesh: o3d.geometry.TriangleMesh, centres: np.ndarray) -> float:
    """Makes triangle winding face the cameras (Poisson follows the input normals); returns the share
    of sampled triangles facing their nearest camera after the check."""
    from scipy.spatial import cKDTree
    mesh.compute_triangle_normals()
    tri = np.asarray(mesh.triangles)
    pick = np.random.default_rng(0).choice(len(tri), min(len(tri), 50000), replace=False)
    c = np.asarray(mesh.vertices)[tri[pick]].mean(1)
    _, j = cKDTree(centres).query(c)
    share = float((np.einsum("ij,ij->i", centres[j] - c, np.asarray(mesh.triangle_normals)[pick]) > 0).mean())
    if share < 0.5:
        mesh.triangles = o3d.utility.Vector3iVector(tri[:, ::-1].copy())
        share = 1 - share
    mesh.compute_vertex_normals()
    return round(share, 3)


def combine(mvs: o3d.geometry.PointCloud, fill: o3d.geometry.PointCloud, mesher, depth=11, trim=0.03):
    """Screened Poisson (COLMAP's poisson_mesher, a separate process) over MVS + LiDAR fill points,
    then trimmed to within `trim` of the input points (3 cm: Poisson closes small gaps on plain volume
    faces; a hole there lets the orthophoto ray fall through to the wall behind)."""
    pcd = (mvs + fill).voxel_down_sample(0.002)
    nrm = np.asarray(pcd.normals)
    good = np.isfinite(nrm).all(1) & (np.linalg.norm(nrm, axis=1) > 0.5)
    pcd = pcd.select_by_index(np.nonzero(good)[0])
    pcd.normalize_normals()
    if not pcd.has_colors():
        pcd.paint_uniform_color([0.6, 0.6, 0.6])
    src, dst = mesher.workdir / "poisson-input.ply", mesher.workdir / "poisson-raw.ply"
    o3d.io.write_point_cloud(str(src), pcd)
    mesher.reset()
    mesher.push(src.name)
    mesher.colmap("poisson_mesher", "--input_path", src.name, "--output_path", dst.name,
                  "--PoissonMeshing.depth", str(depth), "--PoissonMeshing.trim", "7", log="poisson.log")
    mesher.pull(dst.name)
    mesh = o3d.io.read_triangle_mesh(str(dst))
    verts = o3d.geometry.PointCloud(mesh.vertices)
    far = np.asarray(verts.compute_point_cloud_distance(pcd)) > trim
    mesh.remove_vertices_by_mask(far)
    mesh.remove_unreferenced_vertices()
    mesh = drop_islands(mesh)
    mesh.compute_vertex_normals()
    src.unlink()
    return mesh


def drop_islands(mesh: o3d.geometry.TriangleMesh, min_area_m2: float = 0.01) -> o3d.geometry.TriangleMesh:
    """Removes small disconnected pieces (floating MVS blobs that would give wrong heights)."""
    clusters, counts, areas = mesh.cluster_connected_triangles()
    clusters, areas = np.asarray(clusters), np.asarray(areas)
    mesh.remove_triangles_by_mask(areas[clusters] < min_area_m2)
    mesh.remove_unreferenced_vertices()
    return mesh


def orient_to_cameras(pcd: o3d.geometry.PointCloud, centres: np.ndarray):
    """Flip normals to face the nearest camera centre (MVS normals can point either way)."""
    from scipy.spatial import cKDTree
    pts, nrm = np.asarray(pcd.points), np.asarray(pcd.normals)
    _, j = cKDTree(centres).query(pts)
    flip = np.einsum("ij,ij->i", centres[j] - pts, nrm) < 0
    nrm[flip] *= -1
    pcd.normals = o3d.utility.Vector3dVector(nrm)


def write_glb(mesh: o3d.geometry.TriangleMesh, path: Path):
    colours = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None
    tm = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles),
                         vertex_colors=(colours * 255).astype(np.uint8) if colours is not None else None,
                         process=False)
    tm.export(path)


def run(package: ScanPackage, out: Path, depth_step: int = 1, mesher=None) -> dict:
    """`mesher` runs COLMAP's poisson_mesher in <out>/surface (a runner; None: the local COLMAP)."""
    d = out / "surface"
    d.mkdir(exist_ok=True)
    c2w = load_poses(out / "poses.json")
    lidar_path = d / "lidar.ply"
    if not lidar_path.exists() or lidar_path.stat().st_mtime < (out / "poses.json").stat().st_mtime:
        o3d.io.write_triangle_mesh(str(lidar_path), lidar_tsdf(package, c2w, step=depth_step))
    lidar = o3d.io.read_triangle_mesh(str(lidar_path))
    lidar.compute_vertex_normals()
    fused = out / "dense" / "fused.ply"
    mvs = mvs_points(fused) if fused.exists() else o3d.geometry.PointCloud()
    centres = c2w[::15, :3, 3]
    fill = lidar_fill(lidar, mvs)
    orient_to_cameras(fill, centres)
    cell_mm = None
    if len(mvs.points):
        orient_to_cameras(mvs, centres)
        fill = crop_to_mvs(mvs, fill, reach=END_WALL_REACH)
        extent = float(np.ptp(np.asarray((mvs + fill).points), axis=0).max())
        cell_mm = round(extent / 2 ** 11 * 1000, 2)
        mesh = combine(mvs, fill, mesher or LocalRunner(d))
    else:
        mesh = lidar
    facing = face_cameras(mesh, centres)
    o3d.io.write_triangle_mesh(str(d / "mesh.ply"), mesh)
    write_glb(mesh, d / "mesh.glb")
    return {"mvs_points": len(mvs.points), "lidar_fill_points": len(fill.points),
            "mesh_vertices": len(mesh.vertices), "mesh_triangles": len(mesh.triangles),
            "lidar_area_m2": round(lidar.get_surface_area(), 1), "poisson_cell_mm": cell_mm,
            "triangles_facing_cameras": facing}
