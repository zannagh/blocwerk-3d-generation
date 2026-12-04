"""Stage 2b: bring the SfM model into the ARKit world at LiDAR scale and give every frame a pose.

- Rotation and position: a robust similarity from the SfM camera centres onto the ARKit centres
  (ARKit's gravity and origin; its drift averages out).
- Scale: LiDAR depth against the SfM depth of triangulated points in keyframes that have a depth
  map (median ratio). LiDAR is metric; ARKit's trajectory scale is reported, not used.
- Frames between keyframes: ARKit's relative motion from the neighbouring keyframes (translation
  rescaled to LiDAR metres), blended by time.
"""

import json
from pathlib import Path

import numpy as np
import pycolmap

from .geometry import FLIP, apply_similarity_to_pose, blend_poses, robust_similarity, rotation_angle_deg
from .package import ScanPackage


def load_model(sparse: Path) -> pycolmap.Reconstruction:
    models = [d for d in sparse.iterdir() if d.is_dir()] or [sparse]
    recs = [pycolmap.Reconstruction(str(d)) for d in models]
    return max(recs, key=lambda r: r.num_reg_images())


def keyframe_poses(rec: pycolmap.Reconstruction) -> tuple[np.ndarray, np.ndarray, dict]:
    """Global frame index and ARKit-convention camera-to-world (SfM units) per registered image."""
    frames, poses, ids = [], [], {}
    for img in rec.images.values():
        if not img.has_pose:
            continue
        cw = img.cam_from_world()
        w2c = np.eye(4)
        w2c[:3, :3] = cw.rotation.matrix()
        w2c[:3, 3] = cw.translation
        frames.append(int(img.name[1:7]))
        poses.append(np.linalg.inv(w2c) @ FLIP)
        ids[frames[-1]] = img.image_id
    order = np.argsort(frames)
    return np.array(frames)[order], np.array(poses)[order], ids


def lidar_scale(package: ScanPackage, rec, frames, ids) -> tuple[float, int]:
    """Median of LiDAR depth / SfM depth over confident, locally flat depth pixels."""
    depth_frames = {int(f): e for f, e in zip(package.depth_frame_indices(), package.depth_entries())}
    ratios = []
    for f in frames:
        if f not in depth_frames:
            continue
        depth, conf = package.load_depth(depth_frames[f])
        img = rec.images[ids[f]]
        cw = img.cam_from_world()
        R, t = cw.rotation.matrix(), cw.translation
        sc = depth.shape[1] / package.size[0]
        band = (depth.shape[0] - package.size[1] * sc) / 2  # depth map: same field of view, centred
        for p in img.points2D:
            if not p.has_point3D():
                continue
            z = (R @ rec.points3D[p.point3D_id].xyz + t)[2]
            u, v = int(p.xy[0] * sc), int(p.xy[1] * sc + band)
            if z <= 0 or not (1 <= u < depth.shape[1] - 1 and 1 <= v < depth.shape[0] - 1) or conf[v, u] < 2:
                continue
            patch = depth[v - 1:v + 2, u - 1:u + 2]
            if patch.max() - patch.min() < 0.02:
                ratios.append(depth[v, u] / z)
    return float(np.median(ratios)), len(ratios)


def drop_outliers(frames, poses, ark, k_scale, max_cm=6.0, max_deg=2.0) -> np.ndarray:
    """Keyframes whose pose disagrees with both neighbours' ARKit-relative predictions."""
    keep = np.ones(len(frames), bool)
    for i in range(1, len(frames) - 1):
        bad = 0
        for j in (i - 1, i + 1):
            pred = _predict(poses[j], ark[frames[j]], ark[frames[i]], k_scale)
            dc = np.linalg.norm(pred[:3, 3] - poses[i][:3, 3]) * 100
            da = rotation_angle_deg(pred[:3, :3], poses[i][:3, :3])
            bad += (dc > max_cm) or (da > max_deg)
        keep[i] = bad < 2
    return keep


def _predict(new_a, ark_a, ark_i, k_scale):
    rel = np.linalg.inv(ark_a) @ ark_i
    rel[:3, 3] *= k_scale
    return new_a @ rel


def interpolate(frames, poses, ark, k_scale, t) -> np.ndarray:
    """Pose of every frame from the two neighbouring keyframes, blended by time."""
    if len(frames) < 2:
        raise ValueError(f"only {len(frames)} usable keyframes: SfM failed")
    n = len(ark)
    idx = np.arange(n)
    b = np.clip(np.searchsorted(frames, idx), 1, len(frames) - 1)
    a = b - 1
    rel_a = np.einsum("nij,njk->nik", np.linalg.inv(ark[frames[a]]), ark)
    rel_b = np.einsum("nij,njk->nik", np.linalg.inv(ark[frames[b]]), ark)
    rel_a[:, :3, 3] *= k_scale
    rel_b[:, :3, 3] *= k_scale
    pa = np.einsum("nij,njk->nik", poses[a], rel_a)
    pb = np.einsum("nij,njk->nik", poses[b], rel_b)
    w = np.clip((t - t[frames[a]]) / np.maximum(t[frames[b]] - t[frames[a]], 1e-6), 0, 1)
    return blend_poses(pa, pb, w)


def run(package: ScanPackage, sparse: Path, out: Path) -> dict:
    rec = load_model(sparse)
    frames, poses, ids = keyframe_poses(rec)
    ark = package.c2w
    s_ark, R, t, res = robust_similarity(poses[:, :3, 3], ark[frames, :3, 3])
    s_lidar, n_ratio = lidar_scale(package, rec, frames, ids)
    # LiDAR fixes the scale; rotation (gravity) and centroid come from ARKit.
    centroid_sfm, centroid_ark = poses[:, :3, 3].mean(0), ark[frames, :3, 3].mean(0)
    M = np.eye(4)
    M[:3, :3] = s_lidar * R
    M[:3, 3] = centroid_ark - s_lidar * R @ centroid_sfm
    world = apply_similarity_to_pose(M, poses)
    k_scale = s_lidar / s_ark
    keep = drop_outliers(frames, world, ark, k_scale)
    all_poses = interpolate(frames[keep], world[keep], ark, k_scale, package.t)
    cams = camera_table(rec, package, ids)
    main = max(cams, key=lambda c: c["images"])
    focal, radial, f_ark = main["f"], main["k1_k2"], main["arkit_fx"]
    stats = {
        "registered_keyframes": int(len(frames)), "keyframes_used": int(keep.sum()),
        "points3D": int(rec.num_points3D()), "mean_reprojection_px": round(float(rec.compute_mean_reprojection_error()), 3),
        "lidar_scale_samples": n_ratio,
        "arkit_trajectory_scale_vs_lidar": round(k_scale, 4),
        "arkit_fit_residual_cm_p50_p90": (np.percentile(res, [50, 90]) * 100).round(1).tolist(),
        "focal_sfm_px": round(focal, 1), "focal_arkit_px": round(f_ark, 1),
        "focal_ratio_sfm_over_arkit": round(focal / f_ark, 4),
        "radial_k1_k2": [round(k, 5) for k in radial],
        "cameras": cams,
    }
    write_poses(package, all_poses, frame_focal_ratio(package, cams), set(frames[keep].tolist()), out / "poses.json", stats)
    np.savez(out / "keyframe-poses.npz", frames=frames[keep], c2w=world[keep], M=M)
    return stats


def camera_table(rec, package: ScanPackage, ids: dict) -> list[dict]:
    """Per COLMAP camera (one per focal-length bin): refined focal, k1/k2, and ARKit's median focal
    over its registered images."""
    frame_of = {img_id: f for f, img_id in ids.items()}
    rows = []
    for cid, cam in rec.cameras.items():
        frames = [frame_of[i.image_id] for i in rec.images.values() if i.camera_id == cid and i.image_id in frame_of]
        if not frames:
            continue
        radial = [float(x) for x in cam.params[3:5]] if cam.model.name == "RADIAL" else [0.0, 0.0]
        rows.append({"camera": int(cid), "images": len(frames), "f": round(float(cam.params[0]), 2),
                     "k1_k2": [round(k, 5) for k in radial],
                     "arkit_fx": round(float(np.median(package.K[frames, 0, 0])), 2)})
    return rows


def frame_focal_ratio(package: ScanPackage, cams: list[dict]) -> np.ndarray:
    """Per frame: SfM / ARKit focal of the camera whose ARKit focal is nearest to the frame's."""
    centres = np.array([c["arkit_fx"] for c in cams])
    ratios = np.array([c["f"] / c["arkit_fx"] for c in cams])
    nearest = np.argmin(np.abs(package.K[:, 0, 0][:, None] - centres[None]), axis=1)
    return ratios[nearest]


def write_poses(package, poses, focal_ratio, key_set, path: Path, stats: dict):
    """`focal_ratio`: scalar or per frame, applied to ARKit's per-frame focal length."""
    rows = []
    ratio = np.broadcast_to(np.asarray(focal_ratio, float), (len(poses),))
    for i, p in enumerate(poses):
        K = package.K[i]
        rows.append({"frame": i, "t": float(package.t[i]), "pose": p.T.ravel().round(7).tolist(),
                     "intrinsics": {"fx": round(K[0, 0] * ratio[i], 3), "fy": round(K[1, 1] * ratio[i], 3),
                                    "cx": round(K[0, 2], 3), "cy": round(K[1, 2], 3)},
                     "source": "sfm" if i in key_set else "interpolated"})
    doc = {"schema": "blocwerk-poses/1", "scanId": package.scan_id,
           "distortion": {"model": "radial", "k1": stats["radial_k1_k2"][0], "k2": stats["radial_k1_k2"][1],
                          "note": "x_d = x (1 + k1 r^2 + k2 r^4) on normalised coordinates (COLMAP RADIAL)"},
           "convention": "camera-to-world 4x4, column-major; ARKit camera axes (x right, y up, looks along -z); "
                         "ARKit world (gravity +y), metres at LiDAR scale; intrinsics in video pixels",
           "stats": stats, "frames": rows}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle)
