"""Stage 3a: multi-view stereo on a keyframe subset (COLMAP patch match, CUDA: GPU host only).

The SfM model is moved into the metric ARKit-aligned world of poses.json, reduced to the MVS
views (sharp, spread out: a new view every `min_move` m or `min_turn` degrees), undistorted at
`max_image_size` (1600 px: ~1 mm per depth pixel at 1 m, 3 iterations; 2400 px took 12 s per view),
then patch match with geometric consistency and fusion into a point cloud.
"""

import json
from pathlib import Path

import numpy as np
import pycolmap

from . import dense_maps
from .align import load_model
from .geometry import rotation_angle_deg


def choose_views(frames, c2w, blur, min_move=0.10, min_turn=8.0, max_views=700) -> np.ndarray:
    order = np.argsort(blur)  # sharpest first, greedy spacing against everything taken
    taken = []
    for i in order:
        ok = True
        for j in taken:
            if np.linalg.norm(c2w[i, :3, 3] - c2w[j, :3, 3]) < min_move and \
                    rotation_angle_deg(c2w[i, :3, :3], c2w[j, :3, :3]) < min_turn:
                ok = False
                break
        if ok:
            taken.append(i)
        if len(taken) >= max_views:
            break
    return np.sort(frames[np.array(taken)])


def export_model(sparse: Path, M: np.ndarray, keep_frames: set[int], dst: Path) -> int:
    rec = load_model(sparse)
    s = float(np.cbrt(np.linalg.det(M[:3, :3])))
    rec.transform(pycolmap.Sim3d(s, pycolmap.Rotation3d(M[:3, :3] / s), M[:3, 3]))
    for img in list(rec.images.values()):
        if img.has_pose and int(img.name[1:7]) not in keep_frames:
            rec.deregister_frame(img.frame_id)
    dst.mkdir(parents=True, exist_ok=True)
    rec.write(str(dst))
    return rec.num_reg_images()


def run(out: Path, runner, max_image_size: int = 1600, max_views: int = 400, iterations: int = 3,
        resume: bool = False) -> dict:
    """`resume` keeps the job's earlier depth maps (after a cut-off run) and redoes only the empty or truncated ones;
    otherwise the job starts empty, so nothing of an earlier run is read."""
    if not resume:
        runner.reset()
    dense = runner.workdir
    key = np.load(out / "keyframe-poses.npz")
    with open(out / "keyframes" / "keyframes.json", encoding="utf-8") as handle:
        blur_of = {r["frame"]: r["blur_px"] for r in json.load(handle)["keyframes"]}
    frames, c2w = key["frames"], key["c2w"]
    views = choose_views(frames, c2w, np.array([blur_of[int(f)] for f in frames]), min_move=0.14, min_turn=10.0,
                         max_views=max_views)
    images = dense / "images"
    images.mkdir(exist_ok=True)
    wanted = {f"f{f:06d}.jpg" for f in views}
    for stale in images.iterdir():
        if stale.name not in wanted:
            stale.unlink()
    for f in views:
        link = images / f"f{f:06d}.jpg"
        if not link.exists():
            link.symlink_to(out / "keyframes" / "images" / link.name)
    n = export_model(out / "sfm" / "sparse", key["M"], set(int(f) for f in views), dense / "sparse")
    if not runner.gpu:
        raise RuntimeError("patch-match stereo needs CUDA: run with --gpu-host or --colmap-image")
    runner.push("images", "sparse")
    mvs = f"mvs{max_image_size}"
    runner.colmap("image_undistorter", "--image_path", "images", "--input_path", "sparse",
                  "--output_path", mvs, "--max_image_size", str(max_image_size), log="dense.log")
    names = [f"f{f:06d}.jpg" for f in views]
    checked = hasattr(runner, "sizes")  # the remote runner does not list its files
    if resume and checked:
        print(f"[dense] resuming: {dense_maps.drop_broken(runner, mvs, names)} broken map(s) dropped", flush=True)
    runner.colmap("patch_match_stereo", "--workspace_path", mvs,
                  "--PatchMatchStereo.num_iterations", str(iterations),
                  "--PatchMatchStereo.max_image_size", str(max_image_size),
                  "--PatchMatchStereo.depth_min", "0.2", "--PatchMatchStereo.depth_max", "4.5",
                  "--PatchMatchStereo.geom_consistency", "1", log="dense.log")
    if checked:
        dense_maps.require_whole(runner, mvs, names, dense / "sparse")
    runner.colmap("stereo_fusion", "--workspace_path", mvs, "--output_path", f"{mvs}/fused.ply",
                  "--StereoFusion.min_num_pixels", "3", "--StereoFusion.max_depth_error", "0.01",
                  log="dense.log")
    runner.pull(f"{mvs}/fused.ply")
    (dense / "fused.ply").unlink(missing_ok=True)
    (dense / mvs / "fused.ply").rename(dense / "fused.ply")
    return {"mvs_views": int(n), "max_image_size": max_image_size, "iterations": iterations}
