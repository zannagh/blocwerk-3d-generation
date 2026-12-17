"""Stage 1: pick sharp, well-spread keyframes from the video and extract them at full resolution.

Per frame: predicted motion blur in px (gyro rotation and pose-track image motion during the
exposure) and a content-light sharpness ratio (Laplacian energy at 960 px over the energy at
480 px; blur lowers it). Selection: in each `window` the best frame whose predicted blur is under
`max_blur`, then a coverage spacing that drops frames until the camera has moved `min_move` metres
or turned `min_turn` degrees since the last keyframe.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .package import ScanPackage
from .video import decode_gray, extract_frames

SCORE_W, SCORE_H = 960, 540


@dataclass
class KeyframeSettings:
    window: float = 0.25
    max_blur: float = 4.0
    min_move: float = 0.04
    min_turn: float = 3.0
    wall_distance: float = 1.2


def _score_file(path: str) -> np.ndarray:
    out = []
    for g in decode_gray(Path(path), SCORE_W, SCORE_H):
        g = g.astype(np.float32)
        l1 = cv2.Laplacian(g, cv2.CV_32F)
        l2 = cv2.Laplacian(cv2.resize(g, (SCORE_W // 2, SCORE_H // 2), interpolation=cv2.INTER_AREA), cv2.CV_32F)
        e1, e2 = float(np.mean(l1 * l1)), float(np.mean(l2 * l2))
        out.append(e1 / max(e2, 1e-6))
    return np.array(out)


def sharpness(package: ScanPackage, workers: int = 4) -> np.ndarray:
    files = package.video_files()
    vid, local = package.video_of_frames()
    ratio = np.zeros(len(package.t))
    with ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(_score_file, [str(f) for f in files])):
            idx = np.nonzero(vid == k)[0]
            if len(r) != len(idx):
                raise ValueError(f"{files[k].name}: {len(r)} decoded frames, manifest has {len(idx)}")
            ratio[idx] = r[local[idx]]
    return ratio


def gyro_blur(package: ScanPackage) -> tuple[np.ndarray, np.ndarray]:
    """Blur length in px from rotation about the camera x/y axes, and |omega| in deg/s."""
    gt, omega = package.gyro()
    w = np.stack([np.interp(package.t, gt, omega[:, k]) for k in range(3)], 1)
    perp = np.hypot(w[:, 0], w[:, 1])
    return perp * package.exposure() * package.K[:, 0, 0], np.degrees(np.linalg.norm(w, axis=1))


def pose_blur(package: ScanPackage, distance: float) -> np.ndarray:
    """Image speed of the point `distance` ahead of the camera, times the exposure, in px."""
    c2w, n = package.c2w, len(package.t)
    a, b = np.maximum(np.arange(n) - 1, 0), np.minimum(np.arange(n) + 1, n - 1)
    X = c2w[:, :3, 3] - c2w[:, :3, 2] * distance
    w2c = np.linalg.inv(c2w)

    def project(idx):
        Xc = np.einsum("nij,nj->ni", w2c[idx, :3, :3], X) + w2c[idx, :3, 3]
        z = -Xc[:, 2]
        return np.stack([package.K[idx, 0, 0] * Xc[:, 0] / z, package.K[idx, 1, 1] * Xc[:, 1] / z], 1)

    speed = np.linalg.norm(project(b) - project(a), axis=1) / np.maximum(package.t[b] - package.t[a], 1e-3)
    return speed * package.exposure()


def select(t, c2w, ratio, blur, s: KeyframeSettings) -> np.ndarray:
    keys = np.floor((t - t[0]) / s.window).astype(int)
    rel = ratio / np.maximum(_running_median(ratio, 61), 1e-6)
    score = rel / (1.0 + blur / 3.0)
    chosen = []
    for k in np.unique(keys):
        idx = np.nonzero((keys == k) & (blur < s.max_blur) & (ratio > 0))[0]
        if len(idx):
            chosen.append(int(idx[np.argmax(score[idx])]))
    kept, last = [], None
    for i in chosen:
        if last is not None:
            move = np.linalg.norm(c2w[i, :3, 3] - c2w[last, :3, 3])
            cos = np.clip((np.trace(c2w[i, :3, :3].T @ c2w[last, :3, :3]) - 1) / 2, -1, 1)
            if move < s.min_move and np.degrees(np.arccos(cos)) < s.min_turn:
                continue
        kept.append(i)
        last = i
    return np.array(kept)


def _running_median(x: np.ndarray, size: int) -> np.ndarray:
    pad = size // 2
    xp = np.pad(x, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(xp, size)[:: max(size // 8, 1)]
    med = np.median(windows, axis=1)
    return np.interp(np.arange(len(x)), np.arange(len(med)) * max(size // 8, 1), med)


def run(package: ScanPackage, out: Path, settings: KeyframeSettings | None = None) -> dict:
    s = settings or KeyframeSettings()
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    cached = np.load(out / "scores.npz") if (out / "scores.npz").exists() else None
    if cached is not None and float(cached.get("wall_distance", -1)) == s.wall_distance:
        ratio, blur, omega = cached["ratio"], cached["blur"], cached["omega"]
    else:
        ratio = sharpness(package)
        gblur, omega = gyro_blur(package)
        blur = np.maximum(gblur, pose_blur(package, s.wall_distance))
        np.savez(out / "scores.npz", t=package.t, ratio=ratio, blur=blur, omega=omega, wall_distance=s.wall_distance)
    chosen = select(package.t, package.c2w, ratio, blur, s)
    vid, local = package.video_of_frames()
    files = package.video_files()
    wanted = {f"f{i:06d}.jpg" for i in chosen}
    for stale in images.glob("f*.jpg"):  # a rerun with other settings must not leave old frames
        if stale.name not in wanted:
            stale.unlink()
    for k, path in enumerate(files):
        sel = chosen[vid[chosen] == k]
        extract_frames(path, [int(local[i]) for i in sel], [f"f{i:06d}.jpg" for i in sel], images)
    rows = [{"frame": int(i), "t": float(package.t[i]), "image": f"f{i:06d}.jpg",
             "blur_px": round(float(blur[i]), 2), "sharpness": round(float(ratio[i]), 4)} for i in chosen]
    stats = {"frames": len(package.t), "keyframes": len(chosen),
             "blur_px_all_p50_p90": np.percentile(blur, [50, 90]).round(2).tolist(),
             "blur_px_keyframes_p50_p90": np.percentile(blur[chosen], [50, 90]).round(2).tolist(),
             "rotation_deg_s_p50_p90": np.percentile(omega, [50, 90]).round(1).tolist(),
             "exposure_s_p50": float(np.median(package.exposure())),
             "settings": s.__dict__}
    with open(out / "keyframes.json", "w", encoding="utf-8") as handle:
        json.dump({"stats": stats, "keyframes": rows}, handle, indent=1)
    return stats
