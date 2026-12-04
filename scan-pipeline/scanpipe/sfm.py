"""Stage 2a: marker-free structure from motion on the keyframes with COLMAP.

SIFT features, pairs chosen from the ARKit poses (pairs.py), matching with geometric
verification, then COLMAP's global mapper (GLOMAP) with RADIAL cameras (focal, k1, k2 refined): the
video is not distortion-free (scan 1: k1 0.075, k2 -0.107), and a pinhole model bends the
reconstruction. With autofocus the focal length breathes, so keyframes are grouped by ARKit's
per-frame focal length into bins of FOCAL_BIN, one COLMAP camera each. Nothing about the ArUco
markers is used; they are ordinary wall texture here.
"""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .pairs import select_pairs
from .package import ScanPackage


def write_pairs(package: ScanPackage, frames: np.ndarray, names: list[str], path: Path, neighbours: int) -> int:
    pairs = select_pairs(package, frames, neighbours=neighbours)
    with open(path, "w", encoding="utf-8") as handle:
        for i, j in pairs:
            handle.write(f"{names[i]} {names[j]}\n")
    return len(pairs)


FOCAL_BIN = 0.004
MIN_BIN = 40


def camera_params(package: ScanPackage, frames: np.ndarray) -> str:
    K = np.median(package.K[frames], axis=0)
    return f"{K[0, 0]:.3f},{K[0, 2]:.3f},{K[1, 2]:.3f},0,0"


def focal_bins(fx: np.ndarray) -> np.ndarray:
    """Bin index per keyframe: relative focal-length bins of FOCAL_BIN, small bins merged."""
    rel = np.log(fx / np.median(fx)) / FOCAL_BIN
    bins = np.round(rel).astype(int)
    while True:
        values, counts = np.unique(bins, return_counts=True)
        if len(values) == 1 or counts.min() >= MIN_BIN:
            break
        small = values[np.argmin(counts)]
        others = values[values != small]
        bins[bins == small] = others[np.argmin(np.abs(others - small))]
    return np.searchsorted(np.unique(bins), bins)


def reset(out: Path, runner):
    """A (re)run starts clean: no stale database, models or remote job files."""
    (out / "db.db").unlink(missing_ok=True)
    if (out / "sparse").exists():
        shutil.rmtree(out / "sparse")
    if runner.gpu:
        runner.cleanup()
        runner.ssh(f"New-Item -ItemType Directory -Force -Path '{runner.remote}' | Out-Null")


@dataclass
class SfmSettings:
    max_image_size: int
    max_features: int
    neighbours: int

    @classmethod
    def for_runner(cls, runner) -> "SfmSettings":
        return cls(3840, 8192, 30) if runner.gpu else cls(2400, 4096, 15)


def prepare(package: ScanPackage, keyframes_dir: Path, out: Path, runner, settings: SfmSettings) -> dict:
    """Links the images, writes pairs.txt and (remote) uploads both."""
    with open(keyframes_dir / "keyframes.json", encoding="utf-8") as handle:
        rows = json.load(handle)["keyframes"]
    frames = np.array([r["frame"] for r in rows])
    names = [r["image"] for r in rows]
    images = out / "images"
    if not images.exists():
        images.symlink_to(keyframes_dir / "images", target_is_directory=True)
    reset(out, runner)
    n_pairs = write_pairs(package, frames, names, out / "pairs.txt", settings.neighbours)
    bins = focal_bins(package.K[frames, 0, 0])
    cameras = []
    for b in range(bins.max() + 1):
        (out / f"list-{b}.txt").write_text("\n".join(n for n, k in zip(names, bins) if k == b) + "\n", encoding="utf-8")
        cameras.append((f"list-{b}.txt", camera_params(package, frames[bins == b])))
    runner.mkdir("sparse")
    runner.push("images", "pairs.txt", *[c[0] for c in cameras])
    return {"keyframes": len(frames), "pairs": n_pairs, "cameras": cameras}


def extract(runner, settings: SfmSettings, camera: str, image_list: str | None = None):
    extra = ["--image_list_path", image_list] if image_list else []
    runner.colmap("feature_extractor", "--database_path", "db.db", "--image_path", "images", *extra,
                  "--ImageReader.single_camera", "1", "--ImageReader.camera_model", "RADIAL",
                  "--ImageReader.camera_params", camera,
                  "--FeatureExtraction.max_image_size", str(settings.max_image_size),
                  "--SiftExtraction.max_num_features", str(settings.max_features),
                  "--FeatureExtraction.use_gpu", "1" if runner.gpu else "0", log="sfm.log")


def match(runner, pairs: str = "pairs.txt"):
    runner.colmap("matches_importer", "--database_path", "db.db", "--match_list_path", pairs,
                  "--match_type", "pairs", "--FeatureMatching.use_gpu", "1" if runner.gpu else "0",
                  "--FeatureMatching.guided_matching", "1", log="sfm.log")


def reconstruct(runner):
    runner.colmap("global_mapper", "--database_path", "db.db", "--image_path", "images",
                  "--output_path", "sparse", "--GlobalMapper.ba_refine_focal_length", "1",
                  "--GlobalMapper.ba_refine_principal_point", "0",
                  "--GlobalMapper.ba_refine_extra_params", "1", log="sfm.log")
    runner.pull("sparse")


def run(package: ScanPackage, keyframes_dir: Path, out: Path, runner) -> dict:
    """`runner.workdir` is `out`."""
    settings = SfmSettings.for_runner(runner)
    stats = prepare(package, keyframes_dir, out, runner, settings)
    cameras = stats.pop("cameras")
    for image_list, params in cameras:
        extract(runner, settings, params, image_list)
    stats["focal_bins"] = len(cameras)
    match(runner)
    reconstruct(runner)
    return {**stats, **settings.__dict__}
