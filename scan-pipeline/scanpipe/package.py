"""Reads a blocwerk-scan/1 capture package (BlocwerkCompanion) into numpy arrays.

Conventions (ARKit): a pose is camera-to-world, 4x4, stored column-major in the manifest. The world
is gravity aligned with +y up. Camera axes: +x right, +y up, the camera looks along -z. Intrinsics
refer to the landscape video frame (3840x2160) with image y pointing down. Video frames and manifest
frames are one-to-one; depth file names carry the global frame index (depth/f000006.png = frame 6).
"""

import bisect
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class ScanPackage:
    """One capture package on disk with its manifest parsed."""

    root: Path
    manifest: dict
    t: np.ndarray = field(init=False)
    c2w: np.ndarray = field(init=False)
    K: np.ndarray = field(init=False)

    def __post_init__(self):
        frames = self.manifest["frames"]
        self.t = np.array([f["t"] for f in frames])
        flat = np.array([f["pose"] for f in frames], dtype=np.float64)
        self.c2w = flat.reshape(-1, 4, 4).transpose(0, 2, 1)
        k = [f["intrinsics"] for f in frames]
        self.K = np.zeros((len(frames), 3, 3))
        self.K[:, 0, 0] = [x["fx"] for x in k]
        self.K[:, 1, 1] = [x["fy"] for x in k]
        self.K[:, 0, 2] = [x["cx"] for x in k]
        self.K[:, 1, 2] = [x["cy"] for x in k]
        self.K[:, 2, 2] = 1.0

    @classmethod
    def open(cls, root) -> "ScanPackage":
        root = Path(root).expanduser().resolve()
        with open(root / "manifest.json", encoding="utf-8") as handle:
            return cls(root, json.load(handle))

    @property
    def scan_id(self) -> str:
        return self.manifest["scanId"]

    @property
    def size(self) -> tuple[int, int]:
        return self.manifest["video"]["width"], self.manifest["video"]["height"]

    def exposure(self) -> np.ndarray:
        """Exposure time per frame in seconds (per-frame camera state, else the locked value)."""
        lock = (self.manifest.get("exposureLock") or {}).get("exposureDurationSeconds")
        values = [(f.get("camera") or {}).get("exposureDurationSeconds") or lock for f in self.manifest["frames"]]
        if any(v is None for v in values):
            raise ValueError("manifest has no exposure time (neither per frame nor exposureLock)")
        return np.array(values, float)

    def lens_position(self) -> np.ndarray:
        lock = (self.manifest.get("exposureLock") or {}).get("lensPosition", np.nan)
        return np.array([(f.get("camera") or {}).get("lensPosition") or lock for f in self.manifest["frames"]], float)

    def video_files(self) -> list[Path]:
        return [self.root / v["file"] for s in self.manifest["segments"] for v in s["videos"]]

    def video_of_frames(self) -> tuple[np.ndarray, np.ndarray]:
        """Per frame: index into video_files() and the frame index inside that file."""
        videos = [v for s in self.manifest["segments"] for v in s["videos"]]
        starts = [v["startTime"] for v in videos]
        vid = np.array([bisect.bisect_right(starts, x + 1e-4) - 1 for x in self.t])
        if (vid < 0).any():
            raise ValueError(f"{int((vid < 0).sum())} frames are stamped before the first video starts")
        local = np.zeros(len(self.t), dtype=int)
        for k in np.unique(vid):
            idx = np.nonzero(vid == k)[0]
            local[idx] = np.arange(len(idx))
        return vid, local

    def depth_entries(self) -> list[dict]:
        """The LiDAR depth maps; empty for a package recorded without LiDAR."""
        return self.manifest.get("depth") or []

    def depth_frame_indices(self) -> np.ndarray:
        return np.array([int(re.search(r"f(\d+)", e["file"]).group(1)) for e in self.depth_entries()], int)

    def load_depth(self, entry: dict) -> tuple[np.ndarray, np.ndarray]:
        """Depth in metres (0 = no value) and confidence 0/1/2."""
        depth = np.asarray(Image.open(self.root / entry["file"]), np.float32) / 1000.0
        confidence = np.asarray(Image.open(self.root / entry["confidenceFile"]))
        return depth, confidence

    def depth_K(self, frame: int, depth_shape: tuple[int, int]) -> np.ndarray:
        """Video intrinsics scaled to the depth map (same field of view, centred)."""
        h, w = depth_shape
        scale = w / self.size[0]
        if h < self.size[1] * scale - 1:
            raise ValueError(f"depth map {w}x{h} is wider than the video's aspect ratio")
        band = (h - self.size[1] * scale) / 2
        K = self.K[frame].copy()
        K[:2] *= scale
        K[1, 2] += band
        return K

    def gyro(self) -> tuple[np.ndarray, np.ndarray]:
        """(t, omega) in rad/s, device axes, 100 Hz."""
        a = np.loadtxt(self.root / "raw" / "imu-gyro.csv", delimiter=",", skiprows=1)
        return a[:, 0], a[:, 1:4]
