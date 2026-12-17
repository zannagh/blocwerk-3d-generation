"""Video decoding through ffmpeg (VideoToolbox on macOS when available)."""

import platform
import subprocess
from pathlib import Path

import numpy as np


def _hwaccel() -> list[str]:
    return ["-hwaccel", "videotoolbox"] if platform.system() == "Darwin" else []


def decode_gray(path: Path, width: int, height: int):
    """Yields every frame of one file as a downscaled grey uint8 image. Variable-frame-rate files pass
    through as stored: without passthrough, ffmpeg's rawvideo output duplicates frames to fill gaps, so
    the count no longer matches the manifest (scan 3: 1709 decoded for 1703 stored)."""
    command = ["ffmpeg", "-v", "fatal", *_hwaccel(), "-i", str(path),
               "-vf", f"scale={width}:{height}:flags=area,format=gray", "-fps_mode", "passthrough",
               "-f", "rawvideo", "-"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=width * height * 4)
    size = width * height
    try:
        while True:
            buffer = process.stdout.read(size)
            if len(buffer) < size:
                break
            yield np.frombuffer(buffer, np.uint8).reshape(height, width)
    finally:
        process.stdout.close()
        process.wait()


def _balanced_sum(terms: list[str]) -> str:
    """ffmpeg's expression parser recurses per '+': nest the sum as a balanced tree."""
    if len(terms) == 1:
        return terms[0]
    mid = len(terms) // 2
    return f"({_balanced_sum(terms[:mid])}+{_balanced_sum(terms[mid:])})"


def extract_frames(path: Path, local_indices: list[int], names: list[str], out_dir: Path, quality: int = 2):
    """Writes the listed frames of one file as full-resolution JPEGs named `names`."""
    if not local_indices or all((out_dir / n).exists() for n in names):
        return
    order = np.argsort(local_indices)
    local = [int(local_indices[i]) for i in order]
    tmp = out_dir / f".tmp-{path.stem}"
    tmp.mkdir(parents=True, exist_ok=True)
    expr = _balanced_sum([f"eq(n\\,{n})" for n in local])
    command = ["ffmpeg", "-v", "error", *_hwaccel(), "-i", str(path), "-vf", f"select={expr}",
               "-fps_mode", "passthrough", "-q:v", str(quality), "-start_number", "0",
               str(tmp / "k%05d.jpg")]
    subprocess.run(command, check=True)
    written = sorted(tmp.glob("k*.jpg"))
    if len(written) != len(local):
        raise RuntimeError(f"{path.name}: wanted {len(local)} frames, ffmpeg wrote {len(written)}")
    for k, src in enumerate(written):
        src.replace(out_dir / names[order[k]])
    tmp.rmdir()
