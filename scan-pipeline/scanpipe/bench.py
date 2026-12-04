"""Benchmarks per stage: wall clock, where it ran, input size, peak memory; appended to a run log.

The iteration id is the run date plus the package's git hash ("-dirty" with local changes), so the
numbers can be shown per pipeline iteration. Local peak RAM is the process's (and its children's)
max resident size so far in this invocation. Remote peaks (GPU memory and COLMAP's peak working set
on the PC) are sampled every 5 s while COLMAP runs (runner.PcRunner).
"""

import datetime
import json
import platform
import resource
import subprocess
from pathlib import Path

PC_LABEL = "GPU PC (RTX 4070 Ti Super 16 GB, 64 GB RAM)"


def iteration_id() -> str:
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(["git", "-C", str(here), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--", "."], capture_output=True,
                               text=True).stdout.strip()
        sha += "-dirty" if dirty else ""
    except (subprocess.CalledProcessError, FileNotFoundError):
        sha = "nogit"
    return f"{datetime.date.today().isoformat()}-{sha}"


def local_label() -> str:
    if platform.system() == "Darwin":
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout or 0) / 2 ** 30
        return f"Mac ({chip}, {mem:.0f} GB)"
    return platform.node()


def peak_rss_gb() -> float:
    scale = 1 if platform.system() == "Darwin" else 1024  # bytes on macOS, KiB on Linux
    peak = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return round(peak * scale / 2 ** 30, 2)


INPUT_KEYS = ("frames", "keyframes", "pairs", "max_image_size", "max_features", "registered_keyframes",
              "mvs_views", "iterations", "mvs_points", "mesh_triangles", "mm_per_px", "views_used")


def inputs_of(stats: dict) -> dict:
    return {k: stats[k] for k in INPUT_KEYS if isinstance(stats, dict) and k in stats}


def ran_on(host: str) -> str:
    """The label of where a stage ran: host is "gpu-pc", "docker" (COLMAP in an image on this machine) or local."""
    return PC_LABEL if host == "gpu-pc" else f"Docker image on {local_label()}" if host == "docker" else local_label()


def record(out: Path, iteration: str, stage: str, seconds: float, host: str, stats: dict, remote_peaks: dict):
    row = {"iteration": iteration, "stage": stage, "seconds": seconds,
           "ran_on": ran_on(host), "inputs": inputs_of(stats),
           "local_peak_rss_gb": peak_rss_gb(), **({"pc_peaks": remote_peaks} if remote_peaks else {}),
           "finished": datetime.datetime.now().isoformat(timespec="seconds")}
    with open(out / "runlog.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    return row
