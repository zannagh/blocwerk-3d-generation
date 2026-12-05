"""Takes the first stages of an earlier run of the same scan into a job's output, so the job goes on after them instead
of redoing hours of COLMAP. Only the stages up to `surface`, in order from `keyframes`, and only the files the later
stages read; each gets a done marker that says where it came from. Files are hard-linked where the file system allows
(no extra disk), else copied.
"""

import json
import os
import shutil
from pathlib import Path

from . import format as fmt

# stage -> the files and folders (relative to the output) it leaves for the later stages
ADOPTABLE = {
    "keyframes": ("keyframes",),
    "sfm": ("sfm",),
    "poses": ("poses.json", "keyframe-poses.npz"),
    "dense": ("dense/fused.ply",),
    "surface": ("surface",),
}


class AdoptError(ValueError):
    pass


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def bring(src: Path, dst: Path):
    if dst.exists():
        raise AdoptError(f"{dst} is there already: adopt into a fresh job output")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, symlinks=True, copy_function=link_or_copy)
    else:
        link_or_copy(src, dst)


def check(source: Path, names: list[str], scan_id: str):
    order = list(ADOPTABLE)
    if not names or names != order[:len(names)]:
        raise AdoptError(f"adopt stages in order from the first: {', '.join(order)}")
    missing = [part for name in names for part in ADOPTABLE[name] if not (source / part).exists()]
    if missing:
        raise AdoptError(f"{source} lacks {', '.join(missing)}")
    if "poses" in names:
        found = json.loads((source / "poses.json").read_text(encoding="utf-8")).get("scanId")
        if not fmt.same_id(found, scan_id):
            raise AdoptError(f"{source} is of scan {found}, the job's is {scan_id}")


def marker(source: Path, name: str) -> dict:
    """The earlier run's marker when it has one (its stats and time), always with inputs None like a fresh run."""
    path = source / ".done" / f"{name}.json"
    earlier = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {"stage": name, "seconds": earlier.get("seconds", 0), "host": earlier.get("host", "unknown"),
            "iteration": earlier.get("iteration"), "inputs": None, "adopted": str(source),
            "stats": earlier.get("stats", {})}


def adopt(source: Path, out: Path, names: list[str], scan_id: str) -> list[str]:
    """Brings `names` from `source` into `out`; returns what was brought."""
    source, out = source.resolve(), out.resolve()
    check(source, names, scan_id)
    brought = []
    for name in names:
        for part in ADOPTABLE[name]:
            bring(source / part, out / part)
            brought.append(part)
        fmt.write_json_atomic(out / ".done" / f"{name}.json", marker(source, name))
    return brought
