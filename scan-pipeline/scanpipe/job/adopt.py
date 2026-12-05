"""Takes the first stages of an earlier run of the same scan into a job's output, so the job goes on after them instead
of redoing hours of COLMAP. Only the stages up to `surface`, in order from `keyframes`, and only the files the later
stages read; each gets a done marker that says where it came from.

A stage is taken only when the earlier run finished it: its done marker is there. A run made by hand without markers
needs `trust` (someone checked it), and even then every file the later stages read must be there and not empty.
Files are copied, never linked: a later rerun of a stage must not change the earlier run.
"""

import json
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
# stage -> what must be there and not empty for it to count as finished
ESSENTIAL = {
    "keyframes": ("keyframes/keyframes.json", "keyframes/images"),
    "sfm": ("sfm/sparse",),
    "poses": ("poses.json", "keyframe-poses.npz"),
    "dense": ("dense/fused.ply",),
    "surface": ("surface/mesh.ply",),
}
LIST = "adopted.json"  # in the output: what was taken from where


class AdoptError(ValueError):
    pass


def filled(path: Path) -> bool:
    if path.is_dir():
        return any(path.iterdir())
    return path.is_file() and path.stat().st_size > 0


def remove(path: Path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def bring(src: Path, dst: Path):
    """Copies to a temporary name, then renames: an adopt cut short leaves no half file under the real name, and
    what an earlier cut-short adopt left is replaced."""
    temp = dst.with_name(dst.name + ".adopting")
    remove(temp)
    remove(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, temp, symlinks=False)
    else:
        shutil.copy2(src, temp)
    temp.rename(dst)


def same_scan(source: Path, scan_id: str):
    """Every adopt: the earlier run's poses.json names the scan (keyframes and sfm alone do not say whose they are)."""
    poses = source / "poses.json"
    if not poses.is_file():
        raise AdoptError(f"{source} has no poses.json: cannot tell which scan it is of")
    try:
        found = json.loads(poses.read_text(encoding="utf-8")).get("scanId")
    except (ValueError, AttributeError) as error:
        raise AdoptError(f"{poses} cannot be read: {error}") from error
    if not fmt.same_id(found, scan_id):
        raise AdoptError(f"{source} is of scan {found}, the job's is {scan_id}")


def check(source: Path, names: list[str], scan_id: str, trust: bool):
    order = list(ADOPTABLE)
    if not names or names != order[:len(names)]:
        raise AdoptError(f"adopt stages in order from the first: {', '.join(order)}")
    same_scan(source, scan_id)
    unmarked = [name for name in names if not (source / ".done" / f"{name}.json").is_file()]
    if unmarked and not trust:
        raise AdoptError(f"{source} did not mark {', '.join(unmarked)} finished; give --trust only after checking "
                         f"the run finished them")
    broken = [part for name in names for part in ESSENTIAL[name] if not filled(source / part)]
    if broken:
        raise AdoptError(f"{source} lacks or has empty {', '.join(broken)}")


def marker(source: Path, name: str) -> dict:
    """The earlier run's marker when it has one (its stats and time), always with inputs None like a fresh run."""
    path = source / ".done" / f"{name}.json"
    earlier = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {"stage": name, "seconds": earlier.get("seconds", 0), "host": earlier.get("host", "unknown"),
            "iteration": earlier.get("iteration"), "inputs": None, "adopted": str(source),
            "trusted": not path.exists(), "stats": earlier.get("stats", {})}


def adopt(source: Path, out: Path, names: list[str], scan_id: str, trust: bool = False) -> list[str]:
    """Brings `names` from `source` into `out`; returns what was brought."""
    source, out = source.resolve(), out.resolve()
    check(source, names, scan_id, trust)
    there = [name for name in names if (out / ".done" / f"{name}.json").exists()]
    if there:
        raise AdoptError(f"{', '.join(there)} is there already: adopt into a fresh job output")
    brought = []
    for name in names:
        for part in ADOPTABLE[name]:
            bring(source / part, out / part)
            brought.append(part)
    for name in names:  # markers last: a copy that stops half way leaves no stage marked finished
        fmt.write_json_atomic(out / ".done" / f"{name}.json", marker(source, name))
    stages = {name: "trusted" if marker(source, name)["trusted"] else "marked" for name in names}
    fmt.write_json_atomic(out / LIST, {"from": str(source), "stages": stages})
    return brought


def adopted(out: Path) -> dict:
    """{stage: "marked" | "trusted"} of the stages this output took from an earlier run."""
    try:
        return json.loads((out / LIST).read_text(encoding="utf-8")).get("stages", {})
    except (OSError, ValueError):
        return {}
