"""The result zip: result.json first, then exactly the files format.RESULT_FILES selects, each listed with its size and
SHA-256. Written to a temporary name and renamed, so a zip at the final name is always whole."""

import hashlib
import json
import os
import zipfile
from pathlib import Path

from . import format as fmt

SHRINKS = (".json", ".ply", ".bwm")  # images are compressed already: stored as they are


class ResultError(RuntimeError):
    """The pipeline's output lacks a file the server needs."""


def selected(out: Path, job: fmt.Job) -> list[str]:
    """Names (relative, '/') of the output files that go into the zip, sorted."""
    names = set()
    for folder, pattern in fmt.RESULT_FILES:
        base = out / folder
        for path in base.glob(pattern) if base.is_dir() else []:
            if path.is_file() and not path.is_symlink() and not path.name.endswith(fmt.RESULT_SKIP):
                names.add(path.relative_to(out).as_posix())
    for photo in job.photos:
        if (out / "photos" / f"{photo.name}.jpg").is_file():
            names.add(f"photos/{photo.name}.jpg")
    return sorted(names)


def required(job: fmt.Job) -> list[str]:
    """What a usable result must hold; the photo files and viewer only when the job names photos."""
    if not job.photos:
        return [name for name in fmt.RESULT_REQUIRED if not name.startswith(("photos/", "viewer/"))]
    return [*fmt.RESULT_REQUIRED, *(f"photos/{p.name}.jpg" for p in job.photos)]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(out: Path, job: fmt.Job, names: list[str]):
    missing = [name for name in required(job) if name not in names]
    if missing:
        raise ResultError(f"the output lacks {', '.join(missing)}")
    poses = json.loads((out / "poses.json").read_text(encoding="utf-8"))
    if not fmt.same_id(poses.get("scanId"), job.scan_id):
        raise ResultError(f"poses.json is of scan {poses.get('scanId')}, the job's is {job.scan_id}")


def build(out: Path, job: fmt.Job, pipeline_version: str, dest: Path) -> dict:
    """Writes the zip to `dest` and returns its result.json."""
    names = selected(out, job)
    check(out, job, names)
    files = [{"name": name, "bytes": (out / name).stat().st_size, "sha256": sha256(out / name)} for name in names]
    doc = fmt.result_doc(job, pipeline_version, files)
    partial = dest.with_name(dest.name + ".part")
    with zipfile.ZipFile(partial, "w", allowZip64=True) as archive:
        archive.writestr(fmt.RESULT_FILE, json.dumps(doc, indent=1), compress_type=zipfile.ZIP_DEFLATED)
        for name in names:
            method = zipfile.ZIP_DEFLATED if name.endswith(SHRINKS) else zipfile.ZIP_STORED
            archive.write(out / name, name, compress_type=method)
    os.replace(partial, dest)
    return doc
