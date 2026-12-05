"""The result zip: result.json first, then exactly the files format.RESULT_FILES selects, each listed with its size and
SHA-256. Written to a temporary name and renamed, so a zip at the final name is always whole."""

import hashlib
import json
import os
import zipfile
from pathlib import Path

from ..placing import stage as placing
from . import format as fmt

SHRINKS = (".json", ".ply", ".bwm")  # images are compressed already: stored as they are


class ResultError(RuntimeError):
    """The pipeline's output cannot be the job's result."""


def viewer_files(out: Path) -> set[str]:
    """viewer.json and the files it names; tiles or pieces of an earlier run that it no longer names stay out."""
    path = out / "viewer" / "viewer.json"
    if not path.is_file():
        return set()
    doc = json.loads(path.read_text(encoding="utf-8"))
    named = {"viewer.json", doc.get("mesh", {}).get("texture")}
    named |= {chunk.get("file") for chunk in doc.get("mesh", {}).get("chunks", [])}
    for photo in doc.get("photos", []):
        for level, cells in photo.get("levels", {}).items():
            named |= {f"tiles/{photo['name']}/x{level}/{cell}.webp" for cell in cells}
    found = set()
    for name in filter(None, named):
        file = out / "viewer" / name
        if file.is_file() and not file.is_symlink() and file.resolve().is_relative_to((out / "viewer").resolve()):
            found.add(f"viewer/{name}")
    return found


def selected(out: Path, job: fmt.Job) -> list[str]:
    """Names (relative, '/') of the output files that go into the zip, sorted."""
    names = viewer_files(out)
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


def placed_on(out: Path, model: Path, job: fmt.Job):
    """The output was placed on the job's model: the bundle's model is the job's, and `place` used it."""
    if not model.is_file() or sha256(model) != job.model_sha256:
        raise ResultError(f"the bundle's {job.model_file} is not the job's model (hash differs)")
    marker = out / ".done" / "place.json"
    used = (json.loads(marker.read_text(encoding="utf-8")).get("inputs") or {}).get("model") \
        if marker.is_file() else None
    if used != placing.digest(model):
        raise ResultError("the output was not placed on the job's model: run again from `place`")


def check(out: Path, job: fmt.Job, names: list[str], model: Path):
    missing = [name for name in required(job) if name not in names]
    if missing:
        raise ResultError(f"the output lacks {', '.join(missing)}")
    poses = json.loads((out / "poses.json").read_text(encoding="utf-8"))
    if not fmt.same_id(poses.get("scanId"), job.scan_id):
        raise ResultError(f"poses.json is of scan {poses.get('scanId')}, the job's is {job.scan_id}")
    placed_on(out, model, job)
    if len(names) + 1 > fmt.MAX_ENTRIES:
        raise ResultError(f"{len(names) + 1} entries: the server takes at most {fmt.MAX_ENTRIES}")


def build(out: Path, job: fmt.Job, model: Path, pipeline_version: str, dest: Path) -> dict:
    """Writes the zip to `dest` and returns its result.json. `model` is the bundle's model file."""
    names = selected(out, job)
    check(out, job, names, model)
    files = [{"name": name, "bytes": (out / name).stat().st_size, "sha256": sha256(out / name)} for name in names]
    if sum(f["bytes"] for f in files) > fmt.MAX_UNPACKED:
        raise ResultError(f"the files come to more than the {fmt.MAX_UNPACKED >> 30} GiB the server unpacks")
    doc = fmt.result_doc(job, pipeline_version, files)
    partial = dest.with_name(dest.name + ".part")
    with zipfile.ZipFile(partial, "w", allowZip64=True) as archive:
        archive.writestr(fmt.RESULT_FILE, json.dumps(doc, indent=1), compress_type=zipfile.ZIP_DEFLATED)
        for name in names:
            method = zipfile.ZIP_DEFLATED if name.endswith(SHRINKS) else zipfile.ZIP_STORED
            archive.write(out / name, name, compress_type=method)
    if partial.stat().st_size > fmt.MAX_ZIP:
        partial.unlink()
        raise ResultError(f"the zip is larger than the {fmt.MAX_ZIP >> 30} GiB the server takes")
    os.replace(partial, dest)
    return doc
