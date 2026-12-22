"""The result zip: result.json first, then exactly the files format.RESULT_FILES selects, each listed with its size and
SHA-256. Written to a temporary name and renamed, so a zip at the final name is always whole."""

import hashlib
import json
import os
import zipfile
from pathlib import Path

from ..placing import stage as placing
from . import format as fmt

SHRINKS = (".json", ".ply", ".bwm", ".dist")  # images are compressed already: stored as they are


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
        for file in (f"photos/{photo.name}.jpg", f"photos/{photo.name}.dist"):
            if (out / file).is_file():
                names.add(file)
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


def document(path: Path) -> bytes:
    """The wall geometry document of a model file: the file itself, or the `Json` field of an exported model row
    (Id, WallId, Json, ...) as UTF-8."""
    raw = path.read_bytes()
    try:
        doc = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(doc, dict) or "Json" not in doc:
        return raw
    if not isinstance(doc["Json"], str):
        raise ResultError(f"{path}: its Json field is not a string")
    return doc["Json"].encode("utf-8")


def made_from_scan(out: Path):
    """A create job: `place` took the model the `facets` stage found in this scan, and the output still holds it."""
    marker = out / ".done" / "place.json"
    used = (json.loads(marker.read_text(encoding="utf-8")).get("inputs") or {}) if marker.is_file() else {}
    if used != placing.inputs(out, None, None, False, None, create=True):
        raise ResultError("the output's model is not the one found in this scan: run again from `facets`")
    if (out / fmt.CREATED_MODEL).read_bytes() != (out / "facets" / "model.json").read_bytes():
        raise ResultError(f"{fmt.CREATED_MODEL} is not the model found in this scan: run again from `place`")


def placed_on(out: Path, model: Path | None, job: fmt.Job, placed_with: Path | None = None):
    """The output was placed on the job's model: the bundle's model is the job's, and `place` used it, or used
    `placed_with` (an exported row of the same model) whose document is the bundle model's byte for byte. A create
    job's output instead holds the model found in the scan."""
    if job.create:
        made_from_scan(out)
        return
    if not model.is_file() or sha256(model) != job.model_sha256:
        raise ResultError(f"the bundle's {job.model_file} is not the job's model (hash differs)")
    marker = out / ".done" / "place.json"
    used = (json.loads(marker.read_text(encoding="utf-8")).get("inputs") or {}).get("model") \
        if marker.is_file() else None
    if placed_with is None:
        if used != placing.digest(model):
            raise ResultError("the output was not placed on the job's model: run again from `place`")
        return
    if used != placing.digest(placed_with):
        raise ResultError(f"`place` did not use {placed_with}")
    if document(placed_with) != document(model):
        raise ResultError(f"{placed_with} holds another wall model than the job's: run again from `place`")


def check(out: Path, job: fmt.Job, names: list[str], model: Path | None, placed_with: Path | None = None):
    missing = [name for name in required(job) if name not in names]
    if missing:
        raise ResultError(f"the output lacks {', '.join(missing)}")
    poses = json.loads((out / "poses.json").read_text(encoding="utf-8"))
    if not fmt.same_id(poses.get("scanId"), job.scan_id):
        raise ResultError(f"poses.json is of scan {poses.get('scanId')}, the job's is {job.scan_id}")
    placed_on(out, model, job, placed_with)
    if len(names) + 1 > fmt.MAX_ENTRIES:
        raise ResultError(f"{len(names) + 1} entries: the server takes at most {fmt.MAX_ENTRIES}")


def placement_report(out: Path) -> dict | None:
    """The `place` stage's report of how well the scan was placed (placing/accuracy.py), or None when the placement
    has none (an output of an older pipeline)."""
    path = out / "place" / "placement.json"
    return json.loads(path.read_text(encoding="utf-8")).get("report") if path.is_file() else None


def build(out: Path, job: fmt.Job, model: Path | None, pipeline_version: str, dest: Path,
          placed_with: Path | None = None) -> dict:
    """Writes the zip to `dest` and returns its result.json. `model` is the bundle's model file (None for a create
    job); `placed_with` the model file `place` used when that was not the bundle's (see placed_on)."""
    names = selected(out, job)
    check(out, job, names, model, placed_with)
    files = [{"name": name, "bytes": (out / name).stat().st_size, "sha256": sha256(out / name)} for name in names]
    if sum(f["bytes"] for f in files) > fmt.MAX_UNPACKED:
        raise ResultError(f"the files come to more than the {fmt.MAX_UNPACKED >> 30} GiB the server unpacks")
    doc = fmt.result_doc(job, pipeline_version, files, placement_report(out))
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
