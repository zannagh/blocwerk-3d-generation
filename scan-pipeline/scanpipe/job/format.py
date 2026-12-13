"""The files a scan job exchanges with the Blocwerk server, in one place: `job.json` (in the job's bundle, next to the
wall's `model.json`), the result zip with `result.json`, and `status.json` (what a run is doing, for the runner).

The server's side of this contract is blocwerk's docs/scan-processing.md (version 1): it refuses a zip with any name
outside its folders, a file not listed in result.json, or a size or hash that does not match.
"""

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

JOB_FORMAT = "blocwerk-scan-job/1"
RESULT_FORMAT = "blocwerk-scan-result/1"
JOB_FILE = "job.json"
RESULT_FILE = "result.json"
RESULT_ZIP = "result.zip"
STATUS_FILE = "status.json"
KNOWN_HOLDS_FILE = "known-holds.json"  # in the work folder: job.json's holds for the `place` stage
PLACEMENTS = ("markers", "holds", "auto")

# What the zip carries, as (folder, glob) relative to the pipeline's output: what the server's import reads.
# photos/<name>.jpg is added per photo of job.json (the other photo files are review pictures).
RESULT_FILES = (
    (".", "poses.json"),
    ("ortho", "facets-world.json"),
    ("ortho", "facet-*.jpg"),
    ("photos", "photos.json"),
    ("place", "model.json"),
    ("place", "placement.json"),
    ("web", "mesh.gltf.json"),
    ("web", "mesh-texture.jpg"),
    ("cloud", "point-cloud.ply"),
)
# viewer/: viewer.json and the files it names (result.viewer_files)
# The server's limits for a result zip.
MAX_ZIP = 2 << 30
MAX_UNPACKED = 6 << 30
MAX_ENTRIES = 20000
# ortho/facet-<id>-flat.jpg is the review's "before" picture, not an orthophoto
RESULT_SKIP = ("-flat.jpg",)
# Without these the result is no result: the run failed even if every stage said it finished.
RESULT_REQUIRED = ("poses.json", "ortho/facets-world.json", "photos/photos.json", "place/model.json", "web/mesh.gltf.json",
                   "viewer/viewer.json")


class JobError(ValueError):
    """job.json cannot be used."""


@dataclass
class JobPhoto:
    file: str  # the package name, relative to the scan's folder
    name: str  # the file name without folder and extension: the pipeline's photos/<name>.jpg
    col: int
    row: int


@dataclass
class Job:
    job_id: str
    scan_id: str
    wall_id: str
    requested_by: str
    model_id: str
    model_sha256: str
    model_file: str
    requested_at: str | None = None
    photos: list[JobPhoto] = field(default_factory=list)
    place_by_markers: bool = True
    placement: str = "markers"  # markers | holds | auto (markers when the wall has them on and the model has sheets)
    wall_markers: bool = True  # the wall's marker setting
    holds: dict | None = None  # {"generation", "items": [{"id", "facet", "aMm", "bMm", "widthMm", "heightMm"}]}


def placement_of(options: dict) -> str:
    """The placement mode; a job.json from before the mode keeps its placeByMarkers (false: none, as then)."""
    mode = options.get("placement")
    if mode is None:
        return "markers" if bool(options.get("placeByMarkers", True)) else "none"
    if mode not in PLACEMENTS:
        raise JobError(f"job.json options.placement is {mode!r}, not one of {', '.join(PLACEMENTS)}")
    return mode


def holds_of(doc: dict) -> dict | None:
    holds = doc.get("holds")
    if holds is None:
        return None
    if not isinstance(holds, dict) or not isinstance(holds.get("items"), list):
        raise JobError("job.json holds needs an items list")
    return holds


def safe_relative(value, what: str) -> str:
    """A plain relative path inside its folder: no root, drive, backslash or `..`."""
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise JobError(f"{what} is not a relative path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or any(part in ("", ".") for part in value.split("/")):
        raise JobError(f"{what} is not a plain relative path: {value!r}")
    return value


def text(doc: dict, key: str) -> str:
    value = doc.get(key)
    if not isinstance(value, str) or not value:
        raise JobError(f"job.json has no {key}")
    return value


def photo(entry) -> JobPhoto:
    if not isinstance(entry, dict) or not all(type(entry.get(k)) is int for k in ("col", "row")):
        raise JobError(f"job.json photo entry needs file, name, col and row: {entry!r}")
    file = safe_relative(entry.get("file"), "photo file")
    name = entry.get("name") or PurePosixPath(file).stem
    if name != PurePosixPath(file).stem:
        raise JobError(f"photo {file!r}: the pipeline names it {PurePosixPath(file).stem!r}, job.json {name!r}")
    return JobPhoto(file, name, entry["col"], entry["row"])


def read_job(path: Path) -> Job:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise JobError(f"job.json cannot be read: {error}") from error
    if not isinstance(doc, dict) or doc.get("schema") != JOB_FORMAT:
        raise JobError(f"job.json is not {JOB_FORMAT}")
    model = doc.get("model") if isinstance(doc.get("model"), dict) else {}
    photos = [photo(entry) for entry in doc.get("photos") or []]
    if len({p.name.lower() for p in photos}) != len(photos):
        raise JobError("job.json names two photos the same (the pipeline keys photos by name)")
    if len({(p.col, p.row) for p in photos}) != len(photos):
        raise JobError("job.json puts two photos on one panel")
    options = doc.get("options") if isinstance(doc.get("options"), dict) else {}
    return Job(job_id=text(doc, "jobId"), scan_id=text(doc, "scanId"), wall_id=text(doc, "wallId"),
               requested_by=text(doc, "requestedBy"), model_id=text(model, "id"), model_sha256=text(model, "sha256"),
               model_file=safe_relative(model.get("file", "model.json"), "model file"),
               requested_at=doc.get("requestedAt"), photos=photos,
               place_by_markers=bool(options.get("placeByMarkers", True)), placement=placement_of(options),
               wall_markers=bool(options.get("wallMarkers", True)), holds=holds_of(doc))


def same_id(a, b) -> bool:
    """Ids are uuids: the phone writes them upper case, the server may write them lower case."""
    return isinstance(a, str) and isinstance(b, str) and a.lower() == b.lower()


def result_doc(job: Job, pipeline_version: str, files: list[dict]) -> dict:
    """result.json: whose result this is, what made it, and every file in the zip ({name, bytes, sha256})."""
    return {"schema": RESULT_FORMAT, "jobId": job.job_id, "scanId": job.scan_id,
            "model": {"id": job.model_id, "sha256": job.model_sha256}, "pipelineVersion": pipeline_version[:200],
            "files": files}


def write_json_atomic(path: Path, doc: dict):
    """Writes in one step, so a reader (the runner) never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        json.dump(doc, stream, indent=1)
    os.replace(temp, path)


def read_status(work: Path) -> dict | None:
    """The run's status.json in its work folder, or None before the first one."""
    try:
        return json.loads((work / STATUS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
