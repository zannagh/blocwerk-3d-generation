"""A scan job on disk for the job-mode tests: bundle (job.json, model.json), scan folder, pipeline output."""

import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

from scanpipe.placing import stage as placing

SCAN = "6f1e0000-0000-4000-8000-000000000001"
JOB = "1b0c0000-0000-4000-8000-000000000002"
MODEL = b'{"segments": []}'

# The server's rules for a result zip (blocwerk docs/scan-processing.md)
ALLOWED = ("ortho/", "photos/", "place/", "web/", "mesh/", "viewer/", "cloud/")


def job_doc(**changes) -> dict:
    doc = {"schema": "blocwerk-scan-job/1", "jobId": JOB, "scanId": SCAN, "wallId": "a3d2", "requestedBy": "e7b1",
           "requestedAt": "2026-12-05T14:03:00+00:00",
           "model": {"id": "9c4a", "file": "model.json", "sha256": hashlib.sha256(MODEL).hexdigest()},
           "photos": [{"file": "photos/p01.heic", "name": "p01", "col": 0, "row": 0},
                      {"file": "photos/p02.jpg", "name": "p02", "col": 1, "row": 0}],
           "options": {"placeByMarkers": True}, "later": "ignored"}
    doc.update(changes)
    return doc


def bundle(tmp: Path, **changes) -> Path:
    folder = tmp / "bundle"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job.json").write_text(json.dumps(job_doc(**changes)), encoding="utf-8")
    (folder / "model.json").write_bytes(MODEL)
    return folder


def scan(tmp: Path, scan_id: str = SCAN) -> Path:
    folder = tmp / "scan"
    (folder / "photos").mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps({"scanId": scan_id, "frames": []}), encoding="utf-8")
    for name in ("p01.heic", "p02.jpg"):
        (folder / "photos" / name).write_bytes(b"photo " + name.encode())
    return folder


OUTPUT = {
    "poses.json": json.dumps({"schema": "blocwerk-poses/1", "scanId": SCAN}),
    "keyframe-poses.npz": "npz",
    "stats.json": "{}",
    "ortho/facets-world.json": "{}",
    "ortho/facet-3.jpg": "ortho",
    "ortho/facet-3-flat.jpg": "flat",
    "ortho/heights-3.png": "heights",
    "photos/photos.json": "{}",
    "photos/p01.jpg": "p01",
    "photos/p02.jpg": "p02",
    "photos/p01-render.jpg": "render",
    "place/model.json": "{}",
    "place/placement.json": "{}",
    "place/marker-detections.pkl": "pickle",
    "web/mesh.gltf.json": "{}",
    "web/mesh-texture.jpg": "texture",
    "viewer/viewer.json": json.dumps({"photos": [{"name": "p01", "levels": {"1": ["0_0"]}}],
                                      "mesh": {"texture": "mesh/texture.jpg", "chunks": [{"file": "mesh/0.bwm"}]}}),
    "viewer/tiles/p01/x1/0_0.webp": "tile",
    "viewer/tiles/old/x1/0_0.webp": "an earlier run's tile",
    "viewer/mesh/texture.jpg": "texture",
    "viewer/mesh/0.bwm": "piece",
    "viewer/mesh/7.bwm": "an earlier run's piece",
    "cloud/point-cloud.ply": "ply",
    "renders/overview.jpg": "render",
    "dense/fused.ply": "fused",
}


def output(out: Path, skip: tuple = (), model: Path | None = None) -> Path:
    """A whole pipeline output; with `model` also the place marker that says it was placed on that model."""
    for name, content in OUTPUT.items():
        if name not in skip:
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            (out / name).write_text(content, encoding="utf-8")
    if model is not None:
        (out / ".done").mkdir(exist_ok=True)
        (out / ".done" / "place.json").write_text(json.dumps({"inputs": {"model": placing.digest(model)}}))
    return out


def server_check(path: Path) -> dict:
    """What the server checks before it takes a result zip; returns result.json."""
    with zipfile.ZipFile(path) as archive:
        doc = json.loads(archive.read("result.json"))
        entries = [n for n in archive.namelist() if n != "result.json" and not n.endswith("/")]
        for name in entries:
            path_ = PurePosixPath(name)
            assert not path_.is_absolute() and ".." not in path_.parts and "\\" not in name
            assert name == "poses.json" or name.startswith(ALLOWED), name
        listed = {f["name"]: f for f in doc["files"]}
        assert len(listed) == len(doc["files"])
        assert sorted(listed) == sorted(entries)
        for name in entries:
            data = archive.read(name)
            assert listed[name]["bytes"] == len(data)
            assert listed[name]["sha256"] == hashlib.sha256(data).hexdigest()
        assert json.loads(archive.read("poses.json"))["scanId"] == doc["scanId"]
    return doc
