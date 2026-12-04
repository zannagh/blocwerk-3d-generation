"""Stage `place`: puts an existing wall model into this scan; writes place/placement.json (model metres to scan world,
size included) and the numbers behind the decision. A refused scan leaves place/refused.json and stops the run."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..evaluation import markers as detection
from ..findfacets import planes
from ..findfacets.run import load_surfaces, sample
from . import gravity, marker_fit, scan_match
from .reference import CLOUD_CELL, Reference
from .refusal import PlacementRefused


def angles_from_phone(d: Path, wall_model: Path, M: np.ndarray) -> dict:
    """place/model.json: the marker model with the phone's up and angles; returns {segment: [markers', phone's]}."""
    doc, changed = gravity.with_phone_up(marker_fit.load_document(wall_model), M)
    (d / "model.json").write_text(json.dumps({"Json": json.dumps(doc)}), encoding="utf-8")
    return changed


def finish(d: Path, method: str, fit) -> dict:
    """Runs `fit` and writes its result; an earlier result never survives a refusal."""
    placement, refused = d / "placement.json", d / "refused.json"
    for old in (placement, refused, d / "model.json"):
        old.unlink(missing_ok=True)
    try:
        M, numbers = fit()
    except PlacementRefused as e:
        refused.write_text(json.dumps({"method": method, "reasons": e.reasons, "numbers": e.numbers}, indent=1),
                           encoding="utf-8")
        raise
    placement.write_text(json.dumps({"method": method, "model_to_world": M.tolist(), "numbers": numbers}, indent=1),
                         encoding="utf-8")
    return {"method": method, **numbers}


def by_markers(out: Path, wall_model: Path) -> dict:
    """The sheets in the keyframes against the marker-solved model."""
    d = out / "place"
    d.mkdir(exist_ok=True)

    def fit():
        doc = marker_fit.load_document(wall_model)
        dets = detection.detect_all(sorted((out / "keyframes" / "images").glob("f*.jpg")), d / "marker-detections.pkl")
        corners, cameras = marker_fit.scan_corners(dets, out / "poses.json", {m["id"] for m in doc["markers"]})
        M, numbers = marker_fit.fit(doc, corners, cameras)
        return M, {**numbers, "lean_deg_markers_then_phone": angles_from_phone(d, wall_model, M)}
    return finish(d, "markers", fit)


def by_reference(out: Path, reference: Path, surfaces) -> dict:
    """The scan's surface against the reference scan's. `surfaces` are the ones found in this scan."""
    d = out / "place"
    d.mkdir(exist_ok=True)

    def fit():
        points, normals = planes.thin(*sample(out), CLOUD_CELL)
        return scan_match.match(Reference.load(reference), surfaces, points, normals)
    return finish(d, "reference scan", fit)


def load(out: Path) -> tuple[np.ndarray, dict] | None:
    """The placement this scan has, or None."""
    path = out / "place" / "placement.json"
    if not path.exists():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    return np.array(doc["model_to_world"]), {"placement": doc["method"], **doc["numbers"]}


def digest(*files: Path) -> str:
    """Content of the files a placement is made from: a changed reference or model reruns `place`."""
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes() if f.exists() else b"missing")
    return h.hexdigest()[:16]


def inputs(reference: Path | None, wall_model: Path | None, by_markers: bool) -> dict | None:
    if reference:
        return {"by": "reference scan", "reference": digest(reference / "model.json", reference / "cloud.npz")}
    if by_markers and wall_model:
        return {"by": "markers", "model": digest(wall_model)}
    return None


def stage(out: Path, reference: Path | None, wall_model: Path | None) -> dict:
    """Places by the reference scan if one is given, else by the model's markers; a refusal stops the run."""
    try:
        if reference:
            return by_reference(out, reference, load_surfaces(out))
        return by_markers(out, wall_model)
    except PlacementRefused as refused:
        raise SystemExit("[place] refused, nothing placed: " + "; ".join(refused.reasons)) from refused
