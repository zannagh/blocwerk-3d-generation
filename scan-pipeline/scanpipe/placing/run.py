"""Stage `place`: puts an existing wall model into this scan; writes place/placement.json (model metres to scan world,
size included) and the numbers behind the decision. A refused scan leaves place/refused.json and stops the run."""

import json
from pathlib import Path

import numpy as np

import open3d as o3d

from .. import facet_fit
from ..evaluation import markers as detection
from ..facets import facets_of
from ..findfacets import planes
from ..findfacets.run import load_surfaces, sample
from . import gravity, hold_fit, known_holds, marker_fit, scan_match, start
from .reference import CLOUD_CELL, Reference
from .refusal import PlacementRefused, require
from .surface_check import plane_checks, plane_numbers

DETECTIONS = "marker-detections.pkl"  # made again on every placement: keyframes may have changed
RELIEF_SAMPLES = 3_000_000  # surface points for the holds' relief: about 5 mm apart on a room-sized mesh


def angles_from_phone(d: Path, wall_model: Path, M: np.ndarray) -> dict:
    """place/model.json: the marker model with the phone's up and angles; returns {segment: [markers', phone's]}."""
    doc, changed = gravity.with_phone_up(marker_fit.load_document(wall_model), M)
    (d / "model.json").write_text(json.dumps({"Json": json.dumps(doc)}), encoding="utf-8")
    return changed


def on_scanned_surface(main, M, points, numbers: dict):
    """Refuses a marker placement whose main facet does not lie on the scan's own surface."""
    numbers.update(plane_numbers(main, M, points))
    require(plane_checks(numbers), numbers)


def finish(d: Path, method: str, fit) -> dict:
    """Runs `fit` and writes its result; an earlier result never survives a refusal."""
    placement, refused = d / "placement.json", d / "refused.json"
    for old in (placement, refused, d / "model.json", d / DETECTIONS):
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
        dets = detection.detect_all(sorted((out / "keyframes" / "images").glob("f*.jpg")), d / DETECTIONS)
        corners, cameras = marker_fit.scan_corners(dets, out / "poses.json", {m["id"] for m in doc["markers"]})
        M, numbers = marker_fit.fit(doc, corners, cameras)
        on_scanned_surface(marker_fit.main_facet(doc), M, planes.thin(*sample(out), CLOUD_CELL)[0], numbers)
        return M, {**numbers, "lean_deg_markers_then_phone": angles_from_phone(d, wall_model, M)}
    return finish(d, "markers", fit)


def dense_sample(out: Path) -> np.ndarray:
    """Many points of the scan's surface mesh, the same ones on every call: enough to see a hold's relief."""
    mesh = o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply"))
    o3d.utility.random.seed(0)
    return np.asarray(mesh.sample_points_uniformly(RELIEF_SAMPLES).points)


def icp_start(out: Path, doc: dict, manifest: dict, points, normals) -> tuple[np.ndarray, dict]:
    """The facets placed on the surface without markers: rigid ICP from a coarse search, then ICP with the size free
    (start.py: refused when either fails). Planes, angles and size come out right; along a wide flat wall it can slide
    by centimetres."""
    facets = facets_of(doc)
    mesh = o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply"))
    rigid, numbers = start.rigid_or_refused(facet_fit.fit, facets, mesh, manifest,
                                            np.load(out / "keyframe-poses.npz")["c2w"])
    return start.checked(rigid, numbers, facets, points, normals)


def by_holds(out: Path, wall_model: Path, known: Path, manifest: dict) -> dict:
    """The holds in the scan's relief against the wall's known holds, from the facets' ICP placement."""
    d = out / "place"
    d.mkdir(exist_ok=True)

    def fit():
        doc = marker_fit.load_document(wall_model)
        holds = known_holds.load(known)
        points, normals = planes.thin(*sample(out), CLOUD_CELL)
        M0, start = icp_start(out, doc, manifest, points, normals)
        M, numbers = hold_fit.fit(doc, holds, hold_fit.Scan(dense_sample(out), points, normals), M0)
        numbers.update(start)
        on_scanned_surface(marker_fit.main_facet(doc), M, points, numbers)
        return M, {**numbers, "lean_deg_markers_then_phone": angles_from_phone(d, wall_model, M)}
    return finish(d, "holds", fit)


def by_reference(out: Path, reference: Path, surfaces) -> dict:
    """The scan's surface against the reference scan's. `surfaces` are the ones found in this scan."""
    d = out / "place"
    d.mkdir(exist_ok=True)

    def fit():
        points, normals = planes.thin(*sample(out), CLOUD_CELL)
        return scan_match.match(Reference.load(reference), surfaces, points, normals)
    return finish(d, "reference scan", fit)


def by_scan(out: Path) -> dict:
    """A create job: the model the `facets` stage found in this scan becomes place/model.json as it is, with its exact
    placement; nothing is fitted, so nothing can be refused."""
    d = out / "place"
    d.mkdir(exist_ok=True)
    found = out / "facets"
    missing = [name for name in ("model.json", "placement.json") if not (found / name).is_file()]
    if missing:
        raise SystemExit(f"[place] the scan's own model is missing: facets/{', facets/'.join(missing)}; "
                         "run again from `facets`")

    def fit():
        (d / "model.json").write_bytes((found / "model.json").read_bytes())
        M = np.array(json.loads((found / "placement.json").read_text(encoding="utf-8"))["model_to_world"])
        return M, {"facets": len(facets_of(marker_fit.load_document(d / "model.json")))}
    return finish(d, "scan", fit)


def load(out: Path) -> tuple[np.ndarray, dict] | None:
    """The placement this scan has, or None."""
    path = out / "place" / "placement.json"
    if not path.exists():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    return np.array(doc["model_to_world"]), {"placement": doc["method"], **doc["numbers"]}
