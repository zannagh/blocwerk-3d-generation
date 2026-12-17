"""Evaluation only: how well a registered photo's pose explains the ArUco markers it shows.

Markers are detected in the photo. Two references:
- scan: the marker corners triangulated from the keyframe detections with the pipeline poses
  (the scan's own frame; measures the photo pose against the scan),
- model: the wall model's corners placed with the rigid fit of eval-markers.json (pipeline_rigid).
Reported: per-corner reprojection error (px) in the photo, median and p90, and per marker.
"""

import json
import pickle
from pathlib import Path

import cv2
import numpy as np

from ..photo_camera import PhotoCamera
from .markers import corner_tracks, load_marker_corners, load_pose_set, triangulate, undistort_detections


def detect(image: np.ndarray) -> dict[int, np.ndarray]:
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    corners, ids, _ = detector.detectMarkers(grey)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


def scan_corners(out: Path, ids: set[int]) -> dict[int, np.ndarray]:
    """Marker corners triangulated from the keyframes' detections and the pipeline poses."""
    cache = out / "eval" / "marker-detections.pkl"
    if not cache.exists():
        return {}
    with open(cache, "rb") as handle:
        dets = pickle.load(handle)
    c2w, K = load_pose_set(out / "poses.json")
    dist = json.loads((out / "poses.json").read_text(encoding="utf-8")).get("distortion", {})
    dets = undistort_detections(dets, K, dist.get("k1", 0.0), dist.get("k2", 0.0))
    tracks = corner_tracks(dets, {i: None for i in ids}, sorted(dets), K, c2w)
    result = {}
    for i in ids:
        pts = [triangulate(tracks[(i, c)]) if len(tracks.get((i, c), [])) >= 3 else None for c in range(4)]
        if all(p is not None for p in pts):
            result[i] = np.array(pts)
    return result


def model_corners(out: Path, model_json: Path) -> dict[int, np.ndarray]:
    path = out / "eval" / "eval-markers.json"
    if not path.exists() or model_json is None:
        return {}
    M = np.array(json.loads(path.read_text(encoding="utf-8"))["pipeline_rigid"]["model_to_world"])
    return {i: c @ M[:3, :3].T + M[:3, 3] for i, c in load_marker_corners(model_json).items()}


def errors(cam: PhotoCamera, detected: dict, reference: dict) -> dict:
    per_marker, all_err = {}, []
    for i, uv in detected.items():
        if i not in reference:
            continue
        u, v, _, _ = cam.project(reference[i])
        e = np.hypot(u - uv[:, 0], v - uv[:, 1])
        per_marker[i] = round(float(np.median(e)), 1)
        all_err += e.tolist()
    if not all_err:
        return {"markers": 0}
    return {"markers": len(per_marker), "corner_px_p50_p90": np.percentile(all_err, [50, 90]).round(1).tolist(),
            "per_marker_px": dict(sorted(per_marker.items()))}


def run(cam: PhotoCamera, image: np.ndarray, out: Path, model_json: Path | None) -> dict:
    detected = detect(image)
    return {"detected": sorted(detected), "vs_scan": errors(cam, detected, scan_corners(out, set(detected))),
            "vs_model": errors(cam, detected, model_corners(out, model_json))}
