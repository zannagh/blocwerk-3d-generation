"""Places a marker-solved wall model by the ArUco sheets still on the wall: size adjusted, judged on left-out sheets.

`corners` is {(marker id, corner 0..3): point in the scan world}, triangulated from the keyframes.
"""

import json
from pathlib import Path

import numpy as np

from ..evaluation import markers as detection
from ..facets import Facet
from ..geometry import robust_similarity, similarity_matrix
from .refusal import require
from .similarity import scale_check

FOLDS = 5
MIN_SHARE = 0.60  # of the model's sheets (all, and on the main wall) that the scan must show
MEDIAN_MM, P90_MM = 8.0, 15.0  # in-plane error of left-out sheets on the main wall
OFF_PLANE_MM = 10.0  # their middle error out of the main wall's plane (scan 3: 5.1)
OUTLIER_MM, MAX_OUTLIERS = 40.0, 0.20  # sheets that moved or carry another id
MIN_SPREAD_M = 0.5
MIN_VIEWS = 8
COPLANAR_DEG, COPLANAR_MM = 2.0, 30.0
MAX_UP_DEG = 3.0  # the model's up against the phone's (marker models were 1.6 to 2 degrees off)
SCAN_UP = np.array([0.0, 1.0, 0.0])


def load_document(model_json: Path) -> dict:
    doc = json.loads(Path(model_json).read_text(encoding="utf-8"))
    return json.loads(doc["Json"]) if "Json" in doc else doc


def main_facets(doc: dict) -> tuple[set[str], np.ndarray]:
    """Ids of the reference facet and the facets in its plane, and the reference (u, v, n) as rows."""
    facets = {str(f["id"]): f for s in doc["segments"] for f in s["facets"]}
    ref = facets[str(doc.get("world", {}).get("referenceFacet", next(iter(facets))))]
    n = np.cross(ref["u"], ref["v"])
    flat = np.cos(np.radians(COPLANAR_DEG))
    ids = {i for i, f in facets.items() if np.cross(f["u"], f["v"]) @ n > flat
           and abs((np.array(f["origin"]) - ref["origin"]) @ n) < COPLANAR_MM}
    return ids, np.array([ref["u"], ref["v"], n])


def main_facet(doc: dict) -> Facet:
    """The reference facet (the main wall) with its extent, in model metres."""
    facets = {str(f["id"]): f for g in doc["segments"] for f in g["facets"]}
    f = facets[str(doc.get("world", {}).get("referenceFacet", next(iter(facets))))]
    u, v, e = np.array(f["u"], float), np.array(f["v"], float), f["extentMm"]
    n = np.cross(u, v)
    return Facet(str(f["id"]), "main", np.array(f["origin"], float) / 1000, u, v, n / np.linalg.norm(n),
                 e["aMin"] / 1000, e["aMax"] / 1000, e["bMin"] / 1000, e["bMax"] / 1000)


def triangulate_track(track):
    """One corner from all its views; the worst views are dropped three times."""
    x = detection.triangulate(track)
    for _ in range(3):
        p = np.array([P @ [*x, 1] for P, _ in track])
        err = np.linalg.norm(p[:, :2] / p[:, 2:] - [uv for _, uv in track], axis=1)
        good = [t for t, e in zip(track, err) if e <= max(2.5 * np.median(err), 2.0)]
        if len(good) < 4:
            break
        x, track = detection.triangulate(good), good
    return x


def scan_corners(dets: dict, poses_json: Path, known: set[int]) -> tuple[dict, np.ndarray]:
    """Triangulated corners of the known sheets, and the keyframes' camera centres."""
    c2w, K = detection.load_pose_set(poses_json)
    dist = json.loads(Path(poses_json).read_text(encoding="utf-8")).get("distortion", {})
    dets = detection.undistort_detections(dets, K, dist.get("k1", 0.0), dist.get("k2", 0.0))
    tracks = detection.corner_tracks(dets, known, sorted(dets), K, c2w)
    corners = {k: triangulate_track(t) for k, t in tracks.items() if len(t) >= MIN_VIEWS}
    return corners, c2w[sorted(dets), :3, 3]


def arrays(doc: dict, corners: dict):
    """(sheet ids, model corners in metres, scan corners, on the main wall) for sheets in both."""
    markers = {m["id"]: m for m in doc["markers"]}
    keys = [k for k in sorted(corners) if k[0] in markers]
    main, _ = main_facets(doc)
    A = np.array([markers[i]["cornersWorldMm"][c] for i, c in keys], float).reshape(-1, 3) / 1000
    return (np.array([i for i, _ in keys], int), A, np.array([corners[k] for k in keys]).reshape(-1, 3),
            np.array([str(markers[i]["facet"]) in main for i, _ in keys], bool))


def errors_mm(A, B, s, R, t):
    """Scan corners brought into the model, minus the model's corners."""
    return ((B - t) @ R / s - A) * 1000


def left_out_errors(ids, A, B) -> np.ndarray:
    """Every corner's error under a fit that did not use its sheet."""
    out, order = np.zeros_like(A), np.random.default_rng(0).permutation(np.unique(ids))
    for k in range(FOLDS):
        test = np.isin(ids, order[k::FOLDS])
        s, R, t, _ = robust_similarity(A[~test], B[~test])
        out[test] = errors_mm(A[test], B[test], s, R, t)
    return out


def disagreeing(ids, A, B) -> list[int]:
    """Sheets whose corners miss by over OUTLIER_MM when they are left out (moved, or one id in two places)."""
    size = np.linalg.norm(left_out_errors(ids, A, B), axis=1)
    return [int(i) for i in np.unique(ids) if np.median(size[ids == i]) > OUTLIER_MM]


def whole_surfaces_disagreeing(doc: dict, ids, moved: list[int]) -> list[str]:
    """Facets of which every seen sheet (at least two) disagrees: the fit may have followed the wrong surface."""
    facet_of = {m["id"]: str(m["facet"]) for m in doc["markers"]}
    seen = {}
    for i in np.unique(ids):
        seen.setdefault(facet_of[int(i)], []).append(int(i))
    return sorted(f for f, sheets in seen.items() if len(sheets) >= 2 and set(sheets) <= set(moved))


def judge(doc, ids, A, B, main) -> dict:
    """The numbers the refusal rules look at, on the sheets that agree."""
    _, axes = main_facets(doc)
    e = left_out_errors(ids, A, B)
    in_plane = np.linalg.norm((e[main] @ axes.T)[:, :2], axis=1)
    spread = np.linalg.svd(A[main] - A[main].mean(0), compute_uv=False)[:2] / np.sqrt(main.sum())
    return {"left_out_in_plane_mm_p50_p90_max": np.percentile(in_plane, [50, 90, 100]).round(1).tolist(),
            "left_out_off_plane_mm_p50": round(float(np.median(np.abs(e[main] @ axes[2]))), 1),
            "main_spread_m": spread.round(2).tolist()}


def orientation(doc: dict, R: np.ndarray, B: np.ndarray, cameras) -> dict:
    """How the placed model stands: its up against the phone's, and whether the main wall faces the cameras.
    Sheets in one plane also fit their mirror image turned over; these two catch that."""
    _, axes = main_facets(doc)
    up = np.array(doc.get("world", {}).get("up") or [0, 0, 1], float)
    out = {"up_off_deg": round(float(np.degrees(np.arccos(np.clip(R @ up / np.linalg.norm(up) @ SCAN_UP, -1, 1)))), 2)}
    if cameras is not None and len(cameras):
        out["main_faces_cameras"] = bool((R @ axes[2]) @ (np.mean(cameras, 0) - B.mean(0)) > 0)
    return out


def fit(doc: dict, corners: dict, cameras=None) -> tuple[np.ndarray, dict]:
    """(model metres to scan world, numbers), or PlacementRefused. `cameras`: camera centres in the scan world."""
    main_ids, _ = main_facets(doc)
    sheets = len(doc["markers"])
    main_sheets = sum(str(m["facet"]) in main_ids for m in doc["markers"])
    ids, A, B, main = arrays(doc, corners)
    seen, seen_main = len(np.unique(ids)), len(np.unique(ids[main]))
    numbers = {"sheets_seen": seen, "sheets_in_model": sheets, "main_sheets_seen": seen_main,
               "main_sheets_in_model": main_sheets}
    require([(sheets > 0, "the wall model has no marker sheets"),
             (seen >= MIN_SHARE * sheets, f"only {seen} of {sheets} sheets seen (limit {MIN_SHARE:.0%})"),
             (seen_main >= max(MIN_SHARE * main_sheets, 4), f"only {seen_main} of {main_sheets} sheets of the main "
              f"wall seen (limit {MIN_SHARE:.0%})")], numbers)
    moved = disagreeing(ids, A, B)
    whole = whole_surfaces_disagreeing(doc, ids, moved)
    keep = ~np.isin(ids, moved)
    ids, A, B, main = ids[keep], A[keep], B[keep], main[keep]
    numbers.update({"disagreeing_sheets": moved, "surfaces_disagreeing": whole, **judge(doc, ids, A, B, main)})
    s, R, t, _ = robust_similarity(A, B)
    numbers.update({"scale": round(float(s), 5), **orientation(doc, R, B, cameras)})
    p50, p90, _ = numbers["left_out_in_plane_mm_p50_p90_max"]
    bad = len(numbers["disagreeing_sheets"])
    require([scale_check(s),
             (numbers["up_off_deg"] <= MAX_UP_DEG, f"the model would stand {numbers['up_off_deg']:.1f} degrees off "
              "the phone's up (mirrored, another wall, or the model's up is off)"),
             (numbers.get("main_faces_cameras", True), "the main wall would face away from the cameras"),
             (min(numbers["main_spread_m"]) >= MIN_SPREAD_M, "the sheets on the main wall lie almost in one line"),
             (p50 <= MEDIAN_MM, f"left-out sheets miss by {p50} mm (limit {MEDIAN_MM:.0f})"),
             (p90 <= P90_MM, f"one in ten left-out corners misses by over {p90} mm (limit {P90_MM:.0f})"),
             (numbers["left_out_off_plane_mm_p50"] <= OFF_PLANE_MM, f"left-out sheets miss the wall's plane by "
              f"{numbers['left_out_off_plane_mm_p50']} mm (limit {OFF_PLANE_MM:.0f})"),
             (not whole, f"every seen sheet of surface {', '.join(whole)} disagrees with the model"),
             (bad <= MAX_OUTLIERS * seen, f"{bad} of {seen} sheets disagree with the model (moved?)")], numbers)
    return similarity_matrix(s, R, t), numbers
