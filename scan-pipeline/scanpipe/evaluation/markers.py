"""Evaluation only: how well a pose set explains the wall's ArUco markers (never used for poses).

The wall model (model.json) has the 3D corners of every marker. Markers are detected in the
keyframes; the model is placed in the pose set's world by triangulating the detected corners
with the poses and fitting one rigid transform (and, for reference, one similarity) to the model
corners. Then every detected corner is compared with the projected model corner.
Markers whose triangulated corners lie more than MAX_CONFLICT_M from the robust placement (an id seen
in two places) are left out and listed. Reported: per-frame median corner error (px), median and p90
over frames, and the 3D residual of the triangulated corners (mm).
"""

import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..geometry import FLIP, robust_similarity, similarity_matrix


def load_marker_corners(model_json: Path) -> dict[int, np.ndarray]:
    with open(model_json, encoding="utf-8") as handle:
        model = json.loads(json.load(handle)["Json"])
    return {m["id"]: np.array(m["cornersWorldMm"]) / 1000.0 for m in model["markers"]}


def _detect(path: str):
    grey = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    corners, ids, _ = detector.detectMarkers(grey)
    if ids is None:
        return path, [], []
    return path, [int(i) for i in ids.ravel()], [c.reshape(4, 2) for c in corners]


def detect_all(images: list[Path], cache: Path) -> dict[int, tuple[list, list]]:
    if cache.exists():
        with open(cache, "rb") as handle:
            return pickle.load(handle)
    out = {}
    with ProcessPoolExecutor(6) as ex:
        for path, ids, corners in ex.map(_detect, [str(p) for p in images], chunksize=8):
            out[int(Path(path).stem[1:7])] = (ids, corners)
    with open(cache, "wb") as handle:
        pickle.dump(out, handle)
    return out


def projection(K: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    w2c = FLIP @ np.linalg.inv(c2w)
    return K @ w2c[:3]


def triangulate(observations: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray | None:
    """Linear triangulation of one point from (3x4 P, uv) observations."""
    if len(observations) < 2:
        return None
    rows = []
    for P, (u, v) in observations:
        rows.append(u * P[2] - P[0])
        rows.append(v * P[2] - P[1])
    _, _, vt = np.linalg.svd(np.array(rows))
    X = vt[-1]
    return X[:3] / X[3]


def corner_tracks(dets, markers, frames, Ks, poses):
    tracks = {}
    for f in frames:
        ids, corners = dets.get(f, ([], []))
        P = projection(Ks[f], poses[f])
        for mid, quad in zip(ids, corners):
            if mid in markers:
                for c in range(4):
                    tracks.setdefault((mid, c), []).append((P, quad[c]))
    return tracks


MAX_CONFLICT_M = 0.15


def conflicting_markers(keys, tri, model, s, R, t) -> list[int]:
    """Markers whose triangulated corners lie far from the placed model: a second physical marker with the same
    id (or a misread id) mixes detections of two places. Their observations would drag the placement away."""
    res = np.linalg.norm(model @ R.T * s + t - tri, axis=1)
    ids = np.array([m for m, _ in keys])
    return sorted(int(m) for m in np.unique(ids) if np.mean(res[ids == m]) > MAX_CONFLICT_M)


def placement(dets, markers, frames, Ks, poses):
    """Robust rigid placement of the model from triangulated corners, with id conflicts left out."""
    tracks = corner_tracks(dets, markers, frames, Ks, poses)
    keys = [k for k, obs in tracks.items() if len(obs) >= 3]
    if len(keys) < 4:
        return None
    tri = np.array([triangulate(tracks[k]) for k in keys])
    model = np.array([markers[m][c] for m, c in keys])
    s, R, t, _ = robust_similarity(model, tri, scale=False)
    conflicts = conflicting_markers(keys, tri, model, s, R, t)
    if conflicts:
        keep = np.array([m not in conflicts for m, _ in keys])
        keys, tri, model = [k for k, x in zip(keys, keep) if x], tri[keep], model[keep]
        s, R, t, _ = robust_similarity(model, tri, scale=False)
    return s, R, t, tri, model, conflicts


def refined(obs, s, R, t, similarity, err):
    """The reprojection refinement, kept only when it lowers the median error."""
    s2, R2, t2 = refine_placement(obs, s, R, t, similarity)
    err2 = reprojection(obs, s2, R2, t2)
    if np.nanmedian(err2) <= np.nanmedian(err):
        return s2, R2, t2, err2
    return s, R, t, err


def evaluate(dets, markers, frames, Ks, poses, similarity: bool) -> dict:
    placed = placement(dets, markers, frames, Ks, poses)
    if placed is None:
        return {"frames_with_markers": 0, "note": "too few markers seen to evaluate"}
    s, R, t, tri, model, conflicts = placed
    obs = observations(dets, {m: c for m, c in markers.items() if m not in conflicts}, frames, Ks, poses)
    s, R, t, err = refined(obs, s, R, t, False, reprojection(obs, s, R, t))
    if similarity:  # start from the rigid solution: triangulated outliers can mislead a free-scale start
        s, R, t, err = refined(obs, s, R, t, True, err)
    ok = np.isfinite(err)
    per_frame = np.array([np.median(err[ok & (obs["frame"] == f)]) for f in np.unique(obs["frame"][ok])])
    tri_res = np.linalg.norm(model @ R.T * s + t - tri, axis=1)
    return {"frames_with_markers": int(len(per_frame)), "corners": int(ok.sum()),
            "frame_median_px_p50_p90": np.percentile(per_frame, [50, 90]).round(1).tolist(),
            "corner_px_p50_p90": np.percentile(err[ok], [50, 90]).round(1).tolist(),
            "triangulated_corner_mm_p50_p90": (np.percentile(tri_res, [50, 90]) * 1000).round(1).tolist(),
            "model_scale": round(float(s), 4), "conflicting_markers": conflicts,
            "model_to_world": similarity_matrix(s, R, t).tolist()}


def observations(dets, markers, frames, Ks, poses) -> dict:
    fr, P, X, uv = [], [], [], []
    for f in frames:
        ids, corners = dets.get(f, ([], []))
        Pf = projection(Ks[f], poses[f])
        for mid, quad in zip(ids, corners):
            if mid in markers:
                for c in range(4):
                    fr.append(f)
                    P.append(Pf)
                    X.append(markers[mid][c])
                    uv.append(quad[c])
    return {"frame": np.array(fr), "P": np.array(P), "X": np.array(X), "uv": np.array(uv)}


def reprojection(obs, s, R, t) -> np.ndarray:
    Xw = obs["X"] @ R.T * s + t
    x = np.einsum("nij,nj->ni", obs["P"], np.c_[Xw, np.ones(len(Xw))])
    err = np.linalg.norm(x[:, :2] / x[:, 2:] - obs["uv"], axis=1)
    return np.where(x[:, 2] > 0.1, err, np.nan)


def refine_placement(obs, s, R, t, similarity):
    """Model placement minimising the corner reprojection error (robust, all frames at once). Rotation
    and scale act about the observed markers' centroid, so scale and translation stay decoupled."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    c = obs["X"].mean(0)
    base = c @ R.T * s + t  # world position of the centroid under the start placement

    def unpack(p):
        ss = s * np.exp(p[6]) if similarity else s
        RR = Rotation.from_rotvec(p[:3]).as_matrix() @ R
        return ss, RR, base + p[3:6] - ss * (RR @ c)

    def residual(p):
        ss, RR, tt = unpack(p)
        Xw = obs["X"] @ RR.T * ss + tt
        x = np.einsum("nij,nj->ni", obs["P"], np.c_[Xw, np.ones(len(Xw))])
        z = np.maximum(x[:, 2:], 1e-3)
        return (x[:, :2] / z - obs["uv"]).ravel()

    p = least_squares(residual, np.zeros(7), loss="soft_l1", f_scale=5.0, max_nfev=300, x_scale="jac").x
    return unpack(p)


def undistort_detections(dets, Ks, k1, k2):
    """Detected corners moved to the pinhole image with each frame's K (same lens for every pose set)."""
    if k1 == 0 and k2 == 0:
        return dets
    out = {}
    for frame, (ids, corners) in dets.items():
        f, cx, cy = Ks[frame][0, 0], Ks[frame][0, 2], Ks[frame][1, 2]
        fixed = []
        for quad in corners:
            xd = (quad - [cx, cy]) / f
            x = xd.copy()
            for _ in range(8):
                r2 = (x ** 2).sum(1, keepdims=True)
                x = xd / (1 + k1 * r2 + k2 * r2 ** 2)
            fixed.append(x * f + [cx, cy])
        out[frame] = (ids, fixed)
    return out


def load_pose_set(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(c2w, K) per frame from a poses.json written by the pipeline."""
    with open(path, encoding="utf-8") as handle:
        frames = json.load(handle)["frames"]
    c2w = np.array([f["pose"] for f in frames]).reshape(-1, 4, 4).transpose(0, 2, 1)
    K = np.zeros((len(frames), 3, 3))
    for i, f in enumerate(frames):
        k = f["intrinsics"]
        K[i] = [[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]]
    return c2w, K


def run(package, images_dir: Path, poses_path: Path, model_json: Path, out: Path) -> dict:
    markers = load_marker_corners(model_json)
    images = sorted(images_dir.glob("f*.jpg"))
    dets = detect_all(images, out / "marker-detections.pkl")
    frames = sorted(dets)
    c2w, K = load_pose_set(poses_path)
    with open(poses_path, encoding="utf-8") as handle:
        dist = json.load(handle).get("distortion", {})
    dets = undistort_detections(dets, K, dist.get("k1", 0.0), dist.get("k2", 0.0))
    result = {
        "pipeline_rigid": evaluate(dets, markers, frames, K, c2w, similarity=False),
        "pipeline_similarity": evaluate(dets, markers, frames, K, c2w, similarity=True),
        "arkit_rigid": evaluate(dets, markers, frames, package.K, package.c2w, similarity=False),
        "arkit_similarity": evaluate(dets, markers, frames, package.K, package.c2w, similarity=True),
    }
    with open(out / "eval-markers.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    return result
