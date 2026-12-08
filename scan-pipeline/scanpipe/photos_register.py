"""Registers a still photo into the scan's world by localising it against the keyframes and the mesh.

1. Retrieval: SIFT matches between the photo and every n-th keyframe (quarter resolution), scored by
   fundamental-matrix inliers; the best keyframes are kept.
2. 2D-3D: those keyframes are matched again at half resolution; each keyframe feature's ray (keyframe
   pose and lens) hits the dense mesh, which gives the 3D point for the photo feature.
3. Pose: PnP with RANSAC at several starting focal lengths (the EXIF one first; the most inliers win, a near tie
   goes to the EXIF one or the middle of the tied starts), then a robust refinement of pose, focal length and
   radial k1, k2 on the inliers. Nothing about the markers is used.

The only random draw is the sample the starts are compared on, from `seed`: a run repeats exactly. OpenCV's
RANSAC (solvePnPRansac, USAC) seeds its own generator on every call, so OpenCV's global RNG plays no part.
"""

import cv2
import numpy as np
import open3d as o3d
from scipy.optimize import least_squares

from .photo_camera import PhotoCamera
from .photos_io import Photo

RETRIEVAL_KEYFRAMES = 320
TOP_KEYFRAMES = 12
RATIO = 0.8
PNP_PX = 8.0
MIN_SPREAD = 0.01
START_F35 = tuple(round(12.0 * 1.15 ** k, 1) for k in range(18))  # 35 mm equivalent, 12 to 129 mm
EXIF_MARGIN = 1.1  # the EXIF focal length counts as if it had this many times its inliers
SEARCH_MATCHES = 4000  # correspondences the starting focal lengths are compared on
TIE_SHARE, TIE_INLIERS = 0.02, 3  # starts within max(2 % of the most inliers, 3 inliers) of the most are a tie
PNP_ITERATIONS = 20000  # RANSAC iterations for the chosen start
SEARCH_ITERATIONS = 5000  # per start while comparing: a far-off focal length keeps few inliers and used them all


def sift(grey: np.ndarray, n: int):
    kp, desc = cv2.SIFT_create(nfeatures=n).detectAndCompute(grey, None)
    pts = np.array([k.pt for k in kp], np.float32).reshape(-1, 2)
    return pts, desc


def ratio_matches(da, db) -> np.ndarray:
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return np.zeros((0, 2), int)
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = sorted(((m.distance, m.queryIdx, m.trainIdx) for m, n in (p for p in knn if len(p) == 2)
                   if m.distance < RATIO * n.distance))
    seen, out = set(), []
    for _, q, t in good:  # one-to-one: a feature that many photo features hit is kept once (best)
        if t not in seen:
            seen.add(t)
            out.append((q, t))
    return np.array(out, int).reshape(-1, 2)


def spread(pts: np.ndarray) -> float:
    """Area of the points' convex hull over the area of the box from the image origin to the points'
    maximum x and y (0 for fewer than 3 points or points on a line)."""
    if len(pts) < 3:
        return 0.0
    hull = cv2.convexHull(pts.astype(np.float32))
    span = np.ptp(pts, 0).prod()
    return float(cv2.contourArea(hull)) / max(float((pts.max(0)).prod()), 1.0) if span > 0 else 0.0


def verified(pa, pb, matches, px: float) -> np.ndarray:
    """Matches consistent with one fundamental matrix."""
    if len(matches) < 12:
        return matches[:0]
    _, mask = cv2.findFundamentalMat(pa[matches[:, 0]], pb[matches[:, 1]], cv2.USAC_MAGSAC, px, 0.999, 10000)
    if mask is None:
        return matches[:0]
    good = matches[mask.ravel() > 0]
    # matches piled onto one spot fit any fundamental matrix: demand they cover part of both images
    if spread(pa[good[:, 0]]) < MIN_SPREAD or spread(pb[good[:, 1]]) < MIN_SPREAD:
        return matches[:0]
    return good


def retrieve(photo_feats, views) -> list[tuple[int, int]]:
    """(view index, verified matches) of the best keyframes, best first."""
    step = max(1, len(views.frames) // RETRIEVAL_KEYFRAMES)
    scores = []
    for j in range(0, len(views.frames), step):
        grey = cv2.imread(str(views.images[j]), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        pk, dk = sift(grey, 3000)
        m = ratio_matches(photo_feats[1], dk)
        scores.append((j, len(verified(photo_feats[0], pk, m, 3.0))))
    scores.sort(key=lambda s: -s[1])
    best = [j for j, n in scores[:TOP_KEYFRAMES // 2] if n >= 15]
    # the neighbours of the best sampled keyframes see the same area at full density
    near = sorted({min(max(j + d, 0), len(views.frames) - 1) for j in best for d in (-step // 2, 0, step // 2)})
    return [(j, n) for j, n in scores if j in best] + [(j, 0) for j in near if j not in best]


def keyframe_points(views, scene, j: int, uv: np.ndarray) -> np.ndarray:
    """World points where keyframe j's pixels (distorted, full video resolution) meet the mesh."""
    K, c2w = views.K[j], views.c2w[j]
    xd, yd = (uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]
    x, y = xd.copy(), yd.copy()
    for _ in range(8):
        r2 = x * x + y * y
        g = 1 + views.k1 * r2 + views.k2 * r2 * r2
        x, y = xd / g, yd / g
    d = np.stack([x, -y, -np.ones_like(x)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    dw = d @ c2w[:3, :3].T
    rays = np.c_[np.broadcast_to(c2w[:3, 3], dw.shape), dw].astype(np.float32)
    t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    return np.where(np.isfinite(t)[:, None], c2w[:3, 3] + t[:, None] * dw, np.nan)


def correspondences(photo_feats, views, scene, picks) -> tuple[np.ndarray, np.ndarray, list]:
    """Photo pixels and mesh points from the picked keyframes (half resolution matching)."""
    uv_all, X_all, used = [], [], []
    for j, _ in picks:
        grey = cv2.imread(str(views.images[j]), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        pk, dk = sift(grey, 8000)
        m = verified(photo_feats[0], pk, ratio_matches(photo_feats[1], dk), 4.0)
        if len(m) < 12:
            continue
        X = keyframe_points(views, scene, j, pk[m[:, 1]] * 2.0)
        ok = np.isfinite(X).all(1)
        uv_all.append(photo_feats[0][m[ok, 0]])
        X_all.append(X[ok])
        used.append({"frame": int(views.frames[j]), "matches": int(ok.sum())})
    if not uv_all:
        return np.zeros((0, 2)), np.zeros((0, 3)), used
    return np.concatenate(uv_all).astype(np.float64), np.concatenate(X_all), used


def refine(cam: PhotoCamera, uv: np.ndarray, X: np.ndarray, lens: bool = True) -> PhotoCamera:
    p0 = cam.params()

    def residual(p):
        full = p if lens else np.r_[p, p0[6:]]
        u, v, _, _ = cam.with_params(full).project(X)
        return np.c_[u - uv[:, 0], v - uv[:, 1]].ravel()

    start = p0 if lens else p0[:6]
    p = least_squares(residual, start, loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=200).x
    return cam.with_params(p if lens else np.r_[p, p0[6:]])


def reprojection(cam: PhotoCamera, uv: np.ndarray, X: np.ndarray) -> np.ndarray:
    u, v, _, _ = cam.project(X)
    return np.hypot(u - uv[:, 0], v - uv[:, 1])


def pose_at(size: tuple[int, int], f0: float, uv: np.ndarray, X: np.ndarray, iterations: int = PNP_ITERATIONS):
    """(camera with focal length f0 and no distortion, inliers), or None when PnP finds no pose."""
    w, h = size
    K = np.array([[f0, 0, w / 2], [0, f0, h / 2], [0, 0, 1]])
    ok, rvec, tvec, inl = cv2.solvePnPRansac(X, uv, K, None, iterationsCount=iterations, reprojectionError=PNP_PX,
                                             confidence=0.9999, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or inl is None or len(inl) < 20:
        return None
    cam = PhotoCamera(cv2.Rodrigues(rvec)[0], tvec.ravel(), f0, w / 2, h / 2, 0.0, 0.0, w, h)
    cam = refine(cam, uv[inl.ravel()], X[inl.ravel()], lens=False)
    return cam, np.nonzero(reprojection(cam, uv, X) < PNP_PX)[0]


def tied_starts(scored: list[tuple[float, str, float]]) -> list[bool]:
    """Per start (sorted by f35): within max(TIE_SHARE of the most inliers, TIE_INLIERS) of the most."""
    best = max(n for _, _, n in scored)
    return [best - n <= max(TIE_SHARE * best, TIE_INLIERS) for _, _, n in scored]


def pick_start(scored: list[tuple[float, str, float]]) -> tuple[float, str, list[float]]:
    """(f35, source, every tied f35) from (f35, source, weighted inliers) per start, 0 inliers where PnP failed.
    On a wall seen nearly straight on, focal length and distance trade off and many starts keep about as many
    inliers, so near ties (tied_starts) are not settled by which was tried first (that was the shortest). A tie goes
    to the EXIF start if it is among them. With the EXIF start's weight of EXIF_MARGIN, a search start then needs
    about 1.1 / 0.98 = 12 % more inliers than the EXIF one to win. Otherwise the tie goes to the middle of the tied
    starts (the longer of the two middle ones for an even count). When the tied starts are not neighbours by focal
    length, the longest run of neighbours counts (on equal length the one with the most inliers); the returned list
    still names every tied start."""
    ranked = sorted(scored, key=lambda s: s[0])
    tied = tied_starts(ranked)
    exif = [s for s, t in zip(ranked, tied) if t and s[1] == "exif"]
    runs, run = [], []
    for s, t in zip(ranked, tied):
        if t:
            run.append(s)
        elif run:
            runs.append(run)
            run = []
    runs += [run] if run else []
    longest = max(runs, key=lambda r: (len(r), max(n for _, _, n in r)))
    f35, source, _ = exif[0] if exif else longest[len(longest) // 2]
    return f35, source, [round(s[0], 1) for s, t in zip(ranked, tied) if t]


def search_starts(photo: Photo, uv: np.ndarray, X: np.ndarray, seed: int) -> list[tuple[float, str, float]]:
    """(f35, source, weighted inliers) per starting focal length, compared on a sample of SEARCH_MATCHES drawn
    with `seed`; 0 where PnP found no pose."""
    tried = [(photo.f35, "exif")] if photo.f35 else []
    tried += [(f35, "search") for f35 in START_F35]
    pick = np.random.default_rng(seed).permutation(len(uv))[:SEARCH_MATCHES]
    scored = []
    for f35, source in tried:
        found = pose_at(photo.size, photo.focal_px(f35), uv[pick], X[pick], SEARCH_ITERATIONS)
        n = len(found[1]) * (EXIF_MARGIN if source == "exif" else 1.0) if found else 0.0
        scored.append((f35, source, n))
    return scored


def start_pose(photo: Photo, uv: np.ndarray, X: np.ndarray, seed: int = 0):
    """(camera, inliers, where its focal length came from, tied f35). A photo's EXIF lens can be missing (a
    re-encoded JPEG) or wrong for the pixels (a cropped photo), and a wrong focal length is not a small error: PnP
    then moves the camera along its axis to make up for it. So every focal length of START_F35 is tried, the EXIF
    one first, and pick_start chooses; the EXIF one counts EXIF_MARGIN times its inliers."""
    scored = search_starts(photo, uv, X, seed)
    if not any(n for _, _, n in scored):
        raise RuntimeError(f"{photo.name}: PnP failed at every starting focal length")
    f35, source, tied = pick_start(scored)
    found = pose_at(photo.size, photo.focal_px(f35), uv, X)
    if found is None:
        raise RuntimeError(f"{photo.name}: PnP failed at the chosen starting focal length {f35} mm")
    return (*found, source, tied)


def solve_pose(photo: Photo, uv: np.ndarray, X: np.ndarray,
               seed: int = 0) -> tuple[PhotoCamera, np.ndarray, str, list[float]]:
    """(camera, inliers, source of the starting focal length, tied f35): pose first, then the lens."""
    cam, inliers, source, tied = start_pose(photo, uv, X, seed)
    f0 = cam.f
    for _ in range(3):  # the lens is refined only while it keeps (or gains) inliers
        trial = refine(cam, uv[inliers], X[inliers])
        kept = np.nonzero(reprojection(trial, uv, X) < PNP_PX)[0]
        if len(kept) < len(inliers) or abs(np.log(trial.f / f0)) > 0.25:
            break
        cam, inliers = trial, kept
    return cam, inliers, source, tied


def register(photo: Photo, views, scene, seed: int = 0) -> tuple[PhotoCamera, dict]:
    grey = cv2.cvtColor(photo.image, cv2.COLOR_BGR2GRAY)
    feats = sift(grey, 24000)
    picks = retrieve(feats, views)
    uv, X, used = correspondences(feats, views, scene, picks)
    if len(uv) < 30:
        raise RuntimeError(f"{photo.name}: only {len(uv)} photo-mesh correspondences")
    cam, inliers, source, tied = solve_pose(photo, uv, X, seed)
    err = reprojection(cam, uv[inliers], X[inliers])
    stats = {"features": int(len(feats[0])), "keyframes_used": used, "correspondences": int(len(uv)),
             "inliers": int(len(inliers)), "reprojection_px_p50_p90": np.percentile(err, [50, 90]).round(2).tolist(),
             "f_px": round(cam.f, 1), "f_exif_px": round(photo.focal_px(), 1) if photo.f35 else None,
             "f_start": source, "f_start_tied_f35": tied, "k1_k2": [round(cam.k1, 4), round(cam.k2, 4)],
             "centre": cam.centre.round(3).tolist()}
    return cam, stats
