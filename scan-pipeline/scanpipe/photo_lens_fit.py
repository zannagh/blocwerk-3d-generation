"""Bounded refinement of photo cameras against 3D-to-pixel matches, accepted only if it also holds on matches the fit
never saw.

Each photo gets its own small correction of f, k1, k2, the principal point and the pose: registrations start from
different lens errors, so one shared correction cannot serve them. Matches are split into blocks of BLOCK px,
alternately fitting and checking, so neighbouring patches do not vouch for each other.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .photo_camera import PhotoCamera

BLOCK = 480  # px
LENS_LIMIT = np.array((0.03, 0.03, 0.02, 40.0, 40.0))  # log f, k1, k2, cx px, cy px
POSE_LIMIT = np.array((0.02,) * 3 + (0.05,) * 3)  # rad, m
MIN_MATCHES, MIN_HALF = 60, 30  # in all, and in each half
SPREAD = (0.6, 0.4)  # of the frame's width and height each half's matches must span: a lens is judged at the edges
GAIN, P90_SLACK = 0.9, 1.05  # the checked median must drop to GAIN of the old, the p90 may grow by 5 % at most
FACE_MATCHES = 10  # a wall face with this many matches is judged on its own
FACE_WORSE, FACE_SLACK = 1.15, 0.3  # its median may grow to this factor of the old plus this many px
AT_LIMIT = 0.97  # a correction this close to a bound is no solution


@dataclass
class Matches:
    cam: PhotoCamera
    points: np.ndarray  # world (n, 3)
    pixels: np.ndarray  # photo px (n, 2)
    faces: np.ndarray | None = None  # wall face per match
    registered: PhotoCamera | None = None  # the camera the bounds are about; `cam` when None

    def check_half(self) -> np.ndarray:
        block = np.floor(self.pixels / BLOCK).astype(int)
        return (block[:, 0] + block[:, 1]) % 2 == 1


def apply(cam: PhotoCamera, lens, pose) -> PhotoCamera:
    turn = Rotation.from_rotvec(pose[:3]).as_matrix()
    return PhotoCamera(turn @ cam.R, turn @ cam.t + pose[3:], cam.f * float(np.exp(lens[0])), cam.cx + lens[3],
                       cam.cy + lens[4], cam.k1 + lens[1], cam.k2 + lens[2], cam.width, cam.height)


def errors(cam: PhotoCamera, points, pixels) -> np.ndarray:
    u, v, _, _ = cam.project(points)
    return np.hypot(u - pixels[:, 0], v - pixels[:, 1])


def fit(s: Matches, use: np.ndarray) -> PhotoCamera:
    """The camera fitted to the `use` matches."""
    limit = np.r_[LENS_LIMIT, POSE_LIMIT]

    def residuals(p):
        u, v, _, _ = apply(s.cam, p[:5], p[5:]).project(s.points[use])
        off = np.clip(np.stack([u, v], 1) - s.pixels[use], -200, 200).ravel()
        return np.r_[off, p / limit * 3]  # with a weak pull to the old values

    found = least_squares(residuals, np.zeros_like(limit), bounds=(-limit, limit), loss="soft_l1", f_scale=2.0,
                          x_scale=limit / 3).x
    return apply(s.cam, found[:5], found[5:])


def at_limit(cam: PhotoCamera, base: PhotoCamera) -> bool:
    """Whether the lens moved to (or past) a bound, counted from the registered camera, over all rounds."""
    moved = np.array((np.log(cam.f / base.f), cam.k1 - base.k1, cam.k2 - base.k2, cam.cx - base.cx, cam.cy - base.cy))
    return bool((np.abs(moved) >= AT_LIMIT * LENS_LIMIT).any())


def summary(e) -> list:
    return np.percentile(e, [50, 90]).round(2).tolist() if len(e) else []


def too_thin(s: Matches) -> str | None:
    """Why the matches cannot judge a lens, or None."""
    check = s.check_half()
    if len(s.points) < MIN_MATCHES or min(check.sum(), (~check).sum()) < MIN_HALF:
        return "too few matches"
    for half in (check, ~check):
        low, high = np.percentile(s.pixels[half], [2, 98], axis=0)
        if ((high - low) < np.array((SPREAD[0] * s.cam.width, SPREAD[1] * s.cam.height))).any():
            return "matches cover too little of the frame"
    return None


def worse_faces(s: Matches, old: np.ndarray, new: np.ndarray, check: np.ndarray) -> list:
    """Wall faces that the new camera makes clearly worse, judged on their unused matches where there are enough."""
    out = []
    for face in np.unique(s.faces) if s.faces is not None else []:
        on = s.faces == face
        if on.sum() < FACE_MATCHES:
            continue
        judged = on & check if (on & check).sum() >= FACE_MATCHES // 2 else on
        if np.median(new[judged]) > FACE_WORSE * np.median(old[judged]) + FACE_SLACK:
            out.append(face.item())
    return out


def judge(s: Matches) -> tuple[PhotoCamera, dict]:
    """The camera to use (refined, or the old one) and what the check said."""
    why = too_thin(s)
    if why:
        return s.cam, {"matches": len(s.points), "accepted": False, "why": why}
    check = s.check_half()
    old = errors(s.cam, s.points, s.pixels)
    trial = fit(s, ~check)
    new = errors(trial, s.points, s.pixels)
    verdict = {"matches": len(s.points), "checked_px_p50_p90_old": summary(old[check]),
               "checked_px_p50_p90_new": summary(new[check])}
    better = np.median(new[check]) < GAIN * np.median(old[check]) \
        and np.percentile(new[check], 90) <= P90_SLACK * np.percentile(old[check], 90)
    final = fit(s, np.ones(len(s.points), bool)) if better else s.cam
    if not better:
        why = "not better on the unused matches"
    elif worse_faces(s, old, new, check) or worse_faces(s, old, errors(final, s.points, s.pixels), check):
        why = "a wall face gets worse: " + ", ".join(
            str(f) for f in sorted(set(worse_faces(s, old, new, check) + worse_faces(s, old, errors(final, s.points, s.pixels), check))))
    elif at_limit(final, s.registered or s.cam):
        why = "the correction is at its bound"
    verdict.update({"accepted": why is None, **({"why": why} if why else {})})
    return (final if why is None else s.cam), verdict


def refine(sets: list[Matches]) -> list[tuple[PhotoCamera, dict]]:
    return [judge(s) for s in sets]
