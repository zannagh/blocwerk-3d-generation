"""Bounded refinement of photo cameras against 3D-to-pixel matches, accepted only if it also holds on matches the fit
never saw.

Photos from one lens share f, k1, k2 and the principal point; each keeps its own small pose correction. Matches are
split into blocks of BLOCK px, alternately fitting and checking, so neighbouring patches do not vouch for each other.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .photo_camera import PhotoCamera

BLOCK = 480  # px
LENS_LIMIT = np.array((0.03, 0.03, 0.02, 40.0, 40.0))  # log f, k1, k2, cx px, cy px
POSE_LIMIT = np.array((0.02,) * 3 + (0.05,) * 3)  # rad, m
MIN_MATCHES = 60
GAIN, P90_SLACK = 0.9, 1.05  # the checked median must drop to GAIN of the old, the p90 must not grow


@dataclass
class Matches:
    cam: PhotoCamera
    points: np.ndarray  # world (n, 3)
    pixels: np.ndarray  # photo px (n, 2)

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


def fit(sets: list[Matches], use: list[np.ndarray]) -> list[PhotoCamera]:
    """Cameras fitted to the `use` matches of each set; the lens correction is common."""

    def residuals(p):
        out = []
        for i, (s, sel) in enumerate(zip(sets, use)):
            cam = apply(s.cam, p[:5], p[5 + 6 * i:11 + 6 * i])
            u, v, _, _ = cam.project(s.points[sel])
            out.append(np.clip(np.stack([u, v], 1) - s.pixels[sel], -200, 200).ravel())
        out.append(p / np.r_[LENS_LIMIT, np.tile(POSE_LIMIT, len(sets))] * 3)  # a weak pull to the old values
        return np.concatenate(out)

    limit = np.r_[LENS_LIMIT, np.tile(POSE_LIMIT, len(sets))]
    found = least_squares(residuals, np.zeros_like(limit), bounds=(-limit, limit), loss="soft_l1", f_scale=2.0,
                          x_scale=limit / 3).x
    return [apply(s.cam, found[:5], found[5 + 6 * i:11 + 6 * i]) for i, s in enumerate(sets)]


def summary(e) -> list:
    return np.percentile(e, [50, 90]).round(2).tolist() if len(e) else []


def refine(sets: list[Matches]) -> list[tuple[PhotoCamera, dict]]:
    """Per set the camera to use (refined, or the old one) and what the check said."""
    usable = [len(s.points) >= MIN_MATCHES for s in sets]
    good = [s for s, ok in zip(sets, usable) if ok]
    trial = iter(fit(good, [~s.check_half() for s in good]) if good else [])
    verdicts = []
    for s, ok in zip(sets, usable):
        if not ok:
            verdicts.append({"matches": len(s.points), "accepted": False, "why": "too few matches"})
            continue
        sel = s.check_half()
        old, new = errors(s.cam, s.points[sel], s.pixels[sel]), errors(next(trial), s.points[sel], s.pixels[sel])
        better = len(old) > 0 and np.median(new) < GAIN * np.median(old) and \
            np.percentile(new, 90) <= P90_SLACK * np.percentile(old, 90)
        verdicts.append({"matches": len(s.points), "accepted": bool(better), "checked_px_p50_p90_old": summary(old),
                         "checked_px_p50_p90_new": summary(new)})
    final = iter(fit(good, [np.ones(len(s.points), bool) for s in good]) if good else [])
    out = []
    for s, ok, verdict in zip(sets, usable, verdicts):
        refined = next(final) if ok else s.cam
        out.append((refined if verdict["accepted"] else s.cam, verdict))
    return out
