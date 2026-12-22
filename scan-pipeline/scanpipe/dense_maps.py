"""The depth and normal maps patch match leaves in a job: which are missing, empty or cut off.

A fusion over maps that are not all there gives a thinner cloud without a word, so `dense` checks them first;
`--resume-dense` drops the empty and cut-off ones and lets patch match redo just those.

COLMAP computes no maps for an image it finds no source images for, and its fusion passes over that image. Such an
image is not a missing one. Whether it is one is read from the sparse model COLMAP worked on, not from its log, so a
run that broke off cannot excuse its own gaps.
"""

import statistics
from pathlib import Path

import numpy as np

from .align import load_model

MAPS = ("depth_maps", "normal_maps")
SHORT = 0.5  # a map under this share of its kind's median size was cut off (all views have the same size)
MIN_ANGLE = 1.0  # degrees: patch_match_stereo's default min_triangulation_angle
ANGLE_PERCENTILE = 75  # of the angles of the points two images share, as COLMAP picks source images
LEFT_OUT = 0.02  # more images without source images than this share (one is always allowed): the model is broken


def problems(runner, mvs: str, images: list[str]) -> dict[str, str]:
    """{map path in the job: "missing" | "empty" | "truncated"} for the geometric map of every image."""
    found = {}
    for kind in MAPS:
        sizes = runner.sizes(f"{mvs}/stereo/{kind}")
        typical = statistics.median([s for s in sizes.values() if s > 0] or [0])
        for image in images:
            name = f"{image}.geometric.bin"
            size = sizes.get(name)
            reason = "missing" if size is None else "empty" if size == 0 else \
                "truncated" if size < SHORT * typical else None
            if reason:
                found[f"{mvs}/stereo/{kind}/{name}"] = reason
    return found


def drop_broken(runner, mvs: str, images: list[str]) -> int:
    """Deletes the empty and truncated maps (patch match skips maps that exist); returns how many."""
    broken = [path for path, reason in problems(runner, mvs, images).items() if reason != "missing"]
    if broken:
        runner.remove(*broken)
    return len(broken)


def without_sources(sparse: Path, images: list[str]) -> list[str]:
    """Those of `images` that COLMAP leaves out of patch match: no other image of the model shares points with them
    under a wide enough angle. An image that is not in the model is not among them."""
    rec = load_model(sparse)
    known = {image.name: image for image in rec.images.values() if image.has_pose}
    centres = {image.image_id: image.projection_center() for image in known.values()}
    return [name for name in images if name in known and not has_source(rec, known[name], centres)]


def has_source(rec, image, centres: dict[int, np.ndarray]) -> bool:
    rays = {}  # other image -> the rays (from here, from there) to every point both see
    for point2d in image.points2D:
        if not point2d.has_point3D():
            continue
        point = rec.points3D[point2d.point3D_id]
        for seen in point.track.elements:
            if seen.image_id != image.image_id and seen.image_id in centres:
                rays.setdefault(seen.image_id, []).append(
                    (point.xyz - centres[image.image_id], point.xyz - centres[seen.image_id]))
    return any(np.percentile(angles(np.array(pairs)), ANGLE_PERCENTILE) >= MIN_ANGLE for pairs in rays.values())


def angles(pairs: np.ndarray) -> np.ndarray:
    """Degrees between the two rays of each pair (n x 2 x 3), at most 90: an obtuse angle counts as its supplement."""
    here, there = pairs[:, 0], pairs[:, 1]
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(here, there), axis=1), np.abs(np.sum(here * there, axis=1))))


def require_whole(runner, mvs: str, images: list[str], sparse: Path):
    """Stops before the fusion unless every image has its maps. Only an image with neither map may do without, when
    the model in `sparse` gives it no source images, and only a few of those."""
    found = problems(runner, mvs, images)
    paths = {image: [f"{mvs}/stereo/{kind}/{image}.geometric.bin" for kind in MAPS] for image in images}
    unmapped = [image for image in images if all(found.get(path) == "missing" for path in paths[image])]
    left_out = without_sources(sparse, unmapped) if unmapped else []
    if len(left_out) > max(1, int(LEFT_OUT * len(images))):
        raise SystemExit(f"[dense] {len(left_out)} of {len(images)} images have no source images in the sparse model "
                         f"(first: {left_out[0]}): too many for a sound model; not fusing.")
    if left_out:
        print(f"[dense] fusing without {', '.join(left_out)}: no source images in the sparse model", flush=True)
    for image in left_out:
        for path in paths[image]:
            del found[path]
    if found:
        path, reason = next(iter(found.items()))
        raise SystemExit(f"[dense] {len(found)} of {2 * len(images)} depth/normal maps are missing, empty or cut off "
                         f"(first: {path}, {reason}); not fusing. Run again with --resume-dense --keep-remote to "
                         f"redo just those, or without --resume-dense for a clean run.")
