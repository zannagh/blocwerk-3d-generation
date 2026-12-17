"""Stage `photos` (optional, --photos): still photos of the wall as extra input of a wall update.

Per photo: register it into the scan's world (photos_register.py), check the pose against the markers
(evaluation only), and render the textured surface from the photo's own camera at the photo's
resolution and focal length, raw and recoloured by the photos (photos_colour.py), next to the photo.
Writes photos/photos.json (cameras in the scan world, OpenCV axes, x_cam = R X + t, metres),
photos/<name>.jpg (the photo, orientation applied, with its camera and lens EXIF tags), <name>-photo.jpg
(undistorted to the render's pinhole camera), <name>-render.jpg, <name>-render-colour.jpg and <name>-compare.jpg.
The panels stage then takes colour from the photos and adds one level "photo view" panel per photo.
"""

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from .evaluation import photo_markers
from .ortho_views import DepthRenders, ImageCache, load_views
from .panels import render_camera
from .photo_camera import PhotoCamera
from .photos_colour import apply_tone, harmonise, match_to_photos
from .photos_io import list_photos, load_photo, unique_stems, write_jpeg
from .photos_register import register
from .photos_render import PhotoLayer, photo_grid, sample_layers, side_by_side, undistorted


def load_registered(out: Path, scene) -> list[PhotoLayer]:
    """The registered photos of an earlier photos stage as texture layers (empty when there are none)."""
    path = out / "photos" / "photos.json"
    if not path.exists():
        return []
    doc = json.loads(path.read_text(encoding="utf-8"))
    layers = []
    for name, entry in doc["photos"].items():
        image = harmonised(cv2.imread(str(out / "photos" / f"{name}.jpg")), entry.get("harmonise"))
        layers.append(PhotoLayer(PhotoCamera.from_json(entry["camera"]), image, scene))
    return layers


def harmonised(image: np.ndarray, h: dict | None) -> np.ndarray:
    if not h or "luma_curve" not in h:  # the reference photo (or none registered)
        return image
    return apply_tone(image, np.array(h["luma_curve"]), np.array(h["gains_bgr"], np.float32))


def harmonise_all(photos, scene) -> dict[str, dict]:
    """The photo with the most inliers is the reference; every other photo gets a luma curve and colour
    gains that bring it to the reference's exposure and balance (iPhone exposure differs per shot)."""
    ref_photo, ref_cam = max(photos, key=lambda item: item[2]["inliers"])[:2]
    ref = PhotoLayer(ref_cam, ref_photo.image, scene)
    grid = photo_grid(ref_cam, scene, 0.25)
    view = undistorted(ref_photo.image, ref_cam, 0.25)
    out = {}
    for photo, cam, _ in photos:
        if photo is ref_photo:
            out[photo.name] = {"reference": True}
            continue
        curve, gains = harmonise(ref, PhotoLayer(cam, photo.image, scene), grid, view, sample_layers)
        out[photo.name] = {"reference_photo": ref_photo.name, "luma_curve": curve.round(2).tolist(),
                           "gains_bgr": gains.round(4).tolist()}
    return out


def render_key(cam: PhotoCamera) -> str:
    """Identifies a photo's render by its registered pose and intrinsics."""
    return hashlib.sha1(json.dumps(cam.to_json(), sort_keys=True).encode()).hexdigest()[:16]


def keyframe_render(out: Path, name: str, cam: PhotoCamera, grid, views, depth, caches) -> tuple[np.ndarray, float]:
    """The keyframe render at the photo's camera; an existing one is reused when it is newer than the mesh
    and was rendered for the same registered pose and intrinsics."""
    path, key_path = out / "photos" / f"{name}-render.jpg", out / "photos" / f"{name}-render.key"
    key = render_key(cam)
    if (path.exists() and path.stat().st_mtime > (out / "surface" / "mesh.ply").stat().st_mtime
            and key_path.exists() and key_path.read_text(encoding="utf-8") == key):
        render = cv2.imread(str(path))
        render[render.sum(-1) < 6] = 0  # JPEG noise in the unseen black
        return render, 0.0
    start = time.time()
    render = render_camera(grid, views, depth, *caches)
    key_path.unlink(missing_ok=True)  # written by write_compare once the new render is on disk
    return render, time.time() - start


def compare(out: Path, name: str, cam: PhotoCamera, image, views, depth, caches, layers, label="photo") -> dict:
    """Keyframe render at the photo's camera, recoloured by the photos, next to the photo."""
    grid = photo_grid(cam, depth.scene)
    render, seconds = keyframe_render(out, name, cam, grid, views, depth, caches)
    photo, weight = sample_layers(layers, grid)
    coloured, colour_stats = match_to_photos(render, photo, weight)
    und = undistorted(image, cam)  # the photo as harmonised to the reference photo's exposure
    write_compare(out / "photos", name, und, render, coloured, seconds > 0, label, render_key(cam))
    seen = render.sum(-1) > 0
    return {"render_s": round(seconds), "render_covered": round(float(seen.mean()), 3),
            "colour": colour_stats}


def register_one(path: Path, views, scene, out: Path, ground_truth: Path | None):
    """(photo, camera, stats), or (None, None, the reason) for a photo that cannot be read or registered:
    an optional input is reported and skipped, never aborts the stage."""
    try:
        photo = load_photo(path)
        start = time.time()
        cam, stats = register(photo, views, scene)
    except Exception as error:  # undecodable file, or RuntimeError: no registration
        return None, None, f"{type(error).__name__}: {error}"
    stats["register_s"] = round(time.time() - start)
    stats["exif"] = photo.exposure
    if ground_truth:  # evaluation only
        stats["markers"] = photo_markers.run(cam, photo.image, out, ground_truth / "model.json")
    return photo, cam, stats


def run(package, out: Path, photo_paths: list[Path], ground_truth: Path | None) -> dict:
    d = out / "photos"
    d.mkdir(exist_ok=True)
    files = list_photos(photo_paths)
    unique_stems(files)
    views = load_views(package, out)
    mesh = o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply"))
    depth = DepthRenders(views, mesh)
    caches = (ImageCache(views, 24), ImageCache(views, 2000, reduce=8))
    doc, photos = {"version": 1, "frame": "scan world (poses.json), metres; OpenCV camera, x_cam = R X + t",
                   "photos": {}}, []
    for path in files:
        photo, cam, stats = register_one(path, views, depth.scene, out, ground_truth)
        if photo is None:
            doc["failed"] = {**doc.get("failed", {}), path.stem: stats}
            continue
        write_jpeg(d / f"{photo.name}.jpg", photo)
        doc["photos"][photo.name] = {"file": path.name, "camera": cam.to_json(), "stats": stats}
        photos.append((photo, cam, stats))
    if not photos:
        (d / "photos.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        return {"registered": 0, "failed": doc.get("failed", {})}
    for name, h in harmonise_all(photos, depth.scene).items():
        doc["photos"][name]["harmonise"] = h
    layers = [PhotoLayer(cam, harmonised(photo.image, doc["photos"][photo.name]["harmonise"]), depth.scene)
              for photo, cam, _ in photos]
    for photo, cam, _ in photos:
        h = doc["photos"][photo.name]["harmonise"]
        label = "photo" if h.get("reference") else f"photo, at {h['reference_photo']}'s exposure"
        doc["photos"][photo.name]["stats"]["compare"] = compare(out, photo.name, cam, harmonised(photo.image, h),
                                                                views, depth, caches, layers, label)
    (d / "photos.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    result = {name: {k: v for k, v in e["stats"].items() if k != "keyframes_used"} for name, e in doc["photos"].items()}
    return {**result, "failed": doc.get("failed", {})} if "failed" in doc else result


def write_compare(d: Path, name: str, und, render, coloured, new_render: bool, label: str, key: str):
    cv2.imwrite(str(d / f"{name}-photo.jpg"), und, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if new_render:  # a reused render stays as it was (no second JPEG pass)
        cv2.imwrite(str(d / f"{name}-render.jpg"), render, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (d / f"{name}-render.key").write_text(key, encoding="utf-8")
    cv2.imwrite(str(d / f"{name}-render-colour.jpg"), coloured, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(d / f"{name}-compare.jpg"), side_by_side(und, render, (label, "render (keyframes)")))
    cv2.imwrite(str(d / f"{name}-compare-colour.jpg"),
                side_by_side(und, coloured, (label, "render, colour from photos")))


def colour_panel(render: np.ndarray, grid, layers: list[PhotoLayer]):
    """A panel render recoloured by the photos (unchanged when no photo is registered)."""
    if not layers:
        return render, None
    photo, weight = sample_layers(layers, grid)
    return match_to_photos(render, photo, weight)
