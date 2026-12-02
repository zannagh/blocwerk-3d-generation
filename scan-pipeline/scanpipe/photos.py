"""Stage `photos` (optional, --photos): still photos of the wall as extra input of a wall update.

Per photo: register it into the scan's world (photos_register.py), check the pose against the markers
(evaluation only), and render the textured surface from the photo's own camera at the photo's
resolution and focal length, raw and recoloured by the photos (photos_colour.py), next to the photo.
Writes photos/photos.json (cameras in the scan world, OpenCV axes, x_cam = R X + t, metres),
photos/<name>.jpg (the photo, orientation applied), <name>-photo.jpg (undistorted to the render's
pinhole camera), <name>-render.jpg, <name>-render-colour.jpg and <name>-compare.jpg. The panels stage
then takes colour from the photos and adds one level "photo view" panel per photo.
"""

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
from .photos_colour import match_to_photos
from .photos_io import list_photos, load_photo
from .photos_register import register
from .photos_render import PhotoLayer, photo_grid, sample_layers, side_by_side, undistorted


def load_registered(out: Path, scene) -> list[PhotoLayer]:
    """The registered photos of an earlier photos stage as texture layers (empty when there are none)."""
    path = out / "photos" / "photos.json"
    if not path.exists():
        return []
    doc = json.loads(path.read_text())
    layers = []
    for name, entry in doc["photos"].items():
        image = cv2.imread(str(out / "photos" / f"{name}.jpg"))
        layers.append(PhotoLayer(PhotoCamera.from_json(entry["camera"]), image, scene))
    return layers


def compare(out: Path, name: str, cam: PhotoCamera, image, views, depth, caches, layers) -> dict:
    d = out / "photos"
    grid = photo_grid(cam, depth.scene)
    start = time.time()
    render = render_camera(grid, views, depth, *caches)
    seconds = time.time() - start
    photo, weight = sample_layers(layers, grid)
    coloured, colour_stats = match_to_photos(render, photo, weight)
    und = undistorted(image, cam)
    cv2.imwrite(str(d / f"{name}-photo.jpg"), und, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(d / f"{name}-render.jpg"), render, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(d / f"{name}-render-colour.jpg"), coloured, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(d / f"{name}-compare.jpg"), side_by_side(und, render, ("photo", "render (keyframes)")))
    cv2.imwrite(str(d / f"{name}-compare-colour.jpg"),
                side_by_side(und, coloured, ("photo", "render, colour from photos")))
    seen = render.sum(-1) > 0
    return {"render_s": round(seconds), "render_covered": round(float(seen.mean()), 3),
            "colour": colour_stats}


def run(package, out: Path, photo_paths: list[Path], wall_model: Path | None, ground_truth: Path | None) -> dict:
    d = out / "photos"
    d.mkdir(exist_ok=True)
    views = load_views(package, out)
    mesh = o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply"))
    depth = DepthRenders(views, mesh)
    caches = (ImageCache(views, 24), ImageCache(views, 2000, reduce=8))
    doc, photos = {"version": 1, "frame": "scan world (poses.json), metres; OpenCV camera, x_cam = R X + t",
                   "photos": {}}, []
    for path in list_photos(photo_paths):
        photo = load_photo(path)
        start = time.time()
        cam, stats = register(photo, views, depth.scene)
        stats["register_s"] = round(time.time() - start)
        stats["exif"] = photo.exposure
        model = ground_truth / "model.json" if ground_truth else wall_model
        stats["markers"] = photo_markers.run(cam, photo.image, out, model)
        cv2.imwrite(str(d / f"{photo.name}.jpg"), photo.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        doc["photos"][photo.name] = {"file": path.name, "camera": cam.to_json(), "stats": stats}
        photos.append((photo, cam))
    layers = [PhotoLayer(cam, photo.image, depth.scene) for photo, cam in photos]
    for photo, cam in photos:
        doc["photos"][photo.name]["stats"]["compare"] = compare(out, photo.name, cam, photo.image, views, depth,
                                                                caches, layers)
    (d / "photos.json").write_text(json.dumps(doc, indent=1))
    return {name: {k: v for k, v in e["stats"].items() if k != "keyframes_used"} for name, e in doc["photos"].items()}


def colour_panel(render: np.ndarray, grid, layers: list[PhotoLayer]):
    """A panel render recoloured by the photos (unchanged when no photo is registered)."""
    if not layers:
        return render, None
    photo, weight = sample_layers(layers, grid)
    return match_to_photos(render, photo, weight)
