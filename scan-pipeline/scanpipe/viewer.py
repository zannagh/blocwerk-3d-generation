"""Stage `viewer` (after `report`, needs --photos and --wall-model): what the app's zoom and magnifier load, in
viewer/: per panel photo its camera in wall-model millimetres and tiles of the scan rendered from that camera, and
the web mesh cut into pieces. viewer/viewer.json is written last; without it the stage is not finished.

The first photo given is the panel at col 0; the others get columns left and right of it by where they were taken.
photos/<name>.jpg is the exact image the camera and tiles belong to (its SHA-256 is listed).
"""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from . import facets as facet_model, viewer_fit, viewer_mesh, viewer_render, viewer_tiles
from .ortho_views import ImageCache, open_scene
from .photo_camera import PhotoCamera

FADE = [1.5, 3.0]


def model_camera(cam: PhotoCamera, M: np.ndarray) -> dict:
    """The camera for wall-model millimetres, pixel (0, 0) at the image's top left corner."""
    A, b = M[:3, :3], M[:3, 3]
    if abs(np.linalg.det(A) - 1) > 1e-3:
        raise RuntimeError("model_to_world is not a pure rotation and shift")
    return {"f": round(cam.f, 3), "cx": cam.cx + 0.5, "cy": cam.cy + 0.5, "k1": round(cam.k1, 6),
            "k2": round(cam.k2, 6), "r": (cam.R @ A).ravel().round(9).tolist(),
            "t": (1000 * (cam.R @ b + cam.t)).round(3).tolist()}


def columns(centres: list, right: np.ndarray) -> list[int]:
    """Column per photo: 0 for the first, the rest counted left and right of it along `right`."""
    along = [float(c @ right) for c in centres]
    rank = np.argsort(np.argsort(along))
    return [int(r - rank[0]) for r in rank]


def tiles(cam, photo, views, depth, cache, model_facets, M, folder: Path) -> dict:
    """Renders, fits and tiles one photo; returns the tile names per level."""
    wall, topv, gain = viewer_render.view_choice(cam, views, depth, model_facets, M)
    render, good, ratio = viewer_render.render(cam, 2, views, depth, cache, topv, gain)
    fit = viewer_fit.fit(photo, render, wall, good, ratio)
    two = viewer_tiles.fitted(render, fit, 2)
    levels = {"2": viewer_tiles.write_tiles(two, folder / "x2"),
              "1": viewer_tiles.write_tiles(viewer_tiles.halved(two), folder / "x1")}
    del render, two
    render, _, _ = viewer_render.render(cam, 4, views, depth, cache, topv, gain)
    levels["4"] = viewer_tiles.write_tiles(viewer_tiles.fitted(render, fit, 4), folder / "x4")
    return dict(sorted(levels.items()))


def photo_entry(out: Path, name: str, cam, col: int, M, build) -> dict:
    """One photo of viewer.json; its tiles are kept when an earlier run finished them for the same camera and image."""
    jpg = out / "photos" / f"{name}.jpg"
    entry = {"name": name, "col": col, "row": 0, "photoSha256": hashlib.sha256(jpg.read_bytes()).hexdigest(),
             "width": cam.width, "height": cam.height, "camera": model_camera(cam, M),
             "tile": viewer_tiles.TILE, "fade": FADE}
    done = out / "viewer" / "tiles" / name / "done.json"
    if done.exists():
        saved = json.loads(done.read_text(encoding="utf-8"))
        if {k: saved[k] for k in ("photoSha256", "camera")} == {k: entry[k] for k in ("photoSha256", "camera")}:
            return {**entry, "levels": saved["levels"]}
    entry["levels"] = build(cv2.imread(str(jpg)), cam, done.parent)
    done.write_text(json.dumps(entry), encoding="utf-8")
    return entry


def run(package, out: Path, wall_model: Path) -> dict:
    doc = json.loads((out / "photos" / "photos.json").read_text(encoding="utf-8"))
    names = list(doc["photos"])
    M = np.array(json.load(open(out / "ortho" / "facets-world.json", encoding="utf-8"))["model_to_world"])
    model_facets = facet_model.load_facets(wall_model)
    main = facet_model.transform(model_facets, M)[0]
    cameras = [PhotoCamera.from_json(doc["photos"][n]["camera"]) for n in names]
    cols = columns([c.centre for c in cameras], main.u)
    target = out / "viewer"
    target.mkdir(exist_ok=True)
    (target / "viewer.json").unlink(missing_ok=True)
    views, depth = open_scene(package, out, o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply")))
    cache = ImageCache(views, 40)

    def build(photo, cam, folder):
        folder.mkdir(parents=True, exist_ok=True)
        return tiles(cam, photo, views, depth, cache, model_facets, M, folder)

    photos = [photo_entry(out, n, c, col, M, build) for n, c, col in zip(names, cameras, cols)]
    mesh = viewer_mesh.write(out, target / "mesh", model_facets[0])
    result = {"version": 1, "frame": "wall model, millimetres", "photos": photos, "mesh": mesh}
    (target / "viewer.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return {"photos": {p["name"]: {k: len(v) for k, v in p["levels"].items()} for p in photos},
            "mesh_pieces": len(mesh["chunks"])}
