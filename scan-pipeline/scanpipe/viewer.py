"""Stage `viewer` (after `report`, needs --photos and --wall-model): what the app's zoom and magnifier load, in
viewer/: per panel photo its camera in wall-model millimetres (with the wall faces it shows, viewer_faces) and tiles
of the scan rendered from that camera, and the web mesh cut into pieces. viewer/viewer.json is written last; without
it the stage is not finished.

The first photo given is the panel at col 0; the others get columns left and right of it by where they were taken.
A job names each photo's panel itself (`panels`: name to (col, row)); those are used as given.
photos/<name>.jpg is the image the camera and tiles belong to. The SHA-256 listed is that of the photo as the server
stores it (photo_stored: no lens EXIF), which is what the server checks the tiles against. photos/<name>.dist says how far
the scan's surface is (viewer_distance).
"""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from . import (facets as facet_model, photo_stored, viewer_coverage, viewer_distance, viewer_faces, viewer_fit,
               viewer_mesh, viewer_render, viewer_store, viewer_tiles)
from .ortho_views import ImageCache, open_scene
from .photo_camera import PhotoCamera

FADE = [1.5, 3.0]
COVERAGE = "coverage.json"  # beside a photo's tiles, so that reused tiles keep it; not part of a result


def model_camera(cam: PhotoCamera, M: np.ndarray) -> dict:
    """The camera for wall-model millimetres, pixel (0, 0) at the image's top left corner. A placement that changes
    the size by s gives the same picture with camera space divided by s, so r stays a rotation."""
    s = float(np.cbrt(np.linalg.det(M[:3, :3])))
    A, b = M[:3, :3] / s, M[:3, 3]
    if s <= 0 or not np.allclose(A.T @ A, np.eye(3), atol=1e-3):
        raise RuntimeError("model_to_world is not a rotation, shift and size")
    return {"f": round(cam.f, 3), "cx": cam.cx + 0.5, "cy": cam.cy + 0.5, "k1": round(cam.k1, 6),
            "k2": round(cam.k2, 6), "r": (cam.R @ A).ravel().round(9).tolist(),
            "t": (1000 * (cam.R @ b + cam.t) / s).round(3).tolist()}


def columns(centres: list, right: np.ndarray) -> list[int]:
    """Column per photo: 0 for the first, the rest counted left and right of it along `right`."""
    along = [float(c @ right) for c in centres]
    rank = np.argsort(np.argsort(along))
    return [int(r - rank[0]) for r in rank]


def tiles(cam, photo, views, depth, cache, model_facets, M, folder: Path) -> dict:
    """Renders, fits and tiles one photo; returns the tile names per level."""
    face, topv, gain = viewer_render.view_choice(cam, views, depth, model_facets, M)
    render, good, ratio = viewer_render.render(cam, 2, views, depth, cache, topv, gain)
    fit = viewer_fit.fit(photo, render, face != viewer_coverage.NO_FACE, good, ratio)
    names = [f.fid for f in model_facets]
    viewer_store.write_json(folder / COVERAGE, viewer_coverage.table(fit["why"], face, names))
    two = viewer_tiles.fitted(render, fit, 2)
    levels = {"2": viewer_tiles.write_tiles(two, folder / "x2"),
              "1": viewer_tiles.write_tiles(viewer_tiles.halved(two), folder / "x1")}
    del render, two
    render, _, _ = viewer_render.render(cam, 4, views, depth, cache, topv, gain)
    levels["4"] = viewer_tiles.write_tiles(viewer_tiles.fitted(render, fit, 4), folder / "x4")
    return dict(sorted(levels.items()))


def photo_entry(out: Path, name: str, cam, panel: tuple[int, int], M, stamps: dict, build) -> dict:
    """One photo of viewer.json; its tiles are kept only if made from the same photo, camera and scan (viewer_store)."""
    jpg = out / "photos" / f"{name}.jpg"
    entry = {"name": name, "col": panel[0], "row": panel[1], "photoSha256": photo_stored.stored_sha256(jpg.read_bytes()),
             "width": cam.width, "height": cam.height, "camera": model_camera(cam, M),
             "tile": viewer_tiles.TILE, "fade": FADE}
    key = {**stamps, "photoSha256": entry["photoSha256"], "camera": entry["camera"], "tile": entry["tile"]}
    entry["levels"] = viewer_store.rebuilt(out / "viewer" / "tiles" / name, key,
                                           lambda folder: build(cv2.imread(str(jpg)), cam, folder))
    return entry


def add_faces(photos: list, cameras: list, scene, facets: list, registered: dict) -> None:
    """Puts `camera.faces` on each entry: after the tiles, whose reuse does not depend on them."""
    for entry, cam in zip(photos, cameras):
        found = viewer_faces.faces(cam, scene, facets, registered[entry["name"]].get("lens"))
        entry["camera"] = {**entry["camera"], "faces": found}


def coverage(tiles: Path, names: list[str]) -> dict:
    """Why each photo has no tile where it has none; without the photos whose tiles an older version made."""
    files = {name: tiles / name / COVERAGE for name in names}
    return {name: json.loads(f.read_text(encoding="utf-8")) for name, f in files.items() if f.is_file()}


def panels_of(names: list, cameras: list, right: np.ndarray, given: dict | None) -> list[tuple[int, int]]:
    """(col, row) per photo: the given ones, else columns by where the photos were taken."""
    if given is not None:
        missing = [n for n in names if n not in given]
        if missing:
            raise RuntimeError(f"no panel given for photo(s) {missing}")
        return [tuple(given[n]) for n in names]
    return [(col, 0) for col in columns([c.centre for c in cameras], right)]


def drop_stale_tiles(tiles: Path, names: list[str]):
    """Tiles of photos this run no longer has: an earlier run's, left out of viewer.json, would only take space."""
    for folder in tiles.iterdir() if tiles.is_dir() else []:
        if folder.is_dir() and folder.name not in names:
            shutil.rmtree(folder)


def run(package, out: Path, wall_model: Path, panels: dict | None = None) -> dict:
    doc = json.loads((out / "photos" / "photos.json").read_text(encoding="utf-8"))
    names = list(doc["photos"])
    M = np.array(json.load(open(out / "ortho" / "facets-world.json", encoding="utf-8"))["model_to_world"])
    model_facets = facet_model.load_facets(wall_model)
    placed = facet_model.transform(model_facets, M)
    cameras = [PhotoCamera.from_json(doc["photos"][n]["camera"]) for n in names]
    cells = panels_of(names, cameras, placed[0].u, panels)
    target = out / "viewer"
    target.mkdir(exist_ok=True)
    drop_stale_tiles(target / "tiles", names)
    (target / "viewer.json").unlink(missing_ok=True)
    dense = o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply"))
    views, depth = open_scene(package, out, dense)
    cache = ImageCache(views, 40)

    def build(photo, cam, folder):
        return tiles(cam, photo, views, depth, cache, model_facets, M, folder)

    stamps = viewer_store.stamps(out, wall_model)
    photos = [photo_entry(out, n, c, cell, M, stamps, build) for n, c, cell in zip(names, cameras, cells)]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(dense))
    add_faces(photos, cameras, scene, placed, doc["photos"])
    for name, cam in zip(names, cameras):
        viewer_distance.write(out / "photos" / f"{name}.dist", cam, scene, M)
    mesh = viewer_mesh.write(out, target / "mesh", model_facets[0])
    result = {"version": 1, "frame": "wall model, millimetres", "photos": photos, "mesh": mesh}
    viewer_store.write_json(target / "viewer.json", result, indent=1)
    return {"photos": {p["name"]: {k: len(v) for k, v in p["levels"].items()} for p in photos},
            "coverage": coverage(target / "tiles", names), "mesh_pieces": len(mesh["chunks"])}
