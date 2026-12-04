"""Stage `photo-lens` (after `photos`, needs the orthophotos): refits each registered photo's lens and pose against the
textured mesh. The registration's matches thin out towards a wide photo's edges, where a lens error shows most; this
looks at the whole frame. A camera is replaced only when the refit is better on matches it did not use
(photo_lens_fit); photos/photos.json keeps the registered camera as `camera_registered`.
"""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from . import facets as facet_model
from .photo_camera import PhotoCamera
from .photo_lens_fit import FACE_MATCHES, Matches, errors, refine, summary
from .photo_lens_match import match
from .photo_lens_view import load_textures, render

SCALE = 0.5  # matching runs at half the photo's size
ROUNDS = 2  # the second round matches the picture predicted by the first round's cameras
DESIGN_PX = 5.0  # the median per wall face the magnifier needs


def matches_of(cam, image, scene, textures):
    """(matches of one photo, facet index per match)."""
    predicted, points, owner = render(cam, scene, textures, SCALE)
    small = cv2.resize(image, predicted.shape[1::-1], interpolation=cv2.INTER_AREA)
    centres, found = match(predicted, small, owner >= 0)
    x, y = centres.astype(int).T if len(centres) else (np.zeros(0, int), np.zeros(0, int))
    ok = np.isfinite(points[y, x]).all(1)
    pixels = (found[ok] + 0.5) / SCALE - 0.5
    return Matches(cam, points[y, x][ok].astype(float), pixels), owner[y, x][ok]


def by_facet(sets, owners, cams, textures) -> list[dict]:
    """Per photo and facet the median error of the registered and of the stored camera, over all matches, and their
    number; facets with fewer than FACE_MATCHES matches are left out."""
    out = []
    for s, who, cam in zip(sets, owners, cams):
        rows = {}
        for i, (f, _) in enumerate(textures):
            sel = who == i
            if sel.sum() >= FACE_MATCHES:
                rows[f.fid] = [summary(errors(s.registered or s.cam, s.points[sel], s.pixels[sel]))[0],
                               summary(errors(cam, s.points[sel], s.pixels[sel]))[0], int(sel.sum())]
        out.append(rows)
    return out


def match_all(cameras, registered, images, scene, textures):
    """(matches per photo, facet index per match) of the pictures these cameras predict."""
    pairs = [matches_of(c, im, scene, textures) for c, im in zip(cameras, images)]
    sets, owners = [p[0] for p in pairs], [p[1] for p in pairs]
    for s, who, base in zip(sets, owners, registered):
        s.faces, s.registered = np.array([textures[i][0].fid for i in who]), base
    return sets, owners


def refine_all(cameras, images, scene, textures):
    """(cameras, verdicts, per-facet errors) after ROUNDS rounds; a round that is rejected ends a photo's changes.
    The per-facet errors are measured on the picture predicted by the returned cameras."""
    verdicts = [[] for _ in cameras]
    registered, moved = list(cameras), True
    for _ in range(ROUNDS):
        sets, owners = match_all(cameras, registered, images, scene, textures)
        result = refine(sets)
        for history, (_, verdict) in zip(verdicts, result):
            history.append(verdict)
        cameras = [c for c, _ in result]
        moved = any(v["accepted"] for _, v in result)
        if not moved:
            break
    if moved:  # the last matches belong to the cameras before the last round
        sets, owners = match_all(cameras, registered, images, scene, textures)
    return cameras, verdicts, by_facet(sets, owners, cameras, textures)


def applied(out: Path) -> bool:
    """Whether every registered photo has been through this stage (the photos stage drops the mark when it reruns)."""
    path = out / "photos" / "photos.json"
    if not path.exists():
        return False
    return all("lens" in e for e in json.loads(path.read_text(encoding="utf-8"))["photos"].values())


def cameras_digest(out: Path) -> str | None:
    """A fingerprint of the photos' cameras, for the stages that render from them."""
    path = out / "photos" / "photos.json"
    if not path.exists():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))["photos"]
    return hashlib.sha256(json.dumps({n: e["camera"] for n, e in doc.items()}, sort_keys=True).encode()).hexdigest()


def run(out: Path, wall_model: Path) -> dict:
    path = out / "photos" / "photos.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    names = list(doc["photos"])
    if not names:
        return {"photos": 0}
    M = np.array(json.load(open(out / "ortho" / "facets-world.json", encoding="utf-8"))["model_to_world"])
    textures = load_textures(out / "ortho", facet_model.transform(facet_model.load_facets(wall_model), M))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.io.read_triangle_mesh(str(out / "surface" / "mesh.ply"))))
    entries = [doc["photos"][n] for n in names]
    start = [PhotoCamera.from_json(e.get("camera_registered", e["camera"])) for e in entries]
    images = [cv2.imread(str(out / "photos" / f"{n}.jpg")) for n in names]
    cameras, verdicts, facets = refine_all(start, images, scene, textures)
    result = {}
    for name, entry, cam, history, rows in zip(names, entries, cameras, verdicts, facets):
        entry["camera_registered"] = entry.get("camera_registered", entry["camera"])
        changed = any(v["accepted"] for v in history)
        entry["camera"] = cam.to_json() if changed else entry["camera_registered"]
        over = [f for f, (old, new, _) in rows.items() if (new if changed else old) > DESIGN_PX]
        entry["lens"] = {"refined": changed, "rounds": history, "facet_px_old_new_n": rows, "faces_over_5px": over}
        result[name] = entry["lens"]
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return result
