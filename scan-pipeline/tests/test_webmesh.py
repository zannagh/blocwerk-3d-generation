import base64
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from scanpipe import webmesh, webmesh_atlas
from scanpipe.facets import Facet
from scanpipe.webmesh_facets import owners


def facet(fid, origin, u, v, a1=1.0, b1=1.0):
    u, v = np.array(u, float), np.array(v, float)
    return Facet(fid, fid, np.array(origin, float), u, v, np.cross(u, v), 0.0, a1, 0.0, b1)


MAIN = facet("0", (0, 0, 0), (1, 0, 0), (0, 1, 0))  # plane z = 0, facing +z
SIDE = facet("1", (0, 0, 1), (0, 0, -1), (0, 1, 0))  # plane x = 0, facing +x


def sheet(f, n=12):
    """A flat grid mesh on a facet."""
    s = np.linspace(0, 1, n)
    V = np.array([f.point(a, b) for b in s for a in s])
    i = np.arange(n * n).reshape(n, n)
    quads = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    return V, np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


def corner_mesh():
    (v0, t0), (v1, t1) = sheet(MAIN), sheet(SIDE)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.concatenate([v0, v1])),
                                  o3d.utility.Vector3iVector(np.concatenate([t0, t1 + len(v0)])))
    m.merge_close_vertices(1e-6)
    return m


def test_each_plywood_goes_to_its_own_facet():
    V, T = webmesh.arrays(corner_mesh())
    owner = owners(V, T, [MAIN, SIDE])
    x = V[T].mean(1)[:, 0]
    assert (owner[x < 1e-6] == 1).mean() > 0.8
    assert (owner[x > 0.1] == 0).all()
    assert (owner >= 0).all()


def test_a_mat_in_front_of_a_side_facet_is_left_out():
    V = np.array([(0.2, 0.5, 2.0), (0.2, 0.5, 2.1), (0.3, 0.5, 2.0)])  # horizontal, beyond the main slab
    side = facet("1", (0, 0, 2.5), (0, 0, -1), (0, 1, 0), a1=1.0)
    assert owners(V, np.array([[0, 1, 2]]), [MAIN, side])[0] == -1


def test_facets_share_their_border_positions():
    mesh = corner_mesh()
    facets = [MAIN, SIDE]
    owner = owners(*webmesh.arrays(mesh), facets)
    pos, uv, idx = webmesh.split(mesh, facets, owner, [(0, 0, 10, 10), (20, 0, 10, 10)], (16, 32))
    first = idx[: (owner == 0).sum()]
    main_pos = {tuple(p) for p in pos[np.unique(first)].round(5)}
    side_pos = {tuple(p) for p in pos[np.unique(idx[len(first):])].round(5)}
    assert len(main_pos & side_pos) >= 10
    assert uv.min() >= 0 and uv.max() <= 1


def test_atlas_keeps_the_main_image_and_does_not_overlap():
    rng = np.random.default_rng(1)
    images = [rng.integers(0, 255, (2000, 3200, 3), np.uint8)] + \
             [np.zeros((h, w, 3), np.uint8) for w, h in ((1400, 1350), (440, 1530), (3600, 240), (1400, 1300))]
    atlas, charts, others = webmesh_atlas.build(images, 3200)
    x, y, w, h = charts[0]
    assert np.array_equal(atlas[y:y + h, x:x + w], images[0])
    assert max(atlas.shape[:2]) <= webmesh_atlas.SIZE and 0 < others <= 1
    taken = np.zeros(atlas.shape[:2], int)
    for x, y, w, h in charts:
        taken[y:y + h, x:x + w] += 1
    assert taken.max() == 1


def test_run_writes_one_texture_and_one_buffer(tmp_path: Path):
    (tmp_path / "ortho").mkdir()
    (tmp_path / "surface").mkdir()
    (tmp_path / "ortho" / "facets-world.json").write_text(json.dumps({"model_to_world": np.eye(4).tolist()}))
    for fid in ("0", "1"):
        cv2.imwrite(str(tmp_path / "ortho" / f"facet-{fid}.jpg"), np.full((200, 200, 3), 128, np.uint8))
    o3d.io.write_triangle_mesh(str(tmp_path / "surface" / "mesh.ply"), corner_mesh())
    facets = [{"id": f.fid, "origin": (f.origin * 1000).tolist(), "u": f.u.tolist(), "v": f.v.tolist(),
               "extentMm": {"aMin": 0, "aMax": 1000, "bMin": 0, "bMax": 1000}} for f in (MAIN, SIDE)]
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"Json": json.dumps({"segments": [{"name": "w", "facets": facets}]})}))
    stats = webmesh.run(tmp_path, model, triangles=300, texture_px=200)
    doc = json.loads((tmp_path / "web" / "mesh.gltf.json").read_text())
    assert len(doc["images"]) == len(doc["buffers"]) == len(doc["meshes"][0]["primitives"]) == 1
    assert len(base64.b64decode(doc["buffers"][0]["uri"].split(",")[1])) == doc["buffers"][0]["byteLength"]
    assert all(stats["facet_triangles"][fid] > 0 for fid in ("0", "1"))
