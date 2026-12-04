import base64
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pytest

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


def picture(fid, size=200):
    """A picture whose colour says where on which facet it is: no two facets or places alike."""
    ramp = np.linspace(40, 200, size)
    col, row = np.meshgrid(ramp, ramp)
    low = np.full_like(col, 30)
    channels = (col, row, low) if fid == "0" else (np.full_like(col, 220), row, col)  # BGR, no plywood hue
    return np.stack(channels, -1).astype(np.uint8)


def expected(fid, p):
    """The BGR facet `fid` shows at main-frame position p of the test corner."""
    a, b = (p[0], p[1]) if fid == "0" else (1.0 - p[2], p[1])
    along, down = 40 + 160 * a, 40 + 160 * (1 - b)
    return (along, down, 30) if fid == "0" else (220, down, along)


def written(tmp_path, size=1.0):
    """webmesh.run on the textured corner: (positions, atlas colour at each vertex). `size`: the placement's scale
    (the scan world is the model times size)."""
    (tmp_path / "ortho").mkdir()
    (tmp_path / "surface").mkdir()
    M = np.diag([size, size, size, 1.0])
    (tmp_path / "ortho" / "facets-world.json").write_text(json.dumps({"model_to_world": M.tolist()}))
    for fid in ("0", "1"):
        cv2.imwrite(str(tmp_path / "ortho" / f"facet-{fid}.jpg"), picture(fid), [cv2.IMWRITE_JPEG_QUALITY, 98])
    o3d.io.write_triangle_mesh(str(tmp_path / "surface" / "mesh.ply"), corner_mesh().scale(size, np.zeros(3)))
    facets = [{"id": f.fid, "origin": (f.origin * 1000).tolist(), "u": f.u.tolist(), "v": f.v.tolist(),
               "extentMm": {"aMin": 0, "aMax": 1000, "bMin": 0, "bMax": 1000}} for f in (MAIN, SIDE)]
    (tmp_path / "model.json").write_text(json.dumps({"Json": json.dumps({"segments": [{"name": "w", "facets": facets}]})}))
    webmesh.run(tmp_path, tmp_path / "model.json", triangles=300, texture_px=200)
    doc = json.loads((tmp_path / "web" / "mesh.gltf.json").read_text())
    data = base64.b64decode(doc["buffers"][0]["uri"].split(",")[1])
    count = doc["accessors"][0]["count"]
    pos = np.frombuffer(data, np.float32, count * 3, doc["bufferViews"][0]["byteOffset"]).reshape(-1, 3)
    uv = np.frombuffer(data, np.uint16, count * 2, doc["bufferViews"][1]["byteOffset"]).reshape(-1, 2) / 65535
    atlas = cv2.imread(str(tmp_path / "web" / "mesh-texture.jpg"))
    at = np.minimum((uv * atlas.shape[1::-1]).astype(int), np.array(atlas.shape[1::-1]) - 1)
    return pos, atlas[at[:, 1], at[:, 0]].astype(float)


@pytest.mark.parametrize("size", [1.0, 1.02])
def test_positions_are_metres_in_the_main_frame_unmirrored(tmp_path, size):
    pos, _ = written(tmp_path, size)  # with a scaled placement still model metres
    assert np.allclose(pos.max(0), (1, 1, 1), atol=0.004)
    assert np.allclose(pos.min(0), (0, 0, 0), atol=0.01) and np.allclose(pos.max(0), (1, 1, 1), atol=0.01)
    on_main, on_side = np.abs(pos[:, 2]) < 0.01, np.abs(pos[:, 0]) < 0.01
    assert (on_main | on_side).all() and on_main.sum() > 20 and on_side.sum() > 20


def test_every_facet_carries_its_own_picture_the_right_way_round(tmp_path):
    pos, colour = written(tmp_path)
    for fid, sel in (("0", (np.abs(pos[:, 2]) < 0.001) & (pos[:, 0] > 0.15)),
                     ("1", (np.abs(pos[:, 0]) < 0.001) & (pos[:, 2] > 0.15))):
        sel &= (pos[:, 1] > 0.1) & (pos[:, 1] < 0.9) & (pos[:, 0] < 0.9) & (pos[:, 2] < 0.9)
        assert sel.sum() > 5
        want = np.array([expected(fid, p) for p in pos[sel]])
        assert np.abs(colour[sel] - want).max() < 14


def test_triangles_join_vertices_of_one_surface_and_face_out(tmp_path):
    pos, _ = written(tmp_path)
    doc = json.loads((tmp_path / "web" / "mesh.gltf.json").read_text())
    data = base64.b64decode(doc["buffers"][0]["uri"].split(",")[1])
    view = doc["bufferViews"][2]
    t = pos[np.frombuffer(data, np.uint32, view["byteLength"] // 4, view["byteOffset"]).reshape(-1, 3)]
    on_main, on_side = (np.abs(t[..., 2]) < 0.01).all(1), (np.abs(t[..., 0]) < 0.01).all(1)
    assert (on_main | on_side).all()
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    size = np.linalg.norm(normal, axis=1)
    assert (normal[on_main & ~on_side, 2] > 0.9 * size[on_main & ~on_side]).all()
    assert (normal[on_side & ~on_main, 0] > 0.9 * size[on_side & ~on_main]).all()


def test_the_floor_filter_is_off_unless_asked_for(tmp_path):
    written(tmp_path)
    assert webmesh.run(tmp_path, tmp_path / "model.json", triangles=300, texture_px=200)["floor_filter"] == "off"
    asked = webmesh.run(tmp_path, tmp_path / "model.json", triangles=300, texture_px=200, remove_floor=True)
    assert asked["floor_filter"] == "asked for, but no low kickboard"
