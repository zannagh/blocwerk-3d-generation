"""Review: synthetic scale-1.005 placement with a known rotation, positions through to viewer.json and the web mesh."""

import base64
import json
import struct

import numpy as np
import open3d as o3d
import pytest
from scipy.spatial.transform import Rotation

from scanpipe import ortho, panels, viewer, viewer_mesh, webmesh, webmesh_gltf
from scanpipe.facets import load_facets
from scanpipe.photo_camera import PhotoCamera

SIZE = 1.005
FACETS = [{"id": "0", "origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, 0, 1], "normal": [0, -1, 0],
           "extentMm": {"aMin": 0, "aMax": 4000, "bMin": 0, "bMax": 3000}},
          {"id": "1", "origin": [4000, 0, 0], "u": [0, 1, 0], "v": [0, 0, 1], "normal": [1, 0, 0],
           "extentMm": {"aMin": 0, "aMax": 1500, "bMin": 0, "bMax": 3000}}]


def setup(tmp_path):
    model = tmp_path / "place" / "model.json"
    model.parent.mkdir(parents=True)
    model.write_text(json.dumps({"Json": json.dumps({"segments": [{"index": 0, "name": "w", "facets": FACETS}]})}))
    R = Rotation.from_euler("yxz", [23.0, -4.0, 2.5], degrees=True).as_matrix()
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = SIZE * R, [1.3, -0.4, 2.7]
    (tmp_path / "place" / "placement.json").write_text(json.dumps({"method": "markers", "model_to_world": M.tolist(),
                                                                   "numbers": {}}))
    (tmp_path / "ortho").mkdir()
    world, _ = ortho.place_facets(None, tmp_path, model, None, tmp_path / "place" / "placement.json")
    return load_facets(model), world, M


def model_points(facets, rng, n=40):
    """Points on each model facet (m) with up to 5 cm relief, and their facet index."""
    pts, owner = [], []
    for i, f in enumerate(facets):
        a = rng.uniform(f.a0, f.a1, n)
        b = rng.uniform(f.b0, f.b1, n)
        pts.append(f.point(a, b) + rng.uniform(0, 0.05, n)[:, None] * f.n)
        owner.append(np.full(n, i))
    return np.concatenate(pts), np.concatenate(owner)


def to_world(X, M):
    return X @ M[:3, :3].T + M[:3, 3]


def decode_bwm(data):
    nv, ni = struct.unpack("<II", data[4:12])
    low = np.array(struct.unpack("<3f", data[12:24]))
    size = np.array(struct.unpack("<3f", data[24:36]))
    q = np.frombuffer(data, "<u2", nv * 4, 36).reshape(-1, 4)[:, :3]
    return low + q / 65535 * size


def test_web_mesh_and_viewer_mesh_are_in_model_mm(tmp_path):
    model, world, M = setup(tmp_path)
    X, owner_v = model_points(model, np.random.default_rng(1))
    T = np.concatenate([[[j, j + 1, j + 2] for j in range(i * 40, i * 40 + 38)] for i in range(len(model))])
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(to_world(X, M)), o3d.utility.Vector3iVector(T))
    owner = owner_v[T[:, 0]]
    charts = [(0, 0, 100, 100), (100, 0, 50, 100)]
    pos, uv, idx = webmesh.split(mesh, world, owner, charts, (100, 150, 3), webmesh.placement_size(tmp_path))
    web = tmp_path / "web"
    web.mkdir()
    (web / "mesh.gltf.json").write_text(json.dumps(webmesh_gltf.document(pos, uv, idx, "mesh-texture.jpg")))
    import cv2
    cv2.imwrite(str(web / "mesh-texture.jpg"), np.zeros((100, 150, 3), np.uint8))
    entry = viewer_mesh.write(tmp_path, tmp_path / "viewer" / "mesh", model[0])
    got = np.concatenate([decode_bwm((tmp_path / "viewer" / c["file"]).read_bytes()) for c in entry["chunks"]])
    want = 1000 * np.concatenate([X[np.unique(T[owner == i])] for i in range(len(model))])
    from scipy.spatial import cKDTree
    assert cKDTree(want).query(got)[0].max() < 0.2  # mm (quantisation of a <= 500 mm cube)
    assert cKDTree(got).query(want)[0].max() < 0.2
    assert cKDTree(want).query(got)[0].max() < 0.2
    # web mesh itself: metres in the model main facet's frame
    main = model[0]
    want_m = np.stack(main.to_abn(np.concatenate([X[np.unique(T[owner == i])] for i in range(len(model))])), 1)
    want_m[:, 0] -= main.a0
    want_m[:, 1] -= main.b0
    assert np.abs(np.sort(pos, 0) - np.sort(want_m, 0)).max() < 1e-5


def test_viewer_camera_and_panel_pose_and_facet_lookup(tmp_path):
    model, world, M = setup(tmp_path)
    X, owner = model_points(model, np.random.default_rng(2))
    W = to_world(X, M)
    centre = W.mean(0) + 4.0 * world[0].n
    R = np.stack([world[0].u, -world[0].v, -world[0].n])  # looks at the wall, OpenCV axes
    cam = PhotoCamera(R, -R @ centre, 2800.0, 2015.3, 1508.7, -0.01, 0.002, 4032, 3024)
    u, v, z, _ = cam.project(W)
    ok = z > 0
    c = viewer.model_camera(cam, M)
    r = np.array(c["r"]).reshape(3, 3)
    Xc = (1000 * X) @ r.T + c["t"]
    x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
    q = x * x + y * y
    d = 1 + c["k1"] * q + c["k2"] * q * q
    assert np.abs(c["f"] * x * d + c["cx"] - (u + 0.5))[ok].max() < 0.02
    assert np.abs(c["f"] * y * d + c["cy"] - (v + 0.5))[ok].max() < 0.02
    # panel pose: app projection of model mm equals the scan camera's
    pose = panels.pose_entry(0, 0, R, centre, 2800.0, M)
    Rp = np.array(pose["R"]).reshape(3, 3)
    app = (1000 * X) @ Rp.T + pose["t"]
    scan = (W - centre) @ R.T
    assert np.abs(app[:, :2] / app[:, 2:] - scan[:, :2] / scan[:, 2:]).max() < 1e-6
    assert np.allclose(Rp.T @ Rp, np.eye(3), atol=1e-6)
    # facet lookup from scan-world surface points
    assert np.allclose(panels.to_model(W, M), X, atol=1e-9)


def test_ortho_extent_in_scan_mm(tmp_path):
    model, world, M = setup(tmp_path)
    assert world[0].a1 == pytest.approx(4.0 * SIZE)
    assert np.allclose(np.linalg.norm(world[0].u), 1) and np.allclose(world[0].n, M[:3, :3] @ model[0].n / SIZE)
