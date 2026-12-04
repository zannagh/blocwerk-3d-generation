import struct

import numpy as np
import pytest

from scanpipe import viewer, viewer_fit, viewer_mesh, viewer_tiles
from scanpipe.facets import Facet
from scanpipe.photo_camera import PhotoCamera


def camera():
    return PhotoCamera(np.eye(3), np.array((0.1, 0.0, 0.0)), 1000.0, 500.0, 400.0, -0.002, 0.0004, 1000, 800)


def test_the_model_camera_sees_a_model_point_where_the_scan_camera_sees_it():
    c, s = np.cos(0.3), np.sin(0.3)
    M = np.array([[c, 0, s, 0.2], [0, 1, 0, -0.1], [-s, 0, c, 3.0], [0, 0, 0, 1]])
    X = np.array((250.0, -100.0, 400.0))  # wall-model mm
    cam = camera()
    u, v, _, _ = cam.project((M[:3, :3] @ (X / 1000) + M[:3, 3])[None])
    out = viewer.model_camera(cam, M)
    x = np.array(out["r"]).reshape(3, 3) @ X + out["t"]
    x, y = x[0] / x[2], x[1] / x[2]
    q = x * x + y * y
    s_ = 1 + out["k1"] * q + out["k2"] * q * q
    assert abs(out["f"] * s_ * x + out["cx"] - (u[0] + 0.5)) < 0.01
    assert abs(out["f"] * s_ * y + out["cy"] - (v[0] + 0.5)) < 0.01


def test_a_scaled_placement_is_refused():
    with pytest.raises(RuntimeError):
        viewer.model_camera(camera(), np.diag((1.1, 1.1, 1.1, 1.0)))


def test_the_first_photo_is_column_zero():
    centres = [np.array((x, 0.0, 0.0)) for x in (2.0, 4.0, -1.0)]
    assert viewer.columns(centres, np.array((1.0, 0, 0))) == [0, 1, -1]


def grid(n, step):
    s = np.arange(n) * step
    points = np.array([(x, y, 0.0) for y in s for x in s])
    i = np.arange(n * n).reshape(n, n)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    return points, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def test_pieces_hold_every_triangle_once_and_stay_under_the_vertex_limit(monkeypatch):
    points, triangles = grid(40, 30.0)  # 1170 mm: nine cubes
    monkeypatch.setattr(viewer_mesh, "MAX_VERTICES", 150)
    groups = list(viewer_mesh.pieces(points, triangles))
    assert sorted(np.concatenate(groups).tolist()) == list(range(len(triangles)))
    assert max(len(np.unique(triangles[g])) for g in groups) <= 150


def test_a_piece_round_trips_through_its_bytes():
    points, triangles = grid(4, 10.0)
    uv = np.arange(32, dtype=np.uint16).reshape(16, 2)
    data, low, high = viewer_mesh.encode(points, uv, triangles)
    assert data[:4] == b"BWM1"
    vertices, indices, *rest = struct.unpack("<II6f", data[4:36])
    position = np.frombuffer(data, "<u2", vertices * 4, 36).reshape(-1, 4)
    index = np.frombuffer(data, "<u2", indices, 36 + vertices * 12)
    back = np.array(rest[:3]) + position[:, :3] / 65535 * rest[3:]
    assert np.abs(back[index].reshape(-1, 3, 3) - points[triangles]).max() < 0.01
    assert low == [0.0, 0.0, 0.0] and high[:2] == [30.0, 30.0] and len(data) == 36 + vertices * 12 + indices * 2


def test_mesh_positions_go_to_wall_model_millimetres():
    u, v = np.array((1.0, 0, 0)), np.array((0, 0, 1.0))
    main = Facet("0", "0", np.array((1.0, 2.0, 0.0)), u, v, np.cross(u, v), 0.5, 3.0, 0.1, 2.0)
    out = viewer_mesh.to_model_mm(np.array([(0.2, 0.3, 0.05)]), main)
    assert np.allclose(out, [(1700.0, 1950.0, 400.0)])


def test_tiles_are_named_sized_and_empty_ones_left_out(tmp_path):
    image = np.zeros((1600, 3100, 4), np.uint8)
    image[:100, :100] = 200
    image[1550:, 3080:] = 100
    names = viewer_tiles.write_tiles(image, tmp_path)
    assert names == ["0_0", "2_1"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["0_0.webp", "2_1.webp"]
    assert all((tmp_path / f"{n}.webp").stat().st_size <= viewer_tiles.LIMIT for n in names)


def test_the_fit_finds_a_shift_and_leaves_unlike_parts_to_the_photo():
    rng = np.random.default_rng(3)
    import cv2
    photo = cv2.normalize(cv2.GaussianBlur(rng.integers(0, 255, (300, 400, 3), np.uint8), (0, 0), 2), None, 0, 255,
                          cv2.NORM_MINMAX)
    render = cv2.warpAffine(photo, np.float32([[1, 0, 3], [0, 1, 0]]), (400, 300), borderMode=cv2.BORDER_REFLECT)
    render[:, 250:] = 255 - render[:, 250:]  # something else there
    full = np.ones((300, 400), bool)
    block = np.full((300, 400), 255, np.uint8)
    out = viewer_fit.fit(photo, render, full, block, np.full((300, 400), 160, np.uint8))
    assert abs(np.median(out["flow"][50:250, 50:200, 0]) - 3) < 0.5
    assert out["alpha"][50:250, 50:200].mean() > 0.9 and out["alpha"][50:250, 300:380].mean() < 0.1
