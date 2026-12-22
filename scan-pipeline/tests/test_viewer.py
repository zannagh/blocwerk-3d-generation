import struct

import numpy as np
import pytest

from scanpipe import viewer, viewer_fit, viewer_mesh, viewer_tiles
from scanpipe.facets import Facet
from scanpipe.photo_camera import PhotoCamera


def camera():
    return PhotoCamera(np.eye(3), np.array((0.1, 0.0, 0.0)), 1000.0, 500.0, 400.0, -0.002, 0.0004, 1000, 800)


@pytest.mark.parametrize("size", [1.0, 0.994, 1.02])
def test_the_model_camera_sees_a_model_point_where_the_scan_camera_sees_it(size):
    c, s = np.cos(0.3), np.sin(0.3)
    M = np.array([[c, 0, s, 0.2], [0, 1, 0, -0.1], [-s, 0, c, 3.0], [0, 0, 0, 1]])
    M[:3, :3] *= size  # a placement may change the size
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
    r = np.array(out["r"]).reshape(3, 3)
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-6)  # the app gets a rotation


@pytest.mark.parametrize("M", [np.diag((1.1, 1.0, 1.0, 1.0)), np.diag((-1.0, 1.0, 1.0, 1.0))])
def test_a_stretched_or_mirrored_placement_is_refused(M):
    with pytest.raises(RuntimeError):
        viewer.model_camera(camera(), M)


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
    assert np.median(out["why"][50:250, 50:200]) == 0 and np.median(out["why"][50:250, 300:380]) == 3  # differs


def disc_render(grid, centre, radius=0.012):
    """A render of the plane z = 2 m (scan world) through `grid`: black with one white disc at `centre`."""
    ys, xs = np.mgrid[0:grid.h, 0:grid.w].astype(float)
    X, _, _ = grid.surface(xs, ys)
    d = np.linalg.norm(np.nan_to_num(X) - centre, axis=-1)
    inside = np.clip((radius - d) / (radius / 6) + 0.5, 0, 1)
    return np.repeat((20 + 235 * inside)[..., None], 3, -1).astype(np.uint8)


def plane_scene():
    import open3d as o3d
    V = np.array([(-5.0, -5, 2), (5, -5, 2), (5, 5, 2), (-5, 5, 2)], np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V), o3d.core.Tensor(np.array([(0, 1, 2), (0, 2, 3)], np.uint32)))
    return scene


def spec_pixel(camera, X):
    """The projection the server uses on viewer.json's camera: pixel (0, 0) is the image's top left corner."""
    x = np.array(camera["r"]).reshape(3, 3) @ X + camera["t"]
    x, y = x[0] / x[2], x[1] / x[2]
    q = x * x + y * y
    s = 1 + camera["k1"] * q + camera["k2"] * q * q
    return np.array((camera["f"] * s * x + camera["cx"], camera["f"] * s * y + camera["cy"]))


def disc_in_tiles(folder, level):
    """The disc's middle in photo pixels (corner convention), read from the written tiles of one level."""
    import cv2
    found = []
    for path in folder.glob("*.webp"):
        col, row = (int(v) for v in path.stem.split("_"))
        tile = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        weight = np.clip(tile[..., 0].astype(float) - 40, 0, None)
        ys, xs = np.nonzero(weight)
        found += [(col * viewer_tiles.TILE + x + 0.5, row * viewer_tiles.TILE + y + 0.5, weight[y, x])
                  for x, y in zip(xs, ys)]
    found = np.array(found)
    return (found[:, :2] * found[:, 2:]).sum(0) / found[:, 2].sum() / level


def test_a_wall_point_in_viewer_json_lands_on_the_same_spot_of_the_tiles(tmp_path):
    """End to end over the pixel convention: render grid, fit, tiles and the camera written for the server."""
    from scanpipe.viewer_grid import photo_grid
    turn = np.array([[np.cos(0.2), 0, np.sin(0.2)], [0, 1, 0], [-np.sin(0.2), 0, np.cos(0.2)]])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = turn, (0.1, -0.2, 0.3)  # model_to_world
    cam = PhotoCamera(np.eye(3), np.zeros(3), 420.0, 250.0, 180.0, -0.02, 0.004, 500, 360)
    centre = np.array((0.75, 0.31, 2.0))  # scan world: right of the first 4x tile
    model_mm = 1000 * M[:3, :3].T @ (centre - M[:3, 3])
    want = spec_pixel(viewer.model_camera(cam, M), model_mm)
    identity = {"alpha": np.ones((360, 500), np.float32), "flow": np.zeros((360, 500, 2), np.float32),
                "gain": np.ones((360, 500, 3), np.float32)}
    two = None
    for level in (4, 2, 1):
        if level > 1:
            fitted = viewer_tiles.fitted(disc_render(photo_grid(cam, plane_scene(), float(level)), centre), identity, level)
            two = fitted
        else:
            fitted = viewer_tiles.halved(two)
        viewer_tiles.write_tiles(fitted, tmp_path / f"x{level}")
        assert np.abs(disc_in_tiles(tmp_path / f"x{level}", level) - want).max() < 0.15, level
    assert (tmp_path / "x4" / "1_0.webp").exists()  # the disc is read across the tile grid


def test_a_job_gives_each_photo_its_panel():
    centres = [np.array((x, 0.0, 0.0)) for x in (2.0, 4.0)]
    right = np.array((1.0, 0, 0))
    assert viewer.panels_of(["a", "b"], [type("C", (), {"centre": c}) for c in centres], right,
                            {"a": (1, 0), "b": (0, -1)}) == [(1, 0), (0, -1)]
    assert viewer.panels_of(["a", "b"], [type("C", (), {"centre": c}) for c in centres], right, None) == [(0, 0),
                                                                                                      (1, 0)]
    with pytest.raises(RuntimeError, match="no panel given"):
        viewer.panels_of(["a", "b"], [], right, {"a": (0, 0)})


def test_tiles_of_photos_no_longer_given_go(tmp_path):
    for name in ("a/x1/0_0.webp", "old/x1/0_0.webp"):
        (tmp_path / "tiles" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "tiles" / name).write_bytes(b"x")
    viewer.drop_stale_tiles(tmp_path / "tiles", ["a"])
    assert sorted(p.name for p in (tmp_path / "tiles").iterdir()) == ["a"]
    viewer.drop_stale_tiles(tmp_path / "none", ["a"])
