import numpy as np
import open3d as o3d

from scanpipe.ortho_labels import fill_empty_cells
from scanpipe.surface_layers import LayerMap, fill_heights, floating_patches, front_layers, pick

N = np.array([0.0, 0.0, 1.0])


def rect(x0, x1, y0, y1, z, up=True) -> o3d.geometry.TriangleMesh:
    verts = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float)
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(tris if up else tris[:, ::-1]))


def scene(*meshes):
    s = o3d.t.geometry.RaycastingScene()
    for m in meshes:
        s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    return s


def plane(x, y):
    return np.stack([(x + 0.5) * 0.01, (y + 0.5) * 0.01, np.zeros_like(x)], -1)


def test_layers_are_found_outermost_first():
    s = scene(rect(0, 1, 0, 1, 0.0), rect(0, 1, 0, 1, 0.3))
    h, _ = front_layers(s, np.array([[0.4, 0.6, 0.0]]), N, 0.4)
    assert np.allclose(h[:, 0], [0.3, 0.0], atol=1e-4)


def test_a_back_face_is_skipped():
    s = scene(rect(0, 1, 0, 1, 0.0), rect(0, 1, 0, 1, 0.35, up=False))
    h, nrm = front_layers(s, np.array([[0.4, 0.6, 0.0]]), N, 0.4)
    assert abs(h[0, 0]) < 1e-4 and np.isnan(h[1, 0]) and nrm[0, 0] @ N > 0.9


def test_no_mesh_gives_no_height():
    assert np.isnan(front_layers(scene(rect(0, 1, 0, 1, 0.0)), np.array([[5.0, 5.0, 0.0]]), N, 0.4)[0]).all()


def test_a_sheet_floats_but_a_volume_with_sides_does_not():
    h = np.zeros((60, 60))
    h[5:15, 5:50] = 0.35
    volume = 0.32 - 0.02 * np.hypot(*(np.mgrid[:60, :60] - 40))
    h = np.maximum(h, volume)
    f = floating_patches(h)
    assert f[10, 20] and not f[40, 40] and not f[25, 25]


def test_pick_shows_the_wall_under_a_floating_sheet_only():
    h = np.array([[0.35, 0.35, 0.35], [0.01, 0.01, np.nan]])
    nrm = np.zeros((2, 3, 3))
    got, _ = pick(h, nrm, np.array([True, False, True]))
    assert np.isclose(got[0], 0.01) and np.isclose(got[1], 0.35) and np.isnan(got[2])


def test_holes_are_bridged_from_their_rim():
    h = np.full((40, 40), 0.05)
    h[15:25, 15:25] = np.nan
    filled = fill_heights(h)
    assert np.isfinite(filled).all() and np.allclose(filled, 0.05, atol=1e-6)
    assert (fill_heights(np.full((5, 5), np.nan)) == 0).all()


def test_layer_map_marks_the_sheet_and_keeps_the_wall_height():
    s = scene(rect(0, 4, 0, 4, 0.02), rect(1, 3, 1, 3, 0.35))
    floating, bridged = LayerMap(s, plane, N, 400, 400, 0.4, step=8).at(np.array([200.0, 20.0]), np.array([200.0, 20.0]))
    assert floating.tolist() == [True, False] and np.allclose(bridged, 0.02, atol=1e-3)


def test_empty_cells_borrow_only_from_near_cells():
    topv = np.full((1, 30, 2), -1)
    topv[0, 0] = [7, 8]
    out = fill_empty_cells(topv, reach=5)
    assert out[0, 5].tolist() == [7, 8] and out[0, 6].tolist() == [-1, -1]
    assert out[0, 0].tolist() == [7, 8]
