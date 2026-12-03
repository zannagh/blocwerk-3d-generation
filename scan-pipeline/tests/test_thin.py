import numpy as np
import open3d as o3d

from scanpipe.surface_layers import cast_past_thin, thin_in_front


def test_a_rope_is_thin_but_a_wide_board_and_a_hold_are_not():
    d = np.full((20, 60), 3.0)
    d[:, 10:13] = 2.0  # rope
    d[:, 25:50] = 2.0  # board
    d[5:8, 18:21] = 2.9  # hold
    thin, behind = thin_in_front(d, 9)
    assert thin[10, 11] and not thin[10, 35] and not thin[6, 19]
    assert behind[10, 11] == 3.0


def test_rays_pass_the_thin_thing_only_when_something_is_behind():
    s = o3d.t.geometry.RaycastingScene()
    for x0, x1, z in ((-1, 0.2, 3.0), (-0.1, 0.5, 2.0)):
        m = o3d.geometry.TriangleMesh.create_box(x1 - x0, 2, 0.001).translate([x0, -1, z])
        s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    d = np.array([[0.0, 0, 1], [0.2, 0, 1]])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t, _ = cast_past_thin(s, np.zeros(3), d, np.array([True, True]), np.array([3.0, 3.0]))
    assert np.isclose(t[0], 3.0, atol=0.01) and t[1] < 2.1


def test_a_horizontal_bar_stays():
    """Documented limit: only upright things are looked past."""
    d = np.full((60, 60), 3.0)
    d[30:33, :] = 2.0
    assert not thin_in_front(d, 9)[0].any()
