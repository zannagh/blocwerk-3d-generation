import numpy as np

from scanpipe.facets import Facet
from scanpipe.webmesh_facets import removed_as_floor
from scanpipe.webmesh_floor import floor_triangles, kickboard


def facet(fid, origin, u, v, a1, b1):
    u, v = np.array(u, float), np.array(v, float)
    return Facet(fid, fid, np.array(origin, float), u, v, np.cross(u, v), 0.0, a1, 0.0, b1)


KICK = facet("k", (0, 0, 0), (1, 0, 0), (0, 1, 0), 2.0, 0.4)  # upright, foot on the floor, facing +z


def level(x, y, z, size):
    """A horizontal square facing up, made of small triangles."""
    n = 6
    s = np.linspace(0, size, n)
    V = np.array([(x + a, y, z - b) for b in s for a in s])
    i = np.arange(n * n).reshape(n, n)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    return V, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def dropped(V, T):
    return floor_triangles(V, T, [KICK]).mean()


def test_a_mat_in_front_of_the_kickboard_is_floor():
    assert dropped(*level(0.2, 0.2, 0.45, 0.3)) == 1.0


def test_a_mat_touching_the_kickboard_is_floor():
    V, T = level(0.2, 0.06, 0.08, 0.08 * 2)  # reaches the plane, 0.026 m2
    assert dropped(V, T) == 1.0


def test_the_upper_side_of_a_kickboard_hold_stays():
    assert dropped(*level(0.5, 0.2, 0.05, 0.05)) == 0.0


def test_plywood_and_markers_on_the_kickboard_stay():
    V = np.array([(0.1, 0.05, 0.005), (0.4, 0.05, 0.005), (0.1, 0.35, 0.005)])
    assert dropped(V, np.array([[0, 1, 2]])) == 0.0


def test_a_large_level_surface_high_up_is_not_floor():
    assert dropped(*level(0.2, 1.5, 0.45, 0.3)) == 0.0


TALL = facet("w", (0, 0, 0), (1, 0, 0), (0, 1, 0), 2.0, 2.0)  # an upright wall down to the floor: no kickboard


def test_without_a_kickboard_volumes_near_the_floor_stay():
    assert kickboard([TALL]) is None
    face = np.array([(0.5, 0.1, 0.10), (0.7, 0.1, 0.10), (0.5, 0.3, 0.10)])  # a volume face 10 cm out
    assert not floor_triangles(face, np.array([[0, 1, 2]]), [TALL]).any()
    assert not floor_triangles(*level(0.3, 0.25, 0.12, 0.25), [TALL]).any()  # the top of a ledge


def test_only_the_zone_in_front_of_the_kickboard_is_filtered():
    V, T = level(2.4, 0.1, 0.45, 0.3)  # beside the kickboard
    assert not floor_triangles(V, T, [KICK]).any()


def test_what_the_overhanging_wall_starts_at_limits_the_zone():
    n = np.array((0.0, -0.7071, 0.7071))
    main = Facet("m", "m", np.array((0.0, 0.25, 0.0)), np.array((1.0, 0, 0)), np.array((0.0, 0.7071, 0.7071)), n,
                 0.0, 2.0, 0.0, 2.0)
    assert dropped_with([KICK, main], level(0.2, 0.3, 0.45, 0.3)) == 0.0
    assert dropped_with([KICK, main], level(0.2, 0.2, 0.45, 0.3)) == 1.0


def dropped_with(facets, mesh):
    return floor_triangles(*mesh, facets).mean()


def test_what_is_removed_is_reported_per_facet():
    V, T = level(0.2, 0.2, 0.2, 0.15)
    assert removed_as_floor(V, T, [KICK]) == {"k": 0.02}
