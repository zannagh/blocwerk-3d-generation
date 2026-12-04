import numpy as np
import pytest

from scanpipe.facets import Facet
from scanpipe.webmesh_facets import removed_as_floor
from scanpipe.webmesh_floor import floor_triangles, kickboard


def facet(fid, origin, u, v, a1, b1):
    u, v = np.array(u, float), np.array(v, float)
    return Facet(fid, fid, np.array(origin, float), u, v, np.cross(u, v), 0.0, a1, 0.0, b1)


def leaning(fid, foot, degrees, a1=2.0, b1=2.0):
    """A wall starting `foot` m up at z = 0, overhanging by `degrees` from upright (negative: a slab)."""
    r = np.radians(degrees)
    return facet(fid, (0, foot, 0), (1, 0, 0), (0, np.cos(r), np.sin(r)), a1, b1)


KICK = facet("k", (0, 0, 0), (1, 0, 0), (0, 1, 0), 2.0, 0.4)  # upright, foot on the floor, facing +z


def level(x, y, z, width, depth):
    """A level surface facing up, from z out to z + depth, in small triangles."""
    nx, nz = max(int(width / 0.03), 2) + 1, max(int(depth / 0.03), 2) + 1
    V = np.array([(x + a, y, z + depth - d) for d in np.linspace(0, depth, nz) for a in np.linspace(0, width, nx)])
    i = np.arange(nx * nz).reshape(nz, nx)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    return V, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def dropped(mesh, facets=(KICK,)):
    return floor_triangles(*mesh, list(facets)).mean()


MAT = level(0.1, 0.2, 0.0, 1.6, 1.5)  # reaches from the kickboard 1.5 m into the room


def test_a_mat_is_removed_but_for_the_strip_against_the_wall():
    V, T = MAT
    gone = floor_triangles(V, T, [KICK])
    front = V[T].mean(1)[:, 2]
    assert gone[front > 0.06].all() and not gone[front < 0.04].any()


@pytest.mark.parametrize("width, height, depth", [(0.3, 0.25, 0.08), (0.3, 0.25, 0.10), (0.3, 0.30, 0.15),
                                                  (0.4, 0.10, 0.06)], ids=["8cm", "10cm", "15cm", "foot rail"])
def test_the_top_of_something_on_the_kickboard_stays(width, height, depth):
    assert dropped(level(0.4, height, 0.0, width, depth)) == 0


@pytest.mark.parametrize("foot, degrees", [(0.31, 45), (0.40, 45), (0.25, 0), (0.25, 15), (0.25, -15), (0.05, 45)])
@pytest.mark.parametrize("depth", [0.10, 0.15, 0.20])
def test_holds_and_volumes_at_the_lower_edge_of_a_wall_stay(foot, degrees, depth):
    wall = leaning("w", foot, degrees)
    assert dropped(level(0.5, min(foot - 0.02, 0.3) if foot > 0.1 else 0.2, 0.0, 0.25, depth), (KICK, wall)) == 0


def test_a_low_side_panel_taken_for_the_kickboard_takes_nothing_off_the_walls_beside_it():
    panel = facet("p", (3, 0, 0), (1, 0, 0), (0, 1, 0), 1.2, 0.4)
    tall = facet("t", (0, 0, 0), (1, 0, 0), (0, 1, 0), 2.0, 2.0)
    opposite = facet("o", (2, 0, 3.0), (-1, 0, 0), (0, 1, 0), 2.0, 2.0)
    assert kickboard([panel, tall, opposite]) is panel
    assert dropped(level(0.5, 0.2, 0.0, 0.3, 0.2), (panel, tall, opposite)) == 0
    assert dropped(level(0.5, 0.2, 2.8, 0.3, 0.2), (panel, tall, opposite)) == 0


def test_a_mat_in_front_of_a_second_kickboard_goes_too():
    second = facet("k2", (2.5, 0, 0), (1, 0, 0), (0, 1, 0), 2.0, 0.4)
    assert dropped(level(2.6, 0.2, 0.0, 1.5, 1.5), (KICK, second)) > 0.9


def test_a_small_separate_level_piece_far_from_the_wall_stays():
    assert dropped(level(0.5, 0.2, 0.8, 0.3, 0.3)) == 0


def test_plywood_and_markers_on_the_kickboard_stay():
    V = np.array([(0.1, 0.05, 0.005), (0.4, 0.05, 0.005), (0.1, 0.35, 0.005)])
    assert dropped((V, np.array([[0, 1, 2]]))) == 0


def test_a_large_level_surface_high_up_is_not_floor():
    assert dropped(level(0.1, 1.5, 0.0, 1.6, 1.5)) == 0


@pytest.mark.parametrize("bad", [facet("s", (0, 0, 0), (1, 0, 0), (0, 0.7, 0.714), 2.0, 0.4),
                                 facet("u", (0, 0.2, 0), (1, 0, 0), (0, 1, 0), 2.0, 0.3),
                                 facet("n", (0, 0, 0), (1, 0, 0), (0, 1, 0), 0.6, 0.4),
                                 facet("h", (0, 0, 0), (1, 0, 0), (0, 1, 0), 2.0, 2.0)],
                         ids=["leaning", "not on the floor", "narrow", "tall"])
def test_what_is_not_a_kickboard(bad):
    floor = facet("f", (5, 0, 0), (1, 0, 0), (0, 1, 0), 0.1, 2.0)  # sets the floor level, 5 m aside
    assert kickboard([bad, floor]) is None
    assert dropped(MAT, (bad, floor)) == 0


def test_what_is_removed_is_reported_per_facet():
    removed = removed_as_floor(*MAT, [KICK])
    assert set(removed) == {"k"} and removed["k"] > 0.2


def test_level_surface_reaching_less_than_45_cm_from_the_wall_stays_whatever_its_size():
    assert dropped(level(0.2, 0.2, 0.0, 1.2, 0.43)) == 0
    assert dropped(level(0.2, 0.2, 0.0, 1.2, 0.60)) > 0.7


def test_only_level_surface_goes():
    V, T = level(0.1, 0.2, 0.0, 1.6, 1.5)
    V = V.copy()
    V[:, 1] = 0.35 - 0.2 * V[:, 2] / 1.5  # still gentle: goes
    assert dropped((V, T)) > 0.8
    steep = level(0.1, 0.2, 0.0, 1.6, 0.9)[0].copy()
    steep[:, 1] = 0.35 - steep[:, 2] * 0.35 / 0.45  # 38 degrees: stays, though large and far reaching
    steep[:, 1] = np.maximum(steep[:, 1], -10)
    assert dropped((steep, level(0.1, 0.2, 0.0, 1.6, 0.9)[1])) == 0


def test_a_separate_ledge_does_not_go_with_the_mat():
    (V1, T1), (V2, T2) = level(0.1, 0.1, 0.0, 0.8, 1.5), level(1.2, 0.25, 0.0, 0.7, 0.3)
    V, T = np.concatenate([V1, V2]), np.concatenate([T1, T2 + len(V1)])
    gone = floor_triangles(V, T, [KICK])
    assert gone[:len(T1)].mean() > 0.8 and not gone[len(T1):].any()


def test_a_ledge_past_the_end_of_the_wall_counts_as_near_it():
    assert dropped(level(1.2, 0.2, 0.0, 0.9, 0.3)) == 0  # ends 10 cm beside the kickboard
    second = facet("k2", (2.15, 0, 0), (1, 0, 0), (0, 1, 0), 2.0, 0.4)
    assert dropped(level(1.6, 0.2, 0.0, 0.9, 0.3), (KICK, second)) == 0  # across a 15 cm gap


def test_surface_far_from_the_first_facet_but_on_another_one_stays():
    other = facet("o", (4, 0, 0), (1, 0, 0), (0, 1, 0), 2.0, 2.0)
    assert dropped(level(4.2, 0.2, 0.0, 1.2, 0.4), (KICK, other)) == 0
