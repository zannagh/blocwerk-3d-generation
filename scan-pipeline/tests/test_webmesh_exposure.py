import numpy as np

from scanpipe import webmesh_exposure as e
from scanpipe.facets import Facet


def facet(fid, x0):
    """A 1 x 1 m facet in the plane z = 0, starting at x0."""
    u, v = np.array((1.0, 0, 0)), np.array((0, 1.0, 0))
    return Facet(fid, fid, np.array((x0, 0, 0.0)), u, v, np.cross(u, v), -0.05, 1.05, 0.0, 1.0)


def wall():
    """Two facets side by side with a shared column of vertices at x = 1, and a triangle each side."""
    y = np.linspace(0.02, 0.98, 60)
    seam = np.stack([np.ones_like(y), y, np.zeros_like(y)], 1)
    V = np.concatenate([seam, [(0.2, 0.5, 0), (1.8, 0.5, 0)]])
    left = [(i, i + 1, 60) for i in range(59)]
    right = [(i, 61, i + 1) for i in range(59)]
    return V, np.array(left + right), np.repeat([0, 1], 59)


WOOD = np.array((100.0, 135.0, 170.0))  # BGR of plywood


def flat(factor, tint=(1, 1, 1)):
    return (np.ones((200, 220, 3)) * WOOD * factor * np.array(tint)).astype(np.uint8)


def test_a_brighter_side_facet_is_brought_to_the_main_one_and_the_main_one_is_untouched():
    main, side = flat(1.0), flat(1.25, (0.95, 1.0, 1.05))
    out, gains = e.match([main, side], [facet("0", 0), facet("1", 1)], *wall())
    assert out[0] is main
    assert np.abs(out[1].mean((0, 1)) - WOOD).max() < 3
    assert (gains[1] < 0.8).all() and (gains[0] == 1).all()


def test_holds_beside_the_seam_do_not_count_as_plywood():
    side = flat(1.25)
    side[20:60, :40] = side[110:150, :40] = (200, 80, 20)  # blue holds at the seam
    out, _ = e.match([flat(1.0), side], [facet("0", 0), facet("1", 1)], *wall())
    assert np.abs(out[1][:, 100:].mean((0, 1)) - WOOD).max() < 3


def test_what_the_gain_leaves_at_the_seam_fades_out_with_distance():
    f = facet("1", 1)
    y = np.linspace(0.02, 0.98, 60)
    points = np.stack([np.ones_like(y), y, np.zeros_like(y)], 1)
    field = e.seam_field(f, points, np.full((60, 3), 0.3), reach=0.5)
    row = field[25, :, 0]
    assert abs(row[3] - 0.3) < 0.02 and row[-1] == 0 and row[3] > row[15] > 0


def test_unseen_black_stays_black_and_untouched_facets_keep_their_exposure():
    image = flat(1.0)
    image[:20] = 0
    out = e.corrected(image, np.log([0.5, 0.5, 0.5]), np.zeros((50, 55, 3), np.float32))
    assert out[:20].max() == 0 and out[50:].max() < WOOD.max()
    assert (e.solve_gains({}, 3) == 0).all()
