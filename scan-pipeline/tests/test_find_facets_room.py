"""A room wall in the climbing wall's plane, with a radiator on it: never part of the model without a person deciding.
Full plane search on made-up points."""

import numpy as np
import pytest
import synthetic_wall as sw
from scanpipe.findfacets import regions, run, select

WALL = {"origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, 1, 0]}  # faces +z


def scene(gap, radiator=True, seed=0):
    """A 4 x 3 m climbing wall with holds; a 3 m room wall to its right in the same plane, `gap` metres away."""
    rng = np.random.default_rng(seed)
    x0 = 4 + gap
    room = {**WALL, "origin": [x0, 0, 0]}
    parts = [sw.patch(WALL, (0, 4), (0, 3), rng), sw.bumps(WALL, (.1, 3.9), (.1, 2.9), rng, 150),
             sw.patch(room, (0, 3), (0, 3), rng),
             sw.patch({"origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, 0, -1]}, (0, 7.5), (-3, 0), rng)]
    if radiator:
        front = {**WALL, "origin": [x0 + .9, 0, .1]}
        top = {"origin": [x0 + .9, .75, .1], "u": [1, 0, 0], "v": [0, 0, -1]}
        parts += [sw.patch(front, (0, 1.2), (.15, .75), rng), sw.patch(top, (0, 1.2), (0, .1), rng)]
    c2w = sw.cameras([2, 1.5, 0], [0, 0, 1], 60, rng) + sw.cameras([x0 + 1.5, 1.2, 0], [0, 0, 1], 10, rng, 1.8, .4)
    return np.concatenate([p for p, _ in parts]), np.concatenate([n for _, n in parts]), np.array(c2w)


def covers(s, x, y):
    """Whether the surface's outline covers the wall-plane point (x, y)."""
    a, b, _ = s.local(np.array([x, y, 0.0]))
    p = s.polygon
    inside = True
    for k in range(len(p)):
        e, f = p[k], p[(k + 1) % len(p)]
        inside &= (f[0] - e[0]) * (b - e[1]) - (f[1] - e[1]) * (a - e[0]) >= -1e-9
    return bool(inside)


@pytest.mark.parametrize("gap", [0.0, 0.2, 0.38])
def test_a_room_wall_with_a_radiator_is_unsure_at_any_gap(gap):
    choice = run.find_surfaces(*scene(gap))
    main = choice.kept[0]
    assert covers(main, 2, 1.5) and not covers(main, 4 + gap + 1.5, 1.5)
    assert all(not covers(s, 4 + gap + 1.5, 1.5) for s in choice.kept if s.n[2] > 0.9)
    room = [(s, why) for s, why in choice.unsure if covers(s, 4 + gap + 1.5, 2.5)]
    assert room and room[0][1] in (select.ACROSS, select.BEYOND)
    assert main.area == pytest.approx(12, abs=1.2)


def test_holds_close_together_count_and_a_solid_block_does_not():
    relief = np.zeros((60, 60), np.uint8)
    relief[5:25:2, 5:25] = 1  # holds so close that their relief touches: one lacy patch
    relief[35:55, 35:55] = 1  # a 0.6 m block: a radiator front
    c = regions.hold_centres(relief)
    assert ((c[:, 0] < 30) & (c[:, 1] < 30)).sum() == relief[:30, :30].sum()
    assert not ((c[:, 0] > 30) & (c[:, 1] > 30)).any()
