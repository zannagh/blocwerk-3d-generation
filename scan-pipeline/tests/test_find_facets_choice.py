"""Which surfaces are kept, unsure or left out, and where outlines are cut. Surfaces are built directly (no plane search)."""

import cv2
import numpy as np
import pytest
import synthetic_wall as sw
from scanpipe.findfacets import document, folds, regions, select
from scanpipe.findfacets.surface import Surface

KEYFRAMES = 100


def lean(deg, x0=0.0, y0=0.4, z0=0.0):
    a = np.radians(deg)
    return {"origin": [x0, y0, z0], "u": [1, 0, 0], "v": [0, np.cos(a), np.sin(a)]}


def top_of(plane, length):
    return np.array(plane["origin"]) + length * np.array(plane["v"])


def surface(plane, a, b, views=40, relief=0.3, seed=0, density=1500) -> Surface:
    p, _ = sw.patch(plane, a, b, np.random.default_rng(seed), density)
    s = regions.measure(Surface.of(p.mean(0), sw.frame(plane)[3], p), p)
    s.views, s.relief = views, relief
    return s


def choose(*surfaces):
    return select.choose(list(surfaces), KEYFRAMES)


def is_in(s, items):
    return any(s is x for x in items)


@pytest.mark.parametrize("second", [44, 43, 42, 41, 40, 37, 35, 33, 30, 10])
def test_neighbour_with_a_slightly_different_lean_is_kept(second):
    low = surface(lean(45), (0, 4), (0, 2))
    up = surface({**lean(second), "origin": top_of(lean(45), 2)}, (0, 4), (0, 3), seed=1)
    assert len(choose(low, up).kept) == 2


@pytest.mark.parametrize("turn", [5, 8, 12, 20])
def test_neighbour_turned_a_little_in_plan_is_kept(turn):
    t = np.radians(turn)
    flat = surface(lean(0), (0, 3), (0, 3))
    side = surface({"origin": [3, .4, 0], "u": [np.cos(t), 0, np.sin(t)], "v": [0, 1, 0]}, (0, 2), (0, 3), seed=1)
    assert len(choose(flat, side).kept) == 2


@pytest.mark.parametrize("gap", [0.0, 0.04])
def test_panels_of_one_plane_with_a_narrow_gap_are_both_kept(gap):
    a, b = surface(lean(45), (0, 3), (0, 3)), surface(lean(45), (3 + gap, 5), (0, 3), seed=1)
    assert len(choose(a, b).kept) == 2


@pytest.mark.parametrize("gap", [0.07, 0.15, 0.30])
def test_a_panel_across_a_wider_gap_is_unsure_whatever_its_holds(gap):
    a = surface(lean(45), (0, 3), (0, 3), relief=.5)
    b = surface(lean(45), (3 + gap, 5), (0, 3), views=30, relief=.5, seed=1)
    found = choose(a, b)
    assert found.kept == [a] and [(s is b, why) for s, why in found.unsure] == [(True, select.ACROSS)]


def test_a_far_panel_of_one_plane_is_unsure_not_lost():
    a, b = surface(lean(45), (0, 3), (0, 3)), surface(lean(45), (4, 6), (0, 2), views=10, seed=1)
    assert is_in(b, [s for s, _ in choose(a, b).unsure])


def test_a_parallel_surface_set_back_beside_the_wall_is_unsure():
    a = surface(lean(0), (0, 4), (0, 3))
    b = surface(lean(0, 4.02, z0=-.1), (0, 2), (0, 2), views=10, seed=1)
    found = choose(a, b)
    assert not is_in(b, found.kept) and is_in(b, [s for s, _ in found.unsure])


def test_the_filmed_wall_with_holds_is_the_main_wall_not_the_biggest_one():
    wall = surface(lean(45), (0, 3.2), (0, 2.4), views=40, relief=.4)
    room = surface(lean(0, -8, z0=-2), (0, 6), (0, 2.6), views=9, relief=.04, seed=1)
    found = choose(room, wall)
    assert found.kept[0] is wall and is_in(room, [s for s, _ in found.unsure])


def test_two_walls_that_could_both_be_meant_are_refused():
    one, two = surface(lean(45), (0, 3), (0, 3)), surface(lean(20, 8), (0, 3), (0, 3), views=35, seed=1)
    with pytest.raises(RuntimeError, match="two separate surfaces"):
        choose(one, two)


def test_a_big_stepped_out_panel_is_unsure_and_a_volume_is_not():
    n = sw.frame(lean(45))[3]
    wall = surface(lean(45), (0, 4), (0, 3))
    panel = surface({**lean(45), "origin": np.array([0, .4, 0]) + .25 * n}, (1, 2.8), (.5, 1.8), seed=1)
    volume = surface({**lean(45), "origin": np.array([0, .4, 0]) + .15 * n}, (3, 3.6), (1, 1.6), seed=2)
    found = choose(wall, panel, volume)
    assert [s for s, _ in found.unsure][0] is panel
    assert [x["reason"] for x in found.left_out] == ["in front of a bigger surface"]


def test_a_joined_surface_hardly_filmed_is_unsure():
    wall = surface(lean(45), (0, 4), (0, 3))
    side = surface({"origin": [0, .4, 0], "u": [0, 0, -1], "v": [0, 1, 0]}, (-2, 0), (0, 2), views=0)
    found = choose(wall, side)
    assert found.kept == [wall] and found.unsure[0][1] == "hardly filmed"


def test_a_joined_surface_without_holds_is_a_plain_wall_and_left_out():
    wall = surface(lean(45), (0, 4), (0, 3))
    side = surface({"origin": [0, .4, 0], "u": [0, 0, -1], "v": [0, 1, 0]}, (-2, 0), (0, 2), relief=0.0)
    found = select.set_beside(choose(wall, side), lambda s: s.relief)
    assert found.kept == [wall] and not found.unsure and found.beside == [side]
    assert [x["reason"] for x in found.left_out] == [select.PLAIN]


@pytest.mark.parametrize("fold,plain", [(0, False), (10, False), (14, False), (20, True), (90, True)])
def test_a_surface_without_holds_is_plain_only_where_it_folds_away_by_15_degrees_or_more(fold, plain):
    wall = surface(lean(45), (0, 4), (0, 2))
    top = surface({**lean(45 + fold), "origin": top_of(lean(45), 2)}, (0, 4), (0, 2), relief=0.0, seed=1)
    found = select.set_beside(choose(wall, top), lambda s: s.relief)
    assert found.kept == [wall]
    assert (found.beside == [top]) is plain
    assert bool(found.unsure) is not plain


def test_a_plain_surface_elsewhere_stays_unsure():
    wall, far = surface(lean(45), (0, 4), (0, 3)), surface(lean(0, 9), (0, 2), (0, 2), relief=0.0, seed=1)
    found = select.set_beside(choose(wall, far), lambda s: s.relief)
    assert not found.beside and found.unsure[0][1] == "no holds"


def test_a_surface_elsewhere_in_the_room_is_not_kept():
    wall, far = surface(lean(45), (0, 4), (0, 3)), surface(lean(0, 9), (0, 1), (0, 1), views=10, seed=1)
    assert choose(wall, far).kept == [wall]


def fin(height):
    """A side fin of 0.6 m that stands on the wall at x = 0.5."""
    return {"origin": [.5, .4, 0], "u": [0, 0, -1], "v": [0, 1, 0]}, (-0.6, 0), (0, height)


def inside(s, a, b):
    return cv2.pointPolygonTest(s.polygon.astype(np.float32).reshape(-1, 1, 2), (float(a), float(b)), False) >= 0


def at(s, point):
    a, b, _ = s.local(np.array(point, float))
    return a, b


def test_a_short_fin_does_not_cut_the_wall_behind_it():
    wall = surface(lean(0), (0, 4), (0, 3))
    folds.cut([wall, surface(*fin(1.2), seed=1)])
    assert inside(wall, *at(wall, [.1, 3.0, 0])) and inside(wall, *at(wall, [.1, .8, 0]))
    assert any("not cut there" in n for n in wall.notes)


def test_even_a_tall_fin_does_not_take_wall_away():
    wall = surface(lean(0), (0, 4), (0, 3))
    folds.cut([wall, surface(*fin(3.0), seed=1)])
    assert inside(wall, *at(wall, [.1, 2, 0]))
    assert "goes on" in wall.notes[0]


def test_a_sliver_past_a_full_length_neighbour_is_cut():
    wall = surface(lean(0), (0, 4), (0, 3))
    side = surface({"origin": [.06, .4, 0], "u": [0, 0, -1], "v": [0, 1, 0]}, (-1, 0), (0, 3), seed=1)
    folds.cut([wall, side])
    assert (wall.c + wall.polygon[:, :1] * wall.u + wall.polygon[:, 1:] * wall.v)[:, 0].min() == pytest.approx(.06, abs=.02)
    assert wall.notes == []


def test_a_sliver_past_a_short_neighbour_is_not_cut():
    wall = surface(lean(0), (0, 4), (0, 3))
    side = surface({"origin": [.06, .4, 0], "u": [0, 0, -1], "v": [0, 1, 0]}, (-1, 0), (0, 1.2), seed=1)
    folds.cut([wall, side])
    assert inside(wall, *at(wall, [.03, 2.8, 0]))


def test_an_outline_that_covers_other_things_says_so():
    low, _ = sw.patch(lean(0), (0, 4), (0, 1.2), np.random.default_rng(0), 1500)
    high, _ = sw.patch(lean(0), (0, 1.2), (1.2, 4), np.random.default_rng(1), 1500)
    p = np.concatenate([low, high])
    s = regions.measure(Surface.of(p.mean(0), np.array([0., 0, 1]), p), p)
    folds.cut([s])
    assert any("not this surface" in n for n in s.notes)


def test_unsure_surfaces_are_in_the_document_in_full():
    wall, far = surface(lean(45), (0, 4), (0, 3)), surface(lean(45), (5, 7), (0, 2), views=10, seed=1)
    found = choose(wall, far)
    folds.cut(found.kept)
    far.polygon = regions.outline(far.solid)
    doc = document.build(found.kept, document.world_frame(wall), found.unsure, found.left_out)
    entry = doc["quality"]["scan"]["unsure"][0]
    assert entry["facet"]["id"] == "u0" and entry["facet"]["extentMm"]["aMax"] == pytest.approx(2000, abs=80)
    assert len(doc["segments"]) == 1 and "not sure if wall" in doc["quality"]["checks"]["warnings"][0]


def test_yaw_is_positive_for_a_wall_on_the_viewers_left():
    wall = surface(lean(0), (0, 4), (0, 3))
    left = surface({"origin": [0, .4, 0], "u": [0, 0, -1], "v": [0, 1, 0]}, (-2, 0), (0, 2), seed=1)
    folds.cut([wall, left])
    doc = document.build([wall, left], document.world_frame(wall))
    assert doc["segments"][1]["facets"][0]["yawDeg"] == pytest.approx(90, abs=1)


def test_outline_is_in_millimetres_from_the_extent_corner():
    wall = surface(lean(0), (0, 4), (0, 3))
    folds.cut([wall])
    f = document.build([wall], document.world_frame(wall))["segments"][0]["facets"][0]
    poly = np.array(f["outlineMm"])
    assert poly.max(0) == pytest.approx([4000, 3000], abs=80) and poly.min(0) == pytest.approx([0, 0], abs=1)


@pytest.mark.parametrize("gap", [0.0, 0.1, 0.2, 0.38])
def test_a_room_wall_in_the_walls_plane_is_unsure_not_joined(gap):
    wall = surface(lean(0), (0, 4), (0, 3))
    room = surface(lean(0), (4 + gap, 7), (0, 3), views=8, relief=0.03, seed=1)
    corner = surface({"origin": [7 + gap, .4, 0], "u": [0, 0, 1], "v": [0, 1, 0]}, (0, 2), (0, 3), views=8, relief=.03, seed=2)
    found = choose(wall, room, corner)
    assert found.kept == [wall]
    assert is_in(room, [s for s, _ in found.unsure])


def test_score_needs_views_and_holds():
    s = surface(lean(45), (0, 3), (0, 3))
    full = select.score(s, KEYFRAMES)
    s.views = 0
    assert full > 0 and select.score(s, KEYFRAMES) == 0
    s.views, s.relief = 40, 0
    assert select.score(s, KEYFRAMES) == 0


def test_touching_at_a_corner_is_not_joining():
    wall = surface(lean(0), (0, 3), (0, 3))
    side = surface({"origin": [3.05, 3.4, 0], "u": [0, 0, 1], "v": [0, 1, 0]}, (0, 2), (0, 2), seed=1)
    assert not select.joins(side, wall)


def test_the_outline_ends_exactly_at_the_fold():
    wall = surface(lean(0), (0, 4), (0, 3))
    side = surface({"origin": [.07, .4, 0], "u": [0, 0, -1], "v": [0, 1, 0]}, (-1, 0), (0, 3), seed=1)
    folds.cut([wall, side])
    x = (wall.c + wall.polygon[:, :1] * wall.u + wall.polygon[:, 1:] * wall.v)[:, 0]
    assert x.min() == pytest.approx(.07, abs=.004)
