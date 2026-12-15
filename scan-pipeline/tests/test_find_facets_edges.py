"""Where a wall found from its first scan ends: at a fold into another wall surface, into a plain room wall, ceiling or
floor, where it stops in front of open space, or where the scan stops (unsure). And the kickboard under the main wall.
Full plane search on made-up scans: only points that some keyframe saw are in them."""

import numpy as np
import pytest
import synthetic_wall as sw
from scanpipe.findfacets import beyond, document, edges, run, select

TILT = np.radians(20)
PANEL = {"origin": [0, .4, 0], "u": [1, 0, 0], "v": [0, np.cos(TILT), np.sin(TILT)]}  # 20 degrees overhang
WIDTH, LENGTH = 3.0, 2.6
TOP = np.array(PANEL["origin"]) + LENGTH * np.array(PANEL["v"])
KICK = {"origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, 1, 0]}
SEEN_DEG = 34.0  # what a keyframe's depth covers: wider than what edges.seen counts on


def cameras(xs, rng):
    """Keyframes along the wall at the given x, looking at the panel and the kickboard."""
    n = sw.frame(PANEL)[3]
    out = []
    for x in xs:
        for t in (.5, 1.3, 2.1):
            out += sw.cameras(sw.frame(PANEL)[0] + [x, 0, 0] + t * np.array(PANEL["v"]), n, 2, rng, 1.6, .1)
        out += sw.cameras([x, .2, 0], [0, 0, 1], 1, rng, 1.4, .1)
    return np.array(out)


def filmed(points, normals, c2w):
    """Only what some keyframe saw from the front, within 4 m."""
    centre, look = c2w[:, :3, 3], -c2w[:, :3, 2]
    keep = np.zeros(len(points), bool)
    for c, f in zip(centre, look):
        d = points - c
        dist = np.linalg.norm(d, axis=1)
        keep |= (dist < 4) & (d @ f > np.cos(np.radians(SEEN_DEG)) * dist) & ((d * normals).sum(1) < 0)
    return points[keep], normals[keep]


def scene(xs=np.arange(-.4, 3.5, .3), plain=None, side=False, seed=0, holds_top=2.5):
    """One 3 x 2.6 m panel over a kickboard, free-standing on a floor, with a mat against the kickboard's foot (it
    reads 12 mm forward in its lowest 5 cm). `plain`: 'corner' room wall at the right, 'flush' one in the panel's plane
    to the right (the panel is then vertical, one plane with the kickboard), or 'ceiling' on top. `side`: a side wall
    with holds on the left, from the floor to the panel and 1.2 m out into the room. `holds_top`: the panel's holds
    reach up to this height (m along the panel), above that it is bare."""
    rng = np.random.default_rng(seed)
    panel = {**PANEL, "v": [0, 1, 0]} if plain == "flush" else PANEL
    parts = [sw.patch(panel, (0, WIDTH), (0, LENGTH), rng), sw.bumps(panel, (.1, 2.9), (.1, holds_top), rng, 90),
             sw.patch(KICK, (0, WIDTH), (.05, .4), rng), sw.bumps(KICK, (.1, 2.9), (.1, .3), rng, 25, .03, .03),
             sw.patch({**KICK, "origin": [0, 0, .012]}, (0, WIDTH), (0, .05), rng),
             sw.patch({"origin": [-1, 0, 3], "u": [1, 0, 0], "v": [0, 0, -1]}, (0, WIDTH + 2), (0, 3), rng),
             sw.patch({"origin": [0, .05, 2], "u": [1, 0, 0], "v": [0, 0, -1]}, (0, WIDTH), (0, 1.99), rng)]
    c2w = [cameras(xs, rng)]
    if plain == "corner":  # faces -x, from the wall out into the room
        parts.append(sw.patch({"origin": [WIDTH, 0, -.2], "u": [0, 0, 1], "v": [0, 1, 0]}, (0, 2.5), (0, 3.2), rng))
        c2w.append(sw.cameras([WIDTH, 1.5, 1.2], [-1, 0, 0], 8, rng, 1.6, .3))
    if plain == "flush":
        parts.append(sw.patch({**panel, "origin": [WIDTH, 0, 0]}, (0, 2.5), (0, 3.4), rng))
    if plain == "ceiling":  # faces down, from the panel's top out into the room
        parts.append(sw.patch({"origin": [-1, TOP[1], TOP[2]], "u": [1, 0, 0], "v": [0, 0, 1]}, (0, WIDTH + 2),
                              (-.1, 2.5), rng))
        c2w.append(sw.cameras(TOP + [1.5, 0, .6], [0, -1, .3], 8, rng, 1.6, .3))  # not straight up: a pose needs a horizon
    if side:  # faces +x
        wall = {"origin": [0, 0, 0], "u": [0, 0, -1], "v": [0, 1, 0]}
        front = lambda t: np.maximum(t - .4, 0) * np.tan(TILT)  # the panel's z at height t
        out = lambda s, t: (-s >= front(t)) & (-s < front(t) + 1.2)  # 1.2 m out from the panel
        parts += [sw.patch(wall, (-2.2, 0), (0, TOP[1]), rng, keep=out),
                  sw.bumps(wall, (-1.1, -.45), (.5, 1.6), rng, 50, .04, .04)]
        c2w.append(sw.cameras([0, 1.4, .8], [1, 0, 0], 12, rng, 1.6, .3))
    c2w = np.concatenate(c2w)
    points, normals = (np.concatenate(x) for x in zip(*parts))
    return (*filmed(points, normals, c2w), c2w)


def find(**kw):
    choice = run.find_surfaces(*scene(**kw))
    M = document.world_frame(choice.kept[0])
    kept = document.number(choice.kept, M)
    return choice, kept, document.build(kept, M, choice.unsure, choice.left_out)


def PANEL_LOCAL(x):
    """Along, up and out of the true panel, from its bottom-left corner."""
    o, u, v, n = sw.frame(PANEL)
    return (x - o) @ u, (x - o) @ v, (x - o) @ n


def corners(s):
    return s.c + s.polygon[:, :1] * s.u + s.polygon[:, 1:] * s.v


def right_side(s):
    """A world point in the middle of the outline's right end."""
    box = s.box()
    return s.c + box[1] * s.u + (box[2] + box[3]) / 2 * s.v


def edge_at(s, point):
    """The outline edge nearest to a world point."""
    a, b, _ = s.local(np.asarray(point, float))
    def dist(e):
        d = e["to"] - e["from"]
        t = np.clip((np.array([a, b]) - e["from"]) @ d / (d @ d), 0, 1)
        return np.linalg.norm(e["from"] + t * d - [a, b])
    return min(s.edges, key=dist)


@pytest.fixture(scope="module")
def free():
    return find()


def test_one_panel_and_kickboard_are_found_and_named(free):
    _, kept, doc = free
    assert [s["name"] for s in doc["segments"]] == ["Main surface", "Kickboard"]
    assert kept[1].kickboard and not kept[0].kickboard


def test_outlines_are_within_3_cm(free):
    _, (main, kick), _ = free
    a, b, _ = PANEL_LOCAL(corners(main))
    for x, want in ((a.min(), 0), (a.max(), WIDTH), (b.min(), 0), (b.max(), LENGTH)):
        assert x == pytest.approx(want, abs=.03)
    x, y = corners(kick)[:, 0], corners(kick)[:, 1]
    for got, want in ((x.min(), 0), (x.max(), WIDTH), (y.min(), 0), (y.max(), .4)):
        assert got == pytest.approx(want, abs=.03)


def test_the_kickboard_plane_leaves_the_mat_band_out(free):
    kick = free[1][1]
    assert np.degrees(np.arccos(kick.n @ [0, 0, 1])) < 0.1  # 0.25 with the band in
    assert abs(kick.local(np.array([1.5, .05, 0]))[2]) < 0.0005  # 0.8 mm with the band in


def test_a_free_standing_wall_ends_where_it_stops_and_at_its_folds(free):
    _, (main, kick), doc = free
    assert edge_at(main, [1.5, .4, 0])["kind"] == edges.FOLD and edge_at(main, [1.5, .4, 0])["neighbour"] is kick
    for p in ([0, 1.6, .4], [WIDTH, 1.6, .4], TOP + [1.5, 0, 0]):
        assert edge_at(main, p)["kind"] == edges.JUMP
    assert edge_at(kick, [1.5, .4, 0])["neighbour"] is main
    assert edge_at(kick, [1.5, 0, 0])["kind"] == edges.PLAIN  # the floor
    assert all(e["sure"] for e in doc["quality"]["scan"]["edges"])
    assert {e["neighbour"] for e in doc["quality"]["scan"]["edges"] if e["kind"] == edges.FOLD} == {"0", "1"}
    assert not [w for w in doc["quality"]["checks"]["warnings"] if "scan stops" in w]


def test_where_nobody_filmed_the_edge_is_unsure():
    _, (main, kick), doc = find(xs=np.arange(-.4, 1.7, .3))
    assert edge_at(main, [0, 1.6, .4])["kind"] == edges.JUMP
    assert edge_at(main, right_side(main))["kind"] == edges.SCAN_END
    assert edge_at(kick, right_side(kick))["kind"] == edges.SCAN_END
    ends = [e for e in doc["quality"]["scan"]["edges"] if e["kind"] == edges.SCAN_END]
    assert {e["facet"] for e in ends} == {"0", "1"} and not any(e["sure"] for e in ends)
    assert [w for w in doc["quality"]["checks"]["warnings"] if w.startswith("surface 0: the scan stops along")]


@pytest.mark.parametrize("plain", ["corner", "ceiling"])
def test_a_plain_room_wall_or_ceiling_at_a_fold_is_left_out_and_ends_the_outline(plain):
    choice, (main, _), _ = find(plain=plain)
    assert len(choice.kept) == 2 and not choice.unsure and choice.beside
    assert select.PLAIN in [x["reason"] for x in choice.left_out]
    if plain == "ceiling":
        assert corners(main)[:, 1].max() == pytest.approx(TOP[1], abs=.03)
        assert edge_at(main, TOP + [1.5, 0, 0])["kind"] == edges.PLAIN
    else:
        assert corners(main)[:, 0].max() == pytest.approx(WIDTH, abs=.03)
        assert edge_at(main, right_side(main))["kind"] == edges.PLAIN


def test_a_room_wall_in_the_panel_plane_is_unsure_not_left_out():
    """No fold to end at: it may be climbing wall, so a person decides (it is not plain: nothing folds away)."""
    choice, (main,), _ = find(plain="flush", xs=np.arange(-.4, 5.6, .3))
    assert choice.unsure and not choice.beside and select.PLAIN not in [x["reason"] for x in choice.left_out]
    assert all(why in select.PLAIN_CANDIDATES for _, why in choice.unsure)


def test_a_bare_top_above_the_holds_stays_unsure_and_no_edge_is_called_plain():
    """A panel 3 x 2.6 m with holds only up to 1.4 m: the bare top is the panel's own plane, not a plain wall. It is
    asked about, not left out; no outline edge of the panel meets a plain surface."""
    choice, (main, *_), _ = find(holds_top=1.4)
    assert [why for _, why in choice.unsure] == [select.BEYOND] and choice.unsure[0][0].area > 2
    assert not choice.beside and select.PLAIN not in [x["reason"] for x in choice.left_out]
    assert edges.PLAIN not in [e["kind"] for e in main.edges]


def test_a_side_wall_with_holds_is_kept_and_folds_into_the_panel():
    choice, kept, doc = find(side=True)
    main, side = kept[0], next(s for s in kept if abs(s.n[0]) > .9)
    assert len(kept) == 3 and [s["name"] for s in doc["segments"]].count("Kickboard") == 1
    assert edge_at(main, [0, 1.6, .4])["neighbour"] is side
    assert edge_at(side, [0, 1.6, .4])["neighbour"] is main
    assert corners(main)[:, 0].min() == pytest.approx(0, abs=.03)
