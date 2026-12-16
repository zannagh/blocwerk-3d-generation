"""Placing a wall model by its known holds: a start that slid along the wall is pulled back, bad input refused."""

import numpy as np
import pytest
import synthetic_holds as sh
from scanpipe.facets import facets_of
from scanpipe.placing import hold_fit, hold_match, hold_relief, known_holds
from scanpipe.placing.refusal import PlacementRefused
from scanpipe.placing.similarity import apply, parts
from scipy.spatial.transform import Rotation

ROOM = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])  # model z up -> scan y up
TURN = Rotation.from_euler("y", 37, degrees=True).as_matrix()


def similarity(scale=0.995, R=TURN @ ROOM, t=(2, 0.3, -4)) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = scale * R, t
    return M


T = similarity()
MAIN = facets_of(sh.document())[0]


def slid(M, along_mm=20.0, up_mm=12.0, off_mm=1.5, turn_deg=0.2) -> np.ndarray:
    """M after a start that slid along the main wall, turned a little in its plane and sits a little off it."""
    D = np.eye(4)
    D[:3, :3] = Rotation.from_rotvec(np.radians(turn_deg) * MAIN.n).as_matrix()
    centre = MAIN.point((MAIN.a0 + MAIN.a1) / 2, (MAIN.b0 + MAIN.b1) / 2)
    D[:3, 3] = centre - D[:3, :3] @ centre + (along_mm * MAIN.u + up_mm * MAIN.v + off_mm * MAIN.n) / 1000
    return M @ D


def error_mm(M_found, M_true) -> float:
    """Largest distance on the main wall between the found and the true placement."""
    a, b = np.meshgrid(np.linspace(MAIN.a0, MAIN.a1, 5), np.linspace(MAIN.b0, MAIN.b1, 5))
    x = MAIN.point(a.ravel(), b.ravel())
    return float(np.linalg.norm(apply(M_found, x) - apply(M_true, x), axis=1).max() * 1000)


@pytest.fixture(scope="module")
def wall():
    return sh.holds()


@pytest.fixture(scope="module")
def scanned(wall):
    return hold_fit.Scan(*sh.scan(T, wall))


def place(scan, known_doc, start):
    return hold_fit.fit(sh.document(), known_holds.parse(known_doc), scan, start)


def test_a_two_centimetre_slide_along_the_wall_is_undone(wall, scanned):
    start = slid(T)
    assert error_mm(start, T) > 20
    M, numbers = place(scanned, sh.known(wall), start)
    assert error_mm(M, T) < 3
    assert parts(M)[0] == pytest.approx(0.995, abs=1e-3)
    assert numbers["left_out_in_plane_mm_p50_p90_max"][1] < 8
    assert numbers["main_holds_matched"] >= 80 and numbers["holds_matched_per_facet"]["1"] >= 10


def test_moved_and_unknown_holds_do_not_pull_the_placement(wall):
    rng = np.random.default_rng(7)
    moved = {k: v.copy() for k, v in wall.items()}
    moved["0"][:8, :2] += rng.choice([-0.1, 0.1], (8, 2))  # set again elsewhere since the generation
    doc = sh.known(wall)
    doc["items"] += [{"id": f"gone-{k}", "facet": "0", "aMm": a, "bMm": b} for k, (a, b) in
                     enumerate(rng.uniform([300, 300], [4700, 3200], (8, 2)))]  # holds taken off the wall
    M, _ = place(hold_fit.Scan(*sh.scan(T, moved, seed=3)), doc, slid(T, along_mm=-18, up_mm=-15))
    assert error_mm(M, T) < 3


def test_hold_relief_finds_the_domes_where_they_are(wall):
    points = sh.surface(MAIN, wall["0"], np.random.default_rng(0))
    found = hold_relief.find(points, MAIN)
    pairs = hold_match.pairs(wall["0"][:, :2], found.ab, 0.01)
    assert len(pairs) >= 0.95 * len(wall["0"])
    off = np.linalg.norm(wall["0"][pairs[:, 0], :2] - found.ab[pairs[:, 1]], axis=1)
    assert np.median(off) < 0.002


def test_the_vote_finds_the_slide_and_its_lead():
    rng = np.random.default_rng(0)
    known = rng.uniform(0, 4, (60, 2))
    found = np.r_[known[:50] + [0.019, -0.011] + rng.normal(0, 0.002, (50, 2)), rng.uniform(0, 4, (20, 2))]
    s, support, rival = hold_match.shift(known, found)
    assert np.allclose(s, [0.019, -0.011], atol=0.003)
    assert support > 30 and rival < support / 3


@pytest.mark.parametrize("name,change,reason", [
    ("too few holds", lambda doc: {**doc, "items": doc["items"][:10]}, "holds with a position on its facets"),
    ("no facet positions", lambda doc: {**doc, "items": [{**i, "facet": None} for i in doc["items"]]},
     "holds with a position on its facets"),
    ("another wall's holds", lambda doc: sh.known(sh.holds(seed=5)), "line up"),
])
def test_bad_holds_are_refused(wall, scanned, name, change, reason):
    with pytest.raises(PlacementRefused) as refused:
        place(scanned, change(sh.known(wall)), slid(T))
    assert reason in " ".join(refused.value.reasons), name


def test_a_size_off_by_three_percent_is_placed_at_that_size(wall):
    """The size is the ICP start's; the holds do not judge it (the size report does)."""
    S = similarity(scale=1.03)
    M, numbers = place(hold_fit.Scan(*sh.scan(S, wall)), sh.known(wall), slid(S))  # the sized ICP start found that size
    assert parts(M)[0] == pytest.approx(1.03, abs=1e-6) and numbers["warnings"] == []
    assert error_mm(M, S) < 3


def test_known_holds_skip_entries_without_a_position():
    holds = known_holds.parse({"generation": 3, "items": [
        {"id": "a", "facet": "0", "aMm": 100, "bMm": 200, "widthMm": None},
        {"id": "b", "facet": 5, "aMm": 1.5, "bMm": 2, "widthMm": 60, "heightMm": 40},
        {"id": "c", "facet": "0", "aMm": None, "bMm": 2},
        {"id": "d", "aMm": 1, "bMm": 2},
        "junk"]})
    assert holds.ids == ["a", "b"] and holds.skipped == 3 and holds.generation == 3
    assert list(holds.on("5")) == [1]
    assert np.allclose(holds.ab[0], [0.1, 0.2]) and np.isnan(holds.size[0]).all()
    assert np.allclose(holds.size[1], [0.06, 0.04])


def test_touching_holds_on_a_crowded_wall_are_found_one_by_one():
    """Holds every 11 cm, so most touch their neighbours, on a noisy surface: each is still found on its own."""
    rng = np.random.default_rng(4)
    a, b = np.meshgrid(np.arange(0.3, 4.7, 0.11), np.arange(0.3, 3.2, 0.11))
    domes = np.c_[a.ravel() + rng.normal(0, 0.01, a.size), b.ravel() + rng.normal(0, 0.01, a.size),
                  rng.uniform(0.045, 0.065, a.size), rng.uniform(0.02, 0.05, a.size)]
    points = sh.surface(MAIN, domes, rng, noise=0.003)
    found = hold_relief.find(points, MAIN)
    pairs = hold_match.pairs(domes[:, :2], found.ab, 0.01)
    assert len(pairs) >= 0.9 * len(domes)
    assert np.median(np.linalg.norm(domes[pairs[:, 0], :2] - found.ab[pairs[:, 1]], axis=1)) < 0.003


def test_the_size_stays_the_starts_unless_freed(wall, scanned):
    start = slid(T)
    start[:3, :3] *= 1.002  # the ICP's size, a little off
    kept, _ = place(scanned, sh.known(wall), start)
    assert parts(kept)[0] == pytest.approx(parts(start)[0], abs=1e-9)
    freed, _ = hold_fit.fit(sh.document(), known_holds.parse(sh.known(wall)), scanned, start, scale=True)
    assert parts(freed)[0] == pytest.approx(0.995, abs=1e-3)


def test_a_rigid_step_keeps_the_size():
    from scanpipe.placing import icp
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    m = rng.normal(size=(200, 3))
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    S = icp.step(x, 1.01 * x + 0.002, m, np.ones(200), scale=False)
    assert parts(S)[0] == pytest.approx(1.0, abs=1e-12)
    assert parts(icp.step(x, 1.01 * x, m, np.ones(200)))[0] == pytest.approx(1.01, abs=1e-3)
