"""Each refusal rule of the marker placement on its own: the input breaks one rule, and that rule says so."""

import numpy as np
import pytest
from scanpipe.placing import marker_fit, run
from scanpipe.placing.refusal import PlacementRefused
from test_place_markers import CAMERAS, FACETS, ROOM, TURN, model, scan

MAIN_N = np.array(FACETS[0]["normal"], float)


def refused_for(doc, corners):
    with pytest.raises(PlacementRefused) as refused:
        marker_fit.fit(doc, corners, CAMERAS)
    return " ".join(refused.value.reasons)


def test_a_surface_whose_sheets_all_disagree_is_refused():
    doc = model()
    side = {k: v + ([0.45, 0, 0] if k[0] >= 100 else 0) for k, v in scan(doc).items()}  # side wall's 4 sheets moved
    assert "every seen sheet of surface 1" in refused_for(doc, side)


def test_sheets_off_the_wall_plane_are_refused():
    doc = model()
    rng = np.random.default_rng(4)
    off = {i: rng.choice([-1, 1]) * rng.uniform(0.012, 0.018) for i in range(200)}  # each sheet 12 to 18 mm out
    n = TURN @ ROOM @ MAIN_N
    corners = {k: v + off[k[0]] * n for k, v in scan(doc).items()}
    assert "miss the wall's plane" in refused_for(doc, corners)


@pytest.mark.parametrize("tip,placed", [(2.5, True), (3.5, False)])
def test_the_models_up_may_be_at_most_3_degrees_off_the_phones(tip, placed):
    doc = model()
    if placed:
        marker_fit.fit(doc, scan(doc, tip_deg=tip), CAMERAS)
    else:
        assert "off the phone's up" in refused_for(doc, scan(doc, tip_deg=tip))


@pytest.mark.parametrize("limit,other,reason", [("MEDIAN_MM", "P90_MM", "left-out sheets miss by"),
                                                 ("P90_MM", "MEDIAN_MM", "one in ten left-out corners")])
def test_each_in_plane_limit_refuses_on_its_own(monkeypatch, limit, other, reason):
    doc = model()
    corners = scan(doc, noise_mm=4.0)
    _, numbers = marker_fit.fit(doc, corners, CAMERAS)
    p50, p90, _ = numbers["left_out_in_plane_mm_p50_p90_max"]
    monkeypatch.setattr(marker_fit, other, 1e9)
    monkeypatch.setattr(marker_fit, limit, (p50 if limit == "MEDIAN_MM" else p90) - 0.5)
    assert reason in refused_for(doc, corners)


def plane_points(M, offset_m=0.0):
    """Points on the main facet as the scan saw it, `offset_m` in front of where M puts it."""
    main = marker_fit.main_facet(model_with_extent())
    a, b = np.meshgrid(np.linspace(0.1, 5.0, 60), np.linspace(0.1, 2.9, 40))
    x = main.point(a.ravel(), b.ravel()) + offset_m * main.n
    return x @ M[:3, :3].T + M[:3, 3]


def model_with_extent():
    doc = model()
    for g in doc["segments"]:
        g["facets"][0]["extentMm"] = {"aMin": 0, "aMax": 5400, "bMin": 0, "bMax": 3200}
    return doc


@pytest.mark.parametrize("offset,placed", [(0.005, True), (0.05, False)])
def test_the_placed_main_wall_must_lie_on_the_scanned_surface(offset, placed):
    doc = model_with_extent()
    M, numbers = marker_fit.fit(doc, scan(doc), CAMERAS)
    points = plane_points(M, offset)
    if placed:
        run.on_scanned_surface(marker_fit.main_facet(doc), M, points, numbers)
        assert abs(numbers["main_plane_mm"]) < 10
    else:
        with pytest.raises(PlacementRefused, match="off the scanned surface"):
            run.on_scanned_surface(marker_fit.main_facet(doc), M, points, numbers)
