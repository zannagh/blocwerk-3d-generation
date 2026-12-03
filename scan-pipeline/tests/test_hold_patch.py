import json

import numpy as np
import pytest

from scanpipe.holds import heightmap, patch
from scanpipe.holds.detection import Detection

CELL = 2.0
FACET = {"id": "0", "origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, 0, 1]}


def square(a, b, half):
    return [[a - half, b - half], [a + half, b - half], [a + half, b + half], [a - half, b + half]]


def surface(height):
    """An 800 x 800 mm wall from a function of facet position."""
    yy, xx = np.mgrid[0:400, 0:400]
    return heightmap.from_heights(height((xx + 0.5) * CELL, 800 - (yy + 0.5) * CELL).astype(np.float32), 0.0, 800.0, CELL)


def box(a, b):
    return np.where((abs(a - 400) <= 40) & (abs(b - 400) <= 40), 30.0, 0.0)


def test_heights_survive_packing():
    h = np.array([[0.0, 12.5, np.nan], [-7.0, 300.0, 299.5]])
    back = patch.unpack(patch.pack(h), 2, 3)
    assert np.array_equal(back, h, equal_nan=True)


def test_a_gap_next_to_a_high_cell_survives_packing():
    h = np.array([[300.0, np.nan, 300.0, np.nan]])
    assert np.array_equal(patch.unpack(patch.pack(h), 1, 4), h, equal_nan=True)


def test_box_shaped_hold():
    p = patch.hold_patch(surface(box), square(400, 400, 40))
    assert p["protrusionMm"] == pytest.approx(30, abs=1)
    assert p["volumeCm3"] == pytest.approx(80 * 80 * 30 / 1000, rel=0.08)
    assert p["areaCm2"] == pytest.approx(64)
    assert p["sizeMm"] == pytest.approx([80, 80], abs=1)
    assert p["coverage"] == 1 and p["baseMm"] == pytest.approx(0, abs=1)


def test_the_grid_is_placed_where_it_says():
    p = patch.hold_patch(surface(lambda a, b: a / 10 + b / 100), square(300, 500, 30))
    g = p["grid"]
    h = patch.unpack(g["heights"], g["rows"], g["cols"])
    a = g["a0"] + np.arange(g["cols"]) * g["stepMm"]
    b = g["b1"] - np.arange(g["rows"]) * g["stepMm"]
    assert h == pytest.approx(a[None] / 10 + b[:, None] / 100, abs=0.35)


@pytest.mark.parametrize("sign, sector", [(1, 6), (-1, 2)])
def test_normals_point_away_from_the_rising_side(sign, sector):
    p = patch.hold_patch(surface(lambda a, b: 100 + sign * 0.8 * (b - 400)), square(400, 400, 60))
    n = np.array([0, -sign * 0.8, 1]) / np.hypot(0.8, 1)
    assert p["meanNormal"] == pytest.approx(n.tolist(), abs=0.02)
    assert p["slopes"]["share"][1][sector] == pytest.approx(1, abs=0.02)  # 39 degrees: between 35 and 55


def test_gaps_lower_the_coverage_and_stay_gaps():
    hm = surface(lambda a, b: np.where(a < 400, np.nan, box(a, b)))
    p = patch.hold_patch(hm, square(400, 400, 40))
    h = patch.unpack(p["grid"]["heights"], p["grid"]["rows"], p["grid"]["cols"])
    assert p["coverage"] == pytest.approx(0.5, abs=0.05) and np.isnan(h[:, 0]).all()


def test_nothing_seen():
    p = patch.hold_patch(surface(lambda a, b: np.where(a < 600, np.nan, 0.0 * a)), square(300, 300, 40))
    assert p["coverage"] == 0
    assert p["protrusionMm"] is p["volumeCm3"] is p["meanNormal"] is p["slopes"] is p["baseMm"] is None


def test_foreign_surface_is_left_out():
    p = patch.hold_patch(surface(lambda a, b: np.where(a < 400, 380.0, 0.0)), square(400, 400, 40))
    assert p["coverage"] == pytest.approx(0.5, abs=0.05) and p["protrusionMm"] < 5


def test_a_hold_at_the_wall_edge_has_no_data_beyond_it():
    p = patch.hold_patch(surface(box), square(10, 400, 30))
    assert 0.5 < p["coverage"] < 1


def test_document():
    d = Detection(id="h1", a=400, b=400, half=40, conf=1.0)
    d.outline = square(400, 400, 40)
    doc = patch.document(surface(box), [d, Detection(id="h2", a=1, b=1, half=1, conf=1.0)], FACET, "scan-a", up=[0, 0, 2])
    json.dumps(doc, allow_nan=False)
    assert (doc["schema"], doc["scanId"], [h["id"] for h in doc["holds"]]) == ("blocwerk-hold-patch/1", "scan-a", ["h1"])
    assert doc["frame"]["up"] == [0, 1, 0] and doc["frame"]["out"] == [0, -1, 0]
