"""The stage code uses its checks: the marker way checks the scan's surface, the scan way the tile shifts, and a
placement never reuses old marker detections."""

import json

import numpy as np
import pytest
from scanpipe.placing import marker_fit, run, scan_match
from scanpipe.placing.refusal import PlacementRefused

GOOD = {"scale": 1.0, "main_plane_deg": 0.1, "main_plane_mm": 2.0, "wall_found_again": 0.8, "holds_found_again": 0.8,
        "tiles": 100, "tiles_alike": 0.9, "tile_shift_mm_p50_p90": [6.0, 20.0], "halves_apart_mm": 1.0}


def test_the_marker_way_checks_the_placed_wall_against_the_scanned_surface(tmp_path, monkeypatch):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"Json": json.dumps({"markers": [], "segments": []})}))
    monkeypatch.setattr(run.detection, "detect_all", lambda images, cache: {})
    monkeypatch.setattr(marker_fit, "scan_corners", lambda dets, poses, known: ({}, np.zeros((0, 3))))
    monkeypatch.setattr(marker_fit, "fit", lambda doc, corners, cameras: (np.eye(4), {"scale": 1.0}))
    monkeypatch.setattr(marker_fit, "main_facet", lambda doc: None)
    monkeypatch.setattr(run, "sample", lambda out: (np.zeros((1, 3)), np.zeros((1, 3))))
    monkeypatch.setattr(run.planes, "thin", lambda p, n, cell: (p, n))

    def off_surface(main, M, points, numbers):
        raise PlacementRefused(["the main wall is 50 mm off the scanned surface"], numbers)
    monkeypatch.setattr(run, "on_scanned_surface", off_surface)
    with pytest.raises(PlacementRefused):
        run.by_markers(tmp_path, model)
    assert not (tmp_path / "place" / "placement.json").exists()
    assert "off the scanned surface" in json.loads((tmp_path / "place" / "refused.json").read_text())["reasons"][0]


@pytest.mark.parametrize("middle,placed", [(6.0, True), (12.0, True), (12.5, False)])
def test_matching_is_refused_when_the_squares_are_still_shifted(middle, placed):
    numbers = {**GOOD, "tile_shift_mm_p50_p90": [middle, 40.0]}  # the 90 % mark alone never refuses
    if placed:
        scan_match.decide(numbers)
    else:
        with pytest.raises(PlacementRefused, match="apart in the middle"):
            scan_match.decide(numbers)


@pytest.mark.parametrize("refused", [True, False])
def test_every_placement_starts_without_old_marker_detections(tmp_path, refused):
    (tmp_path / run.DETECTIONS).write_bytes(b"from older keyframes")
    seen = []

    def fit():
        seen.append((tmp_path / run.DETECTIONS).exists())
        if refused:
            raise PlacementRefused(["no"], {})
        return np.eye(4), {}
    if refused:
        with pytest.raises(PlacementRefused):
            run.finish(tmp_path, "markers", fit)
    else:
        run.finish(tmp_path, "markers", fit)
    assert seen == [False]
