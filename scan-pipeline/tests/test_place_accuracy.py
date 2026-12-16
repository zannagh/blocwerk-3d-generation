"""The placement's one accuracy figure, its grade, warnings and tips, the size report, and how they reach result.json
as the `placement` block the contract describes."""

import json

import numpy as np
import pytest
from job_fixture import bundle, output, server_check
from scanpipe.job import format as fmt, result
from scanpipe.placing import accuracy, run


def numbers(p90=11.2, size_pct=0.1, unpinned=False, **more):
    return {"left_out_in_plane_mm_p50_p90_max": [6.0, p90, 30.0], "scale_holds_vs_kept_pct": size_pct,
            "size_unpinned": unpinned, "scale": 0.99516, "start_scale": 0.99516, **more}


@pytest.mark.parametrize("p90,size_pct,unpinned,start_scale,raw", [
    (11.2, 0.1, False, 0.99516, 11.48),  # scan 3 as stored: 0.1 % of half a 5 m wall
    (11.3, 0.128, False, 0.99516, 11.74),  # the null test
    (10.8, 0.0, True, 0.9995, 12.48),  # unpinned: at least 0.25 % of half the width
    (10.8, 0.0, True, 0.99516, 16.22),  # unpinned: at least the size's distance from the stored model's
])
def test_the_accuracy_is_the_root_sum_square_of_the_left_out_p90_and_the_size_term(p90, size_pct, unpinned,
                                                                                   start_scale, raw):
    a = accuracy.accuracy_mm(numbers(p90, size_pct, unpinned, start_scale=start_scale), 2500.0)
    assert a == accuracy.round_half(raw) and a == pytest.approx(raw, abs=0.25)


def test_a_kept_size_was_not_fitted_so_the_unpinned_floor_does_not_apply():
    assert accuracy.accuracy_mm(numbers(10.0, 0.0, True, size_kept=True), 2500.0) == 10.0


@pytest.mark.parametrize("a,warnings,grade", [
    (15.0, [], "good"), (15.5, [], "fair"), (20.0, ["size-unpinned"], "fair"), (20.5, [], "poor"),
    (9.0, ["few-holds-found"], "poor"), (9.0, ["holds-in-one-line"], "poor"), (9.0, ["main-plane-off"], "poor"),
    (9.0, ["size-unconfirmed"], "poor"), (9.0, ["left-out-high"], "good"),
])
def test_grades(a, warnings, grade):
    assert accuracy.grade_of(a, warnings) == grade


def test_tips_only_for_a_poor_scan_at_most_three_without_repeats():
    every = list(accuracy.WARNINGS)
    assert accuracy.tips_for("fair", every) == []
    assert accuracy.tips_for("poor", every) == ["film-closer", "cover-whole-wall", "film-wall-ends"]
    assert accuracy.tips_for("poor", ["size-unpinned", "size-unconfirmed"]) == ["film-wall-ends"]
    assert accuracy.tips_for("poor", []) == ["move-slowly"]
    assert all(code in accuracy.TIPS for code in accuracy.tips_for("poor", every))


def test_the_size_report_is_the_stored_main_wall_against_the_scans():
    assert accuracy.size_vs_model(0.99516, 5000.0, 3500.0) == {
        "scale": 0.99516, "widthMm": [5000, 4976], "heightMm": [3500, 3483]}


def test_a_placement_by_holds_reports_the_size_it_fitted():
    block = accuracy.by_holds(numbers(), [], 5000.0, 3500.0)
    assert block["sizeVsModel"]["scale"] == 0.99516 and block["method"] == "holds"


def test_warnings_come_from_the_holds_the_plane_and_the_size_in_a_fixed_order():
    n = {"warnings": ["left-out-high"], "main_plane_deg": 2.0, "main_plane_mm": 3.0, "size_unpinned": True,
         "size_unconfirmed": True}
    assert run.holds_warnings(n) == ["size-unconfirmed", "size-unpinned", "left-out-high", "main-plane-off"]
    kept = {"warnings": [], "main_plane_deg": 0.1, "main_plane_mm": 3.0, "size_unpinned": True, "size_kept": True}
    assert run.holds_warnings(kept) == []


def test_a_model_made_from_a_scan_is_known_by_its_lidar_scale():
    assert run.made_from_scan({"world": {"scaleSource": "lidar"}})
    assert not run.made_from_scan({"world": {"scaleSource": "markers"}}) and not run.made_from_scan({})


def test_the_report_goes_into_placement_json_and_never_into_the_numbers(tmp_path):
    block = accuracy.by_holds(numbers(), ["few-holds-found"], 5000.0, 3500.0)
    run.finish(tmp_path, "holds", lambda: (np.eye(4), {"scale": 1.0, "report": block}))
    doc = json.loads((tmp_path / "placement.json").read_text())
    assert doc["report"] == block and "report" not in doc["numbers"]


def poor_block():
    return accuracy.by_holds(numbers(p90=24.0, unpinned=True), ["size-unpinned", "few-holds-found"], 5000.0, 3500.0)


def result_with(tmp_path, report, **changes):
    folder = bundle(tmp_path, **changes)
    job = fmt.read_job(folder / "job.json")
    out = output(tmp_path / "out", model=folder / "model.json")
    placement = {"method": "holds", "model_to_world": [], "numbers": {}, **({"report": report} if report else {})}
    (out / "place" / "placement.json").write_text(json.dumps(placement))
    doc = result.build(out, job, folder / "model.json", "scan-process 0.1.0 (abc1234)", tmp_path / "result.zip")
    assert server_check(tmp_path / "result.zip") == doc
    return doc


def test_result_json_carries_the_placement_block(tmp_path):
    doc = result_with(tmp_path, poor_block())
    block = doc["placement"]
    assert block["method"] == "holds" and block["grade"] == "poor" and block["accuracyMm"] == 27.0
    assert block["warnings"] == ["size-unpinned", "few-holds-found"]
    assert block["tips"] == ["film-closer", "film-wall-ends"]
    assert block["sizeVsModel"] == {"scale": 0.99516, "widthMm": [5000, 4976], "heightMm": [3500, 3483]}


def test_an_older_placement_without_a_report_gives_no_block(tmp_path):
    assert "placement" not in result_with(tmp_path, None)

