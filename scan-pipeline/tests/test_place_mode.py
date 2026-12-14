"""The placement mode: what job.json asks for (markers, holds, auto), what job mode makes of it, and that the `place`
stage places by holds when given them."""

import json

import pytest
from job_fixture import bundle, scan
from scanpipe import stages
from scanpipe.job import format as fmt, run
from scanpipe.placing import known_holds
from scanpipe.placing import run as placing
from scanpipe.placing import stage as place_stage

HOLDS = {"generation": 8, "items": [{"id": "h1", "facet": "0", "aMm": 1200.5, "bMm": 800, "widthMm": 60,
                                     "heightMm": None}]}
WITH_SHEETS = json.dumps({"Json": json.dumps({"markers": [{"id": 1}], "segments": []})})


def read(tmp_path, **changes):
    return fmt.read_job(bundle(tmp_path, **changes) / "job.json")


@pytest.mark.parametrize("options,mode", [
    ({"placeByMarkers": True}, "markers"),  # a job.json from before the mode
    ({"placeByMarkers": False}, "none"),
    ({}, "markers"),
    ({"placement": "holds"}, "holds"),
    ({"placement": "auto", "wallMarkers": False}, "auto"),
    ({"placement": "markers", "placeByMarkers": False}, "markers"),  # the mode wins
])
def test_job_json_names_the_placement(tmp_path, options, mode):
    assert read(tmp_path, options=options).placement == mode


def test_job_json_carries_the_holds(tmp_path):
    job = read(tmp_path, options={"placement": "auto", "wallMarkers": False}, holds=HOLDS)
    assert job.holds == HOLDS and job.wall_markers is False
    assert read(tmp_path).holds is None and read(tmp_path).wall_markers


@pytest.mark.parametrize("changes,words", [
    ({"options": {"placement": "sheets"}}, "not one of markers, holds, auto"),
    ({"holds": [1, 2]}, "holds needs an items list"),
    ({"holds": {"generation": 8}}, "holds needs an items list"),
])
def test_bad_placement_options_are_refused(tmp_path, changes, words):
    with pytest.raises(fmt.JobError, match=words):
        read(tmp_path, **changes)


@pytest.mark.parametrize("options,sheets,mode", [
    ({"placement": "auto", "wallMarkers": True}, True, "markers"),
    ({"placement": "auto", "wallMarkers": True}, False, "holds"),  # markers on, but the model has no sheets
    ({"placement": "auto", "wallMarkers": False}, True, "holds"),
    ({"placement": "holds"}, True, "holds"),
    ({"placement": "markers"}, False, "markers"),  # asked for: the marker fit refuses a model without sheets
])
def test_auto_places_by_markers_only_on_a_wall_with_markers_and_sheets(tmp_path, options, sheets, mode):
    model = tmp_path / "model.json"
    model.write_text(WITH_SHEETS if sheets else json.dumps({"Json": json.dumps({"segments": []})}))
    assert run.placement(read(tmp_path, options=options), model) == mode


def job_context(tmp_path, **changes):
    job = read(tmp_path, **changes)
    (tmp_path / "work").mkdir(exist_ok=True)
    return run.context(job, tmp_path / "bundle", scan(tmp_path), tmp_path / "work" / "out", "colmap/colmap:test")


def test_job_mode_hands_the_holds_to_place(tmp_path):
    ctx = job_context(tmp_path, options={"placement": "holds"}, holds=HOLDS)
    assert not ctx.place_by_markers and ctx.known_holds == tmp_path / "work" / fmt.KNOWN_HOLDS_FILE
    holds = known_holds.load(ctx.known_holds)
    assert holds.ids == ["h1"] and holds.generation == 8
    assert stages.STAGES["place"].inputs(ctx)["by"] == "holds"


def test_unchanged_holds_do_not_rerun_place(tmp_path):
    first = job_context(tmp_path, options={"placement": "holds"}, holds=HOLDS)
    before = stages.STAGES["place"].inputs(first)
    again = job_context(tmp_path, options={"placement": "holds"}, holds=HOLDS)
    assert stages.STAGES["place"].inputs(again) == before
    moved = {**HOLDS, "items": [{**HOLDS["items"][0], "aMm": 1300}]}
    assert stages.STAGES["place"].inputs(job_context(tmp_path, options={"placement": "holds"}, holds=moved)) != before


def test_a_wall_without_holds_still_gets_a_holds_file_that_place_refuses(tmp_path):
    ctx = job_context(tmp_path, options={"placement": "holds"})
    assert len(known_holds.load(ctx.known_holds)) == 0


def test_job_mode_by_markers_has_no_holds_file(tmp_path):
    ctx = job_context(tmp_path, holds=HOLDS)
    assert ctx.place_by_markers and ctx.known_holds is None


def test_place_by_holds_runs_the_hold_fit_and_its_model_is_used(tmp_path, monkeypatch):
    model, holds = tmp_path / "model.json", tmp_path / "holds.json"
    model.write_text("{}")
    holds.write_text(json.dumps(known_holds.document([], 8)))
    calls = []

    def by_holds(out, wall_model, known, manifest):
        calls.append((wall_model, known, manifest))
        (out / "place").mkdir(exist_ok=True)
        (out / "place" / "placement.json").write_text(json.dumps({"method": "holds"}))
        return {"method": "holds"}
    monkeypatch.setattr(placing, "by_holds", by_holds)
    assert place_stage.place(tmp_path, None, model, False, holds, {"frames": []}) == {"method": "holds"}
    assert calls == [(model, holds, {"frames": []})]
    assert place_stage.placed(tmp_path, None) == (tmp_path / "place" / "model.json",
                                                  tmp_path / "place" / "placement.json")


def test_markers_win_over_holds_when_both_are_given(tmp_path):
    model, holds = tmp_path / "model.json", tmp_path / "holds.json"
    model.write_text("{}")
    holds.write_text("{}")
    assert place_stage.inputs(tmp_path, None, model, True, holds)["by"] == "markers"
    assert place_stage.inputs(tmp_path, None, model, False, holds)["by"] == "holds"
    assert place_stage.inputs(tmp_path, None, None, False, holds) is None
