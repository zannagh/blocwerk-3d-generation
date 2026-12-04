"""The `place` stage: when it runs, what makes it run again, and that a refusal leaves nothing placed."""

import json

import numpy as np
import pytest
from scanpipe import cli, stages
from scanpipe.placing import run as placing
from scanpipe.placing.refusal import PlacementRefused


def context(tmp_path, **kw):
    return stages.Context(package=None, out=tmp_path, **kw)


def test_place_runs_after_facets_and_only_when_asked(tmp_path):
    assert cli.ORDER.index("place") == cli.ORDER.index("facets") + 1
    model = tmp_path / "model.json"
    model.write_text("{}")
    place = stages.STAGES["place"]
    assert not place.applies(context(tmp_path))
    assert not place.applies(context(tmp_path, wall_model=model))
    assert place.applies(context(tmp_path, wall_model=model, place_by_markers=True))
    assert place.applies(context(tmp_path, reference=tmp_path))


def test_a_changed_reference_reruns_place(tmp_path):
    (tmp_path / "model.json").write_text("one")
    ctx = context(tmp_path, reference=tmp_path)
    before = stages.STAGES["place"].inputs(ctx)
    (tmp_path / "cloud.npz").write_bytes(b"new cloud")
    assert stages.STAGES["place"].inputs(ctx) != before


def test_a_refusal_removes_an_earlier_placement_and_says_why(tmp_path):
    d = tmp_path / "place"
    d.mkdir()
    for name in ("placement.json", "model.json"):
        (d / name).write_text("{}")

    def fit():
        raise PlacementRefused(["the size differs by 3 %"], {"scale": 1.03})
    with pytest.raises(PlacementRefused):
        placing.finish(d, "markers", fit)
    assert not (d / "placement.json").exists() and not (d / "model.json").exists()
    assert json.loads((d / "refused.json").read_text())["reasons"] == ["the size differs by 3 %"]


def test_the_stage_stops_the_run_with_the_reasons(tmp_path, monkeypatch):
    def refuse(out, wall_model):
        raise PlacementRefused(["only 40 % of the sheets seen"], {})
    monkeypatch.setattr(placing, "by_markers", refuse)
    with pytest.raises(SystemExit, match="refused, nothing placed: only 40 % of the sheets seen"):
        placing.stage(tmp_path, None, tmp_path / "model.json")


def test_a_placement_is_written_with_its_numbers(tmp_path):
    d = tmp_path / "place"
    d.mkdir()
    (d / "refused.json").write_text("{}")
    placing.finish(d, "reference scan", lambda: (np.eye(4), {"scale": 1.0}))
    assert placing.load(tmp_path)[1] == {"placement": "reference scan", "scale": 1.0}
    assert not (d / "refused.json").exists()


@pytest.mark.parametrize("argv", [["pkg", "--out", "o", "--place-by-markers"],
                                  ["pkg", "--out", "o", "--reference", "r", "--wall-model", "m.json"]])
def test_options_that_cannot_work_together_are_refused(argv):
    with pytest.raises(SystemExit):
        cli.parse(argv)
