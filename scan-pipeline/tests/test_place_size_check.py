"""The size the facets' ICP measures against the stored model: refused beyond 1 % for now (the server's cameras assume
a placement without a size), kept at 1.0 on a model made from a scan with the size-free ICP only as a check, and how
that check and the size reach the accuracy figure and result.json."""

import pytest
import synthetic_holds as sh
from scanpipe.facets import facets_of
from scanpipe.placing import accuracy, icp, run, start
from scanpipe.placing.refusal import PlacementRefused
from scanpipe.placing.similarity import parts
from test_place_holds import similarity

GOOD_FIT = {"icp_fitness": 0.63, "icp_rmse_cm": 1.3}
SLIVER = {"7": 0.02}


def checked(points, normals, keep_size=False):
    return start.checked(similarity(scale=1.0), GOOD_FIT, facets_of(sh.document()), points, normals,
                         keep_size=keep_size)


def test_a_size_more_than_one_percent_off_the_model_is_refused_and_named():
    _, points, normals = sh.scan(similarity(scale=0.985), sh.holds())
    assert start.REFUSE_SIZE_OFF_MODEL
    with pytest.raises(PlacementRefused) as refused:
        checked(points, normals)
    assert refused.value.reasons == [start.size_off_reason(refused.value.numbers["start_scale"])]
    assert "0.985" in refused.value.reasons[0] and "limit 1.0%" in refused.value.reasons[0]


def test_a_size_within_one_percent_is_placed():
    _, points, normals = sh.scan(similarity(scale=0.995), sh.holds())
    M, numbers = checked(points, normals)
    assert parts(M)[0] == pytest.approx(0.995, abs=1e-3) and numbers["size_off_model"] is False


def test_a_model_made_from_a_scan_is_not_refused_for_its_checks_size():
    _, points, normals = sh.scan(similarity(scale=0.985), sh.holds())
    M, numbers = checked(points, normals, keep_size=True)
    assert parts(M)[0] == pytest.approx(1.0, abs=1e-9) and numbers["size_check_failed"] is False


def test_an_unpinned_size_off_the_model_counts_in_the_accuracy():
    n = {"left_out_in_plane_mm_p50_p90_max": [6.0, 10.0, 30.0], "scale_holds_vs_kept_pct": 0.0,
         "size_unpinned": True, "scale": 0.991, "start_scale": 0.991}
    a = accuracy.accuracy_mm(n, 2500.0)
    assert a == accuracy.round_half((10.0 ** 2 + 22.5 ** 2) ** 0.5) and a > 10.0 + 10
    assert accuracy.accuracy_mm({**n, "size_unpinned": False}, 2500.0) == 10.0


def test_a_kept_size_whose_check_collapses_is_placed_without_a_size_report():
    """Nothing faces the side wall: the size-free check shrinks to a point. The model's own size is kept, the check
    gives no size to report and says so."""
    _, points, normals = sh.scan(similarity(scale=0.995), sh.holds(), unseen=("7",))
    M, numbers = checked(points, normals, keep_size=True)
    assert parts(M)[0] == pytest.approx(1.0, abs=1e-9) and numbers["size_check_failed"] is True
    assert numbers["size_off_model"] is False
    n = {**numbers, "warnings": [], "main_plane_deg": 0.1, "main_plane_mm": 1.0, "scale": 1.0,
         "left_out_in_plane_mm_p50_p90_max": [5.0, 9.0, 20.0], "scale_holds_vs_kept_pct": 0.0}
    assert "size-check-failed" in run.holds_warnings(n)
    block = accuracy.by_holds(n, run.holds_warnings(n), 5000.0, 3500.0)
    assert "sizeVsModel" not in block and "size-check-failed" in block["warnings"]


def test_a_kept_size_whose_rigid_icp_finds_too_little_is_refused():
    _, points, normals = sh.scan(similarity(scale=0.995), sh.holds())
    with pytest.raises(PlacementRefused, match="at the wall model's own size found only"):
        checked(points + [0, 5.0, 0], normals, keep_size=True)


def test_the_rigid_icp_is_checked_for_stopping_like_the_size_free_one(monkeypatch):
    """The size-free check goes through; the rigid ICP alone stops early."""
    match = icp.match

    def rigid_stops(p, n, target, target_normals, M, stats=None, scale=True):
        out = match(p, n, target, target_normals, M, stats, scale)
        if not scale and stats is not None:
            stats.update(stopped=True, pairs_when_stopped=42)
        return out
    monkeypatch.setattr(icp, "match", rigid_stops)
    _, points, normals = sh.scan(similarity(scale=0.995), sh.holds())
    with pytest.raises(PlacementRefused, match="found only 42 pairs"):
        checked(points, normals, keep_size=True)


def test_a_kept_size_reports_the_fitted_size_not_the_checks():
    n = {"left_out_in_plane_mm_p50_p90_max": [6.0, 10.0, 30.0], "scale_holds_vs_kept_pct": 0.0,
         "size_unpinned": True, "size_kept": True, "scale": 1.0, "start_scale": 1.006}
    assert accuracy.by_holds(n, [], 5000.0, 3500.0)["sizeVsModel"] == {
        "scale": 1.0, "widthMm": [5000, 5000], "heightMm": [3500, 3500]}
