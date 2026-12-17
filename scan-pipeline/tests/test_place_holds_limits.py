"""What the hold placement does with input it should not trust: stored positions with a systematic offset, too few
holds found again, holds in one line, a wall that fits two slides, and a start whose size is wrong or not pinned.
Quality limits place the scan with warnings and a poor grade; only what leaves nothing to place by is refused."""

import numpy as np
import pytest
import synthetic_holds as sh
from scanpipe.facet_fit import model_cloud
from scanpipe.facets import facets_of
from scanpipe.placing import accuracy, hold_fit, known_holds, run, start
from scanpipe.placing.refusal import PlacementRefused
from scanpipe.placing.similarity import parts
from test_place_holds import MAIN, T, error_mm, place, similarity, slid


@pytest.fixture(scope="module")
def wall():
    return sh.holds()


@pytest.fixture(scope="module")
def scanned(wall):
    return hold_fit.Scan(*sh.scan(T, wall))


def offset_doc(doc, da_mm, db_mm):
    return {**doc, "items": [{**i, "aMm": i["aMm"] + da_mm, "bMm": i["bMm"] + db_mm} if i["facet"] == "0" else i
                             for i in doc["items"]]}


def test_a_systematic_offset_of_the_stored_positions_moves_the_wall_and_the_self_check_cannot_see_it(wall, scanned):
    """Stored positions (-3, +7) mm off the holds' bodies, as on a home wall main wall: the wall is placed that far
    off, and the fit's own left-out numbers stay as clean as without the offset."""
    clean, clean_numbers = place(scanned, sh.known(wall), slid(T))
    off, numbers = place(scanned, offset_doc(sh.known(wall), -3.0, 7.0), slid(T))
    assert error_mm(clean, T) < 3
    assert 5 < error_mm(off, T) < 10  # |(-3, 7)| = 7.6 mm, a little less where the side walls hold
    assert numbers["left_out_in_plane_mm_p50_p90_max"][0] < 8  # placed: its own check passes
    assert numbers["left_out_in_plane_mm_p50_p90_max"][1] == pytest.approx(
        clean_numbers["left_out_in_plane_mm_p50_p90_max"][1], abs=1.5)


def test_the_learnt_offset_takes_it_back(wall, scanned):
    doc = {**offset_doc(sh.known(wall), -3.0, 7.0), "offsetsMm": {"0": [3.0, -7.0]}}
    M, _ = place(scanned, doc, slid(T))
    assert error_mm(M, T) < 3


def graded(numbers):
    """The block result.json would carry for these numbers (plane checks passed)."""
    numbers = {**numbers, "main_plane_deg": 0.1, "main_plane_mm": 1.0}
    return accuracy.by_holds(numbers, run.holds_warnings(numbers), 5000.0, 3500.0)


def test_holds_mostly_not_found_again_used_to_be_refused_and_now_place_with_a_poor_grade(wall, scanned):
    """A wall reset since its generation: most known holds are gone. The scan is placed, graded poor, with a
    warning and the tip that goes with it."""
    rng = np.random.default_rng(3)
    doc = sh.known(wall)
    doc["items"] += [{"id": f"gone-{k}", "facet": "0", "aMm": a, "bMm": b}
                     for k, (a, b) in enumerate(rng.uniform([200, 200], [4800, 3300], (1000, 2)))]
    M, numbers = place(scanned, doc, slid(T))
    assert numbers["main_matched_share"] < hold_fit.MIN_MATCHED_SHARE
    assert numbers["warnings"] == ["few-holds-found"]
    assert error_mm(M, T) < 3  # the holds still there placed it
    block = graded(numbers)
    assert block["grade"] == "poor" and block["warnings"] == ["few-holds-found"] and block["tips"] == ["film-closer"]
    assert block["accuracyMm"] is not None and block["accuracyMm"] <= accuracy.GOOD_MM


def test_holds_in_one_line_place_with_a_warning():
    rng = np.random.default_rng(5)
    line = {"0": np.c_[np.linspace(0.3, 4.7, 30), np.full(30, 1.7) + rng.normal(0, 0.003, 30),
                       np.full(30, 0.05), np.full(30, 0.04)], **{k: v for k, v in sh.holds().items() if k != "0"}}
    _, numbers = place(hold_fit.Scan(*sh.scan(T, line)), sh.known(line, drop=0), slid(T))
    assert "holds-in-one-line" in numbers["warnings"]
    assert graded(numbers)["grade"] == "poor"


def test_too_few_holds_found_again_is_still_refused():
    n = {"holds_matched": 11, "main_holds_matched": 8, "main_matched_share": 0.5, "main_spread_m": [1.0, 1.0],
         "left_out_in_plane_mm_p50_p90_max": [5.0, 9.0, 20.0]}
    with pytest.raises(PlacementRefused, match="only 11 holds found again"):
        hold_fit.decide(n)
    assert hold_fit.decide({**n, "holds_matched": 12}) == []


def test_a_high_left_out_error_is_a_warning_that_the_accuracy_carries():
    n = {"holds_matched": 40, "main_holds_matched": 30, "main_matched_share": 0.5, "main_spread_m": [1.0, 1.0],
         "left_out_in_plane_mm_p50_p90_max": [9.0, 22.0, 40.0]}
    assert hold_fit.decide(n) == ["left-out-high"]
    block = graded({**n, "warnings": ["left-out-high"], "scale": 1.0, "scale_holds_vs_kept_pct": 0.0})
    assert block["accuracyMm"] == 22.0 and block["grade"] == "poor" and block["tips"] == ["move-slowly"]


def test_a_wall_that_fits_two_slides_is_refused():
    """Holds every 5 cm along the wall: a slide by 5 cm fits as well as the right one."""
    facets = facets_of(sh.document())
    a, b = np.meshgrid(np.arange(0.5, 4.5, 0.05), np.arange(0.5, 3.0, 0.4))
    P = MAIN.point(a.ravel(), b.ravel())
    found = hold_fit.FoundHolds(np.zeros(len(P), int), P + 0.018 * MAIN.u, np.full(len(P), 0.002))
    with pytest.raises(PlacementRefused, match="two slides along the wall"):
        hold_fit.main_slide(facets, {"0"}, np.zeros(len(P), int), P, found, np.eye(4), {})


GOOD_FIT = {"icp_fitness": 0.63, "icp_rmse_cm": 1.3}  # as on scans 1 to 3
SLIVER = {"7": 0.02}  # the closing wall hardly seen, as on scans 1 and 2: no opposing pair


def start_on(points, normals, fit=None):
    """The checked start from a rigid placement at the true pose but the model's own size; `fit`: its numbers."""
    rigid = similarity(scale=1.0)
    return start.checked(rigid, GOOD_FIT if fit is None else fit, facets_of(sh.document()), points, normals)


def test_a_start_with_the_scans_size_passes_and_says_which_facets_carry_it():
    wall = sh.holds()
    _, points, normals = sh.scan(similarity(scale=0.995), wall)
    M, numbers = start_on(points, normals)
    assert parts(M)[0] == pytest.approx(0.995, abs=1e-3)
    assert not numbers["start_icp_stopped"] and numbers["start_opposing_facets"] == [["1", "7"]]
    assert numbers["size_unpinned"] is False
    assert set(numbers["start_scale_without_facet"]) == {"0", "1", "3", "7"}


def test_once_a_size_off_the_model_is_allowed_it_places_at_the_scans_size_and_reports_it(monkeypatch):
    """Pinned by an opposing pair, 1.5 % off the stored model (a model from rough numbers): refused for now
    (test_place_size_check.py); with the refusal turned off, placed and reported."""
    monkeypatch.setattr(start, "REFUSE_SIZE_OFF_MODEL", False)
    _, points, normals = sh.scan(similarity(scale=0.985), sh.holds())
    M, numbers = start_on(points, normals)
    assert parts(M)[0] == pytest.approx(0.985, abs=1e-3)
    assert numbers["size_off_model"] is True and numbers["size_unconfirmed"] is False


def test_a_model_made_from_a_scan_keeps_its_size_and_reports_the_scans():
    _, points, normals = sh.scan(similarity(scale=0.995), sh.holds())
    rigid = similarity(scale=1.0)
    M, numbers = start.checked(rigid, GOOD_FIT, facets_of(sh.document()), points, normals, keep_size=True)
    assert parts(M)[0] == pytest.approx(1.0, abs=1e-9)
    assert numbers["start_scale"] == pytest.approx(0.995, abs=1e-3) and numbers["size_kept"] is True


def test_a_kept_size_needs_no_opposing_pair_nor_the_convergence_limit():
    """One panel and a kickboard never pin a size; a model made from a scan does not take one from the ICP."""
    _, points, normals = sh.scan(similarity(scale=0.995), sh.holds(), partly=SLIVER)
    M, numbers = start.checked(similarity(scale=1.0), {"icp_fitness": 0.35, "icp_rmse_cm": 1.8},
                               facets_of(sh.document()), points, normals, keep_size=True)
    assert parts(M)[0] == pytest.approx(1.0, abs=1e-9) and numbers["size_unpinned"] is True


def test_an_icp_that_finds_too_little_is_refused_not_kept_at_size_one():
    _, points, normals = sh.scan(similarity(scale=0.995), sh.holds())
    with pytest.raises(PlacementRefused, match="found only"):
        start_on(points + [0, 5.0, 0], normals)  # the surface is 5 m away from where the start put the wall


def test_a_failed_rigid_fit_is_a_refusal():
    def fails(*args):
        raise RuntimeError("wall model placement failed (ICP fitness 0.12); check the wall model")
    with pytest.raises(PlacementRefused, match="could not be placed"):
        start.rigid_or_refused(fails)
    assert len(model_cloud(facets_of(sh.document()), 0.5)[0]) > 0


def test_a_pinned_size_does_not_need_the_convergence_limit():
    _, points, normals = sh.scan(similarity(scale=0.995), sh.holds())
    _, numbers = start_on(points, normals, {"icp_fitness": 0.35, "icp_rmse_cm": 1.8})
    assert numbers["size_unpinned"] is False


def test_without_an_opposing_pair_a_well_converged_size_is_taken_and_marked_unpinned():
    _, points, normals = sh.scan(similarity(scale=0.995), sh.holds(), partly=SLIVER)
    M, numbers = start_on(points, normals)
    assert numbers["start_opposing_facets"] == [] and numbers["size_unpinned"] is True
    assert parts(M)[0] == pytest.approx(0.995, abs=1e-3)


@pytest.mark.parametrize("fit", [{"icp_fitness": 0.49, "icp_rmse_cm": 1.3}, {"icp_fitness": 0.63, "icp_rmse_cm": 1.51},
                                 {}])
def test_without_an_opposing_pair_a_poorly_converged_start_is_refused(fit):
    _, points, normals = sh.scan(similarity(scale=0.995), sh.holds(), partly=SLIVER)
    with pytest.raises(PlacementRefused, match="too poor to take its size") as refused:
        start_on(points, normals, fit)
    assert len(refused.value.reasons) == 1


def test_once_allowed_a_size_outside_the_bound_without_an_opposing_pair_places_but_is_unconfirmed(monkeypatch):
    monkeypatch.setattr(start, "REFUSE_SIZE_OFF_MODEL", False)
    _, points, normals = sh.scan(similarity(scale=0.985), sh.holds(), partly=SLIVER)
    M, numbers = start_on(points, normals)
    assert parts(M)[0] == pytest.approx(0.985, abs=2e-3)
    assert numbers["size_unconfirmed"] is True and numbers["size_unpinned"] is True


def test_a_size_that_collapses_without_the_opposing_wall_is_refused():
    """With nothing at all facing the side wall the size-free ICP shrinks to a point: a degenerate ICP is refused."""
    _, points, normals = sh.scan(similarity(scale=0.995), sh.holds(), unseen=("7",))
    with pytest.raises(PlacementRefused, match="did not converge"):
        start_on(points, normals)
