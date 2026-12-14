"""What the hold placement does with input it should not trust: stored positions with a systematic offset, too few
holds found again, holds in one line, a wall that fits two slides, and a start whose size is wrong or not pinned."""

import numpy as np
import pytest
import synthetic_holds as sh
from scanpipe.facet_fit import model_cloud
from scanpipe.facets import facets_of
from scanpipe.placing import hold_fit, known_holds, start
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
    """Stored positions (-3, +7) mm off the holds' bodies, as on The Attic's main wall: the wall is placed that far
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


def test_holds_mostly_not_found_again_are_refused(wall, scanned):
    rng = np.random.default_rng(3)
    doc = sh.known(wall)
    doc["items"] += [{"id": f"gone-{k}", "facet": "0", "aMm": a, "bMm": b}
                     for k, (a, b) in enumerate(rng.uniform([200, 200], [4800, 3300], (1000, 2)))]
    with pytest.raises(PlacementRefused, match="of the main wall's holds found again"):
        place(scanned, doc, slid(T))


def test_holds_in_one_line_are_refused():
    rng = np.random.default_rng(5)
    line = {"0": np.c_[np.linspace(0.3, 4.7, 30), np.full(30, 1.7) + rng.normal(0, 0.003, 30),
                       np.full(30, 0.05), np.full(30, 0.04)], **{k: v for k, v in sh.holds().items() if k != "0"}}
    with pytest.raises(PlacementRefused, match="almost in one line"):
        place(hold_fit.Scan(*sh.scan(T, line)), sh.known(line, drop=0), slid(T))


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


def test_a_start_whose_size_is_far_off_the_models_is_refused():
    _, points, normals = sh.scan(similarity(scale=0.985), sh.holds())
    with pytest.raises(PlacementRefused, match="size from ICP differs"):
        start_on(points, normals)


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


def test_without_an_opposing_pair_a_size_outside_the_bound_is_refused():
    _, points, normals = sh.scan(similarity(scale=0.985), sh.holds(), partly=SLIVER)
    with pytest.raises(PlacementRefused, match="size from ICP differs") as refused:
        start_on(points, normals)
    assert len(refused.value.reasons) == 1


def test_a_size_that_collapses_without_the_opposing_wall_is_refused():
    """With nothing at all facing the side wall the size-free ICP shrinks to a point: the bound catches it."""
    _, points, normals = sh.scan(similarity(scale=0.995), sh.holds(), unseen=("7",))
    with pytest.raises(PlacementRefused, match="size from ICP differs"):
        start_on(points, normals)
