import numpy as np
import pytest

from scanpipe.holds import filters, refine, votes
from scanpipe.holds.detection import Detection
from test_holds import det, wall

RULES = filters.Rules(min_views=2)


def d(a, half=30.0, conf=0.8, panel="p1"):
    return det(a, 400, half, conf, panel=panel)


def test_groups_join_near_detections_of_similar_size_only():
    near, big = d(405, panel="p2"), d(400, half=200, conf=0.5, panel="p2")
    assert [len(g) for g in votes.groups([d(400), near, big], RULES)] == [2, 1]


def test_agreed_needs_different_images():
    assert votes.agreed([d(400), d(404)], RULES, 2) == []
    assert votes.agreed([d(400), d(404, conf=0.9, panel="p2")], RULES, 2)[0].conf == 0.9


def test_min_views_keeps_the_hold_two_images_agree_on():
    hm = wall([(200, 400, 40), (600, 400, 40)])
    dets = [det(200, 400, 40, panel="p1"), det(204, 400, 40, panel="p2"), det(600, 400, 40, panel="p1")]
    kept = filters.apply(hm, dets, RULES)
    assert len(kept) == 1 and np.isclose(kept[0].a, 200, atol=5)


def test_without_min_views_the_merge_is_unchanged():
    hm = wall([(200, 400, 40), (600, 400, 40)])
    dets = [det(200, 400, 40, panel="p1"), det(204, 400, 40, panel="p2"), det(600, 400, 40, panel="p1")]
    assert len(filters.apply(hm, dets, filters.Rules())) == 2


def test_same_screw_seen_twice_grows_in_each_image_and_votes():
    hm = wall([(400, 400, 40)])
    dets = [Detection(id=p, a=400, b=400, half=8, conf=0.8, panel=p) for p in ("p1", "p2")]
    kept = filters.apply(hm, dets, RULES)
    assert len(kept) == 1 and kept[0].grown and kept[0].half > 20


def test_support_sums_the_best_confidence_of_each_image():
    group = [d(400, conf=0.9), d(401, conf=0.4), d(402, conf=0.6, panel="p2")]
    assert np.isclose(votes.support(group, {}), 1.5)
    assert np.isclose(votes.support(group, {"p2": 0.5}), 1.2)


def test_min_support_keeps_sure_pairs_and_drops_unsure_ones():
    hm = wall([(200, 400, 40), (600, 400, 40)])
    dets = [det(200, 400, 40, conf=0.9, panel="p1"), det(203, 400, 40, conf=0.9, panel="p2"),
            det(600, 400, 40, conf=0.5, panel="p1"), det(603, 400, 40, conf=0.5, panel="p2")]
    kept = filters.apply(hm, dets, filters.Rules(min_support=1.7))
    assert len(kept) == 1 and np.isclose(kept[0].a, 200, atol=5)


def test_repeating_one_image_does_not_raise_support():
    hm = wall([(200, 400, 40)])
    dets = [det(200 + k, 400, 40, conf=0.9, panel="p1") for k in range(3)]
    assert filters.apply(hm, dets, filters.Rules(min_support=1.7)) == []


def parse(*extra):
    parser = refine.arguments()
    args = parser.parse_args(["out", "model.json", "dets.json", "--facet", "0", "--out", "x.json", *extra])
    return refine.rules_from(args, parser)


def test_command_line_weights_reach_the_rules():
    rules = parse("--min-support", "2.25", "--weight", "frames=1.5")
    assert rules.min_support == 2.25 and rules.weights == {"frames": 1.5}


@pytest.mark.parametrize("extra", [["--min-support", "-1"], ["--min-support", "nan"], ["--weight", "a=1"],
                                   ["--min-support", "1", "--min-views", "2"],
                                   ["--min-support", "1", "--weight", "a"], ["--min-support", "1", "--weight", "a=x"]])
def test_bad_options_are_refused(extra):
    with pytest.raises(SystemExit):
        parse(*extra)
