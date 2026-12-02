import numpy as np

from scanpipe.holds import filters, votes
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
