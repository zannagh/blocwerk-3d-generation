"""Why a photo has no tile somewhere, per wall face."""

import numpy as np

from scanpipe import viewer, viewer_coverage, viewer_store


def test_every_pixel_has_the_first_reason_that_applies():
    alpha = np.array([0.4, 0, 0, 0, 0])
    good = np.array([True, False, True, True, True])
    sharper = np.array([True, False, False, True, True])
    bad = np.array([False, False, True, True, False])
    why = viewer_coverage.reasons(alpha, good, sharper, bad)
    assert [viewer_coverage.REASONS[i] for i in why] == ["covered", "noFrame", "notSharper", "differs", "edges"]


def test_the_table_gives_shares_of_each_face_and_what_shows_none():
    face = np.array([[0, 0, 0, 0], [2, 2, 255, 255]], np.uint8)
    why = np.array([[0, 0, 0, 3], [1, 1, 4, 4]], np.uint8)
    table = viewer_coverage.table(why, face, ["a", "unseen", "c"])
    assert table["outside"] == 25.0 and list(table["faces"]) == ["a", "c"]
    assert table["faces"]["a"] == {"ofPhoto": 50.0, "covered": 75.0, "noFrame": 0.0, "notSharper": 0.0,
                                   "differs": 25.0, "edges": 0.0}
    assert table["faces"]["c"]["noFrame"] == 100.0


def test_reused_tiles_keep_their_table_and_older_ones_have_none(tmp_path):
    def build(folder):
        viewer_store.write_json(folder / viewer.COVERAGE, {"outside": 1.0, "faces": {}})
        return {}

    for _ in range(2):
        viewer_store.rebuilt(tmp_path / "a", {"k": 1}, build)
    (tmp_path / "b").mkdir()
    assert viewer.coverage(tmp_path, ["a", "b"]) == {"a": {"outside": 1.0, "faces": {}}}
