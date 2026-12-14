"""A wall's hold calibration: learnt once from a scan placed by markers, added to the stored positions after."""

import numpy as np
import pytest
import synthetic_holds as sh
from scanpipe.placing import hold_calibration, known_holds

T = np.eye(4)
T[:3, 3] = [2, 0.3, -4]  # the marker placement of the made-up scan


def shifted(doc, da_mm, db_mm, facet="0"):
    return {**doc, "items": [{**i, "aMm": i["aMm"] + da_mm, "bMm": i["bMm"] + db_mm} if i["facet"] == facet else i
                             for i in doc["items"]]}


def test_a_constant_offset_of_the_stored_positions_is_learnt_per_facet():
    wall = sh.holds()
    dense, _, _ = sh.scan(T, wall)
    stored = shifted(sh.known(wall, noise_mm=1.0), 3.0, -7.0)  # photo positions sit off the holds' bodies
    learnt = hold_calibration.learn(sh.document(), known_holds.parse(stored), dense, T)
    assert learnt["offsetsMm"]["0"] == pytest.approx([-3.0, 7.0], abs=1.0)
    assert learnt["facets"]["0"]["pairs"] >= 80
    assert "3" not in learnt["offsetsMm"]  # 8 holds: too few to learn from


def test_offsets_are_added_to_the_stored_positions_of_their_facet():
    doc = known_holds.document([{"id": "a", "facet": "0", "aMm": 100, "bMm": 200},
                                {"id": "b", "facet": "1", "aMm": 100, "bMm": 200}], 8, {"0": [-3.0, 7.0]})
    holds = known_holds.parse(doc)
    assert np.allclose(holds.ab, [[0.097, 0.207], [0.1, 0.2]])
    assert holds.offsets == {"0": pytest.approx((-0.003, 0.007))}
    assert "offsetsMm" not in known_holds.document([], 8)


@pytest.mark.parametrize("bad", [[1, 2], {"0": [1]}, {"0": ["a", 2]}, {"0": [1, None]}])
def test_malformed_offsets_are_refused(bad):
    with pytest.raises(ValueError, match="offsetsMm"):
        known_holds.parse({"items": [], "offsetsMm": bad})


def test_job_mode_passes_the_walls_offsets_on(tmp_path):
    from test_place_mode import HOLDS, job_context
    ctx = job_context(tmp_path, options={"placement": "holds"}, holds={**HOLDS, "offsetsMm": {"0": [-3.0, 7.0]}})
    holds = known_holds.load(ctx.known_holds)
    assert np.allclose(holds.ab[0], [1.1975, 0.807])
