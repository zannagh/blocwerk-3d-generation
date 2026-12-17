"""The real-data comparison's numbers on made-up input: a slide shows in plane, the export reads the server's columns."""

import json

import numpy as np
import synthetic_holds as sh
from scanpipe.evaluation import holds_export, placement_metrics
from scanpipe.facets import facets_of
from scanpipe.placing import known_holds

MAIN = facets_of(sh.document())[0]


def with_sheets() -> dict:
    """The synthetic wall with a grid of 125 mm sheets on the main wall."""
    doc = sh.document()
    markers = []
    for k in range(20):
        a, b = 0.4 + (k % 5) * 1.0, 0.4 + (k // 5) * 0.8
        corners = [MAIN.point(a + da, b + db) * 1000 for da, db in ((0, .125), (.125, .125), (.125, 0), (0, 0))]
        markers.append({"id": k, "facet": "0", "cornersWorldMm": np.round(corners, 2).tolist()})
    return {**doc, "markers": markers}


def test_a_slide_along_the_wall_shows_in_plane_and_fails_the_marker_limits():
    doc = with_sheets()
    ref = np.eye(4)
    ref[:3, 3] = [2, 0.3, -4]
    corners = {(m["id"], c): np.array(x) / 1000 + ref[:3, 3] for m in doc["markers"]
               for c, x in enumerate(m["cornersWorldMm"])}
    slid = ref.copy()
    slid[:3, 3] += 0.02 * MAIN.u
    same, off = (placement_metrics.compare(doc, corners, M, ref) for M in (ref, slid))
    assert same["sheets"]["main_in_plane_mm_p50_p90_max"][2] < 0.1 and same["sheets"]["passes_marker_limits"]
    assert off["sheets"]["main_in_plane_mm_p50_p90_max"][0] == 20.0 and not off["sheets"]["passes_marker_limits"]
    assert off["per_facet"]["0"]["in_plane_mean_mm"] == 20.0 and off["per_facet"]["0"]["off_plane_mean_mm"] == 0.0
    assert off["shift_at_model_centre_mm"] == 20.0 and off["rotation_vs_reference_deg"] == 0.0
    assert "| passes the marker limits (8 / 15 mm) | yes | no |" in placement_metrics.table({"a": same, "b": off})


def test_the_hold_export_reads_the_servers_columns(tmp_path):
    csv = tmp_path / "holds.csv"
    csv.write_text('"Id","FacetId","PlaneAMm","PlaneBMm","WidthMm","HeightMm","Name"\n'
                   "h1,0,1200.5,800,60,NULL,crimp\n"
                   "h2,,10,20,,,\n"
                   "h3,5a,1,2,,,\n", encoding="utf-8")
    out = tmp_path / "known.json"
    assert holds_export.main([str(csv), str(out), "--generation", "8"]) == 0
    holds = known_holds.load(out)
    assert holds.ids == ["h1", "h3"] and holds.skipped == 1 and holds.generation == 8
    assert list(holds.facet) == ["0", "5a"] and np.allclose(holds.size[0, 0], 0.06)
    assert json.loads(out.read_text())["schema"] == known_holds.SCHEMA


def test_sheet_corners_from_a_placement_leave_out_the_sheets_the_marker_fit_left_out():
    doc = with_sheets()
    M = np.eye(4)
    M[:3, 3] = [1, 2, 3]
    corners = placement_metrics.corners_placed(doc, M, leave_out=[3, 7])
    assert {k[0] for k in corners} == set(range(20)) - {3, 7} and len(corners) == 18 * 4
    assert np.allclose(corners[(0, 3)], np.array(doc["markers"][0]["cornersWorldMm"][3]) / 1000 + [1, 2, 3])
