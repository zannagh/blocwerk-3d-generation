"""How far a placement of the wall model lies from a reference placement (the marker fit), in the numbers of the
no-marker placement study: rotation, size, shift, facet points, sheet corners in and out of the main wall's plane."""

import numpy as np

from ..facet_fit import model_cloud
from ..facets import facets_of
from ..placing.marker_fit import MEDIAN_MM, P90_MM, arrays, disagreeing, main_facets
from ..placing.similarity import apply, inverse, parts


def rotation_deg(M, ref) -> float:
    R = parts(M)[1] @ parts(ref)[1].T
    return round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), 2)


def percentiles(x, q=(50, 90, 100)) -> list[float]:
    return np.percentile(x, q).round(1).tolist() if len(x) else []


def facet_numbers(doc, M, ref) -> dict:
    """Distance between the two placements over all facet points, and per facet (mean, in and off its plane)."""
    facets = facets_of(doc)
    p, _ = model_cloud(facets, 0.05)
    d = (apply(M, p) - apply(ref, p)) * 1000
    centre = p.mean(0)
    out = {"shift_at_model_centre_mm": round(float(np.linalg.norm(apply(M, centre) - apply(ref, centre)) * 1000), 1),
           "facet_points_mm_mean_p90_max": [round(float(np.linalg.norm(d, axis=1).mean()), 1),
                                            *percentiles(np.linalg.norm(d, axis=1), (90, 100))]}
    per = {}
    for f in facets:
        q, _ = model_cloud([f], 0.05)
        e = (apply(inverse(ref), apply(M, q)) - q) * 1000  # in model units, so u, v, n apply
        off = np.abs(e @ f.n)
        inside = np.linalg.norm(np.c_[e @ f.u, e @ f.v], axis=1)
        per[f.fid] = {"mean_mm": round(float(np.linalg.norm(e, axis=1).mean()), 1),
                      "off_plane_mean_mm": round(float(off.mean()), 1), "in_plane_mean_mm": round(float(inside.mean()), 1)}
    return {**out, "per_facet": per}


def sheet_numbers(doc, corners: dict, M) -> dict:
    """Sheet corners triangulated in the scan, brought into the model by M, against the model's corners. Sheets that
    disagree with the model (moved, doubled ids) are left out, as the marker fit does."""
    ids, A, B, main = arrays(doc, corners)
    moved = disagreeing(ids, A, B)
    keep = ~np.isin(ids, moved)
    ids, A, B, main = ids[keep], A[keep], B[keep], main[keep]
    _, axes = main_facets(doc)
    e = (apply(inverse(M), B) - A) * 1000
    in_plane = np.linalg.norm((e[main] @ axes.T)[:, :2], axis=1)
    p50_p90 = percentiles(in_plane, (50, 90))
    return {"sheets_left_out": moved, "main_in_plane_mm_p50_p90_max": percentiles(in_plane),
            "main_off_plane_mm_p50": round(float(np.median(np.abs(e[main] @ axes[2]))), 1) if main.any() else None,
            "all_3d_mm_p50_p90_max": percentiles(np.linalg.norm(e, axis=1)),
            "passes_marker_limits": bool(p50_p90 and p50_p90[0] <= MEDIAN_MM and p50_p90[1] <= P90_MM)}


def compare(doc, corners, M, ref) -> dict:
    """Every number of the study's table for placement M against the reference placement."""
    return {"rotation_vs_reference_deg": rotation_deg(M, ref), "scale": round(parts(M)[0], 5),
            **facet_numbers(doc, M, ref), "sheets": sheet_numbers(doc, corners, M)}


def table(rows: dict) -> str:
    """The comparison as a markdown table, one column per placement."""
    names = list(rows)

    def line(label, get):
        cells = []
        for n in names:
            try:
                cells.append(str(get(rows[n])))
            except (KeyError, TypeError, IndexError):
                cells.append("–")
        return f"| {label} | " + " | ".join(cells) + " |"
    head = ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    return "\n".join(head + [
        line("rotation vs markers (deg)", lambda r: r["rotation_vs_reference_deg"]),
        line("scale", lambda r: r["scale"]),
        line("shift at model centre (mm)", lambda r: r["shift_at_model_centre_mm"]),
        line("facet points mean / p90 / max (mm)", lambda r: " / ".join(map(str, r["facet_points_mm_mean_p90_max"]))),
        line("main-wall sheets in plane p50 / p90 / max (mm)",
             lambda r: " / ".join(map(str, r["sheets"]["main_in_plane_mm_p50_p90_max"]))),
        line("main-wall sheets off plane p50 (mm)", lambda r: r["sheets"]["main_off_plane_mm_p50"]),
        line("all sheets 3D p50 / p90 / max (mm)", lambda r: " / ".join(map(str, r["sheets"]["all_3d_mm_p50_p90_max"]))),
        line("passes the marker limits (8 / 15 mm)", lambda r: "yes" if r["sheets"]["passes_marker_limits"] else "no"),
    ]) + "\n"


def corners_placed(doc: dict, M, leave_out=()) -> dict:
    """{(sheet id, corner): scan world point} where placement M puts the model's sheet corners: with the stored marker
    placement as M, the reference that sheet numbers are taken against when no detections are at hand."""
    return {(m["id"], c): apply(M, np.array(x, float) / 1000) for m in doc.get("markers", [])
            if m["id"] not in set(leave_out) for c, x in enumerate(m["cornersWorldMm"])}
