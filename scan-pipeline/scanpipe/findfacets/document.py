"""The found surfaces as the app's wall-geometry document (version 1, no markers, `frameSource: "features"`)."""

import numpy as np

from .edges import SCAN_END, scan_ends_m
from .surface import UP, Surface

SCAN_END_NOTE_M = 0.3  # a shorter stretch where the scan stops is not worth a line


def world_frame(main: Surface) -> np.ndarray:
    """4x4 model (metres, x along the main wall, y into the wall, z up) to scan world; the origin is the main
    surface's bottom-left corner."""
    x = main.u - (main.u @ UP) * UP
    x /= np.linalg.norm(x)
    box = main.box()
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = x, np.cross(UP, x), UP
    M[:3, 3] = main.c + box[0] * main.u + box[2] * main.v
    return M


def number(surfaces: list[Surface], M: np.ndarray) -> list[Surface]:
    """The main surface first, the others from left to right, then upwards."""
    def key(s):
        p = (s.points.mean(0) - M[:3, 3]) @ M[:3, :3]
        return round(float(p[0]), 1), round(float(p[2]), 1)
    return surfaces[:1] + sorted(surfaces[1:], key=key)


def yaw_deg(n: np.ndarray, ref: np.ndarray) -> float:
    """Turn of a facet about the vertical against the reference, counter-clockwise seen from above."""
    a, b = (np.arctan2(m[0], -m[1]) for m in (n, ref))
    return float(np.degrees((a - b + np.pi) % (2 * np.pi) - np.pi))


def facet(s: Surface, fid: str, M: np.ndarray, ref: np.ndarray) -> dict:
    R = M[:3, :3]
    box, n = s.box(), s.n @ R
    origin = (s.c + box[0] * s.u + box[2] * s.v - M[:3, 3]) @ R * 1000
    poly = (s.polygon - [box[0], box[2]]) * 1000
    return {"id": fid, "origin": origin.round(2).tolist(), "u": (s.u @ R).round(6).tolist(),
            "v": (s.v @ R).round(6).tolist(), "normal": n.round(6).tolist(), "measuredAngleDeg": round(s.tilt, 3),
            "yawDeg": round(yaw_deg(n, ref), 3),
            "angleToReferenceFacetDeg": round(float(np.degrees(np.arccos(np.clip(n @ ref, -1, 1)))), 3),
            "extentMm": {"aMin": 0.0, "aMax": round(float(box[1] - box[0]) * 1000, 1),
                         "bMin": 0.0, "bMax": round(float(box[3] - box[2]) * 1000, 1)},
            "outlineMm": poly.round(1).tolist(), "markerIds": []}


def warnings(surfaces, unsure) -> list[str]:
    """One plain line per doubt, in the field the app shows."""
    return [f"surface {i}: {n}" for i, s in enumerate(surfaces) for n in s.notes] + \
        [f"surface {i}: the scan stops along {scan_ends_m(s):.1f} m of its edge; the wall may go on there"
         for i, s in enumerate(surfaces) if scan_ends_m(s) >= SCAN_END_NOTE_M] + \
        [f"not sure if wall: {s.area:.1f} m2, leaning {s.tilt:.0f} degrees ({why})" for s, why in unsure]


def edge_report(surfaces, unsure) -> list[dict]:
    """Each kept facet's outline edges (outlineMm coordinates) and what ends them; only `coverageEnd` is unsure."""
    ids = {id(s): str(i) for i, s in enumerate(surfaces)} | {id(s): f"u{k}" for k, (s, _) in enumerate(unsure)}
    out = []
    for i, s in enumerate(surfaces):
        corner = s.box()[[0, 2]]
        for e in s.edges:
            out.append({"facet": str(i), "fromMm": ((e["from"] - corner) * 1000).round(1).tolist(),
                        "toMm": ((e["to"] - corner) * 1000).round(1).tolist(), "kind": e["kind"],
                        "sure": e["kind"] != SCAN_END, "neighbour": ids.get(id(e["neighbour"]))})
    return out


def scan_report(surfaces, M, ref, unsure, left_out) -> dict:
    """What a person should look at: uncertain surfaces in full (could be added later), notes, what ends each outline
    edge, and what was dropped."""
    return {"unsure": [{"reason": why, "areaM2": round(s.area, 2), "views": s.views, "relief": round(s.relief, 3),
                        "facet": facet(s, f"u{k}", M, ref)} for k, (s, why) in enumerate(unsure)],
            "notes": [{"facet": str(i), "note": n} for i, s in enumerate(surfaces) for n in s.notes],
            "edges": edge_report(surfaces, unsure), "leftOut": left_out}


def name(s: Surface, i: int) -> str:
    return "Main surface" if i == 0 else "Kickboard" if s.kickboard else f"Surface {i}"


def build(surfaces: list[Surface], M: np.ndarray, unsure=(), left_out=()) -> dict:
    """`surfaces` in id order (main first)."""
    ref = surfaces[0].n @ M[:3, :3]
    segments = []
    for i, s in enumerate(surfaces):
        f = facet(s, str(i), M, ref)
        segments.append({"index": i, "name": name(s, i), "declared": False,
                         "declaredAngleDeg": None, "measuredAngleDeg": f["measuredAngleDeg"],
                         "declaredVsMeasuredDeg": None, "angleIsGravityReference": False, "facets": [f]})
    world = {"origin": "facet 0's bottom-left corner; x = along facet 0, y = into the wall, z = up", "up": [0.0, 0.0, 1.0],
             "gravityKnown": True, "referenceFacet": "0", "frameSource": "features", "gravitySource": "device",
             "scaleKnown": True, "scaleSource": "lidar", "anchored": False}
    quality = {"gravity": "device accelerometer", "facetDecisions": [],
               "checks": {"declaredVsMeasuredDeg": {}, "warnings": warnings(surfaces, unsure)},
               "scan": scan_report(surfaces, M, ref, unsure, list(left_out))}
    return {"version": 1, "units": "mm", "dictionary": "DICT_4X4_50", "idScheme": "plan", "markerSizeMm": 80.0,
            "world": world, "segments": segments, "markers": [], "cameras": [], "quality": quality}
