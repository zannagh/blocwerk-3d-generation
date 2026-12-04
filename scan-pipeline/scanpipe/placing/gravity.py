"""A placed model with the phone's up instead of the up its markers gave: the wall angles a person sees come from the
scan (the phone's gravity), the shape and the ids stay those of the model."""

import copy

import numpy as np

from .similarity import parts

SCAN_UP = np.array([0.0, 1.0, 0.0])


def phone_up(M: np.ndarray) -> np.ndarray:
    """The phone's up in model coordinates (unit length)."""
    _, R, _ = parts(M)
    up = R.T @ SCAN_UP
    return up / np.linalg.norm(up)


def lean_deg(normal, up: np.ndarray) -> float:
    """Lean out of the vertical: + overhang, 90 = roof, -90 = floor."""
    n = np.asarray(normal, float)
    return float(np.degrees(np.arcsin(np.clip(-(n / np.linalg.norm(n)) @ up, -1, 1))))


def segment_lean(segment: dict, up: np.ndarray) -> float:
    """The segment's lean from the mean of its facets' normals."""
    n = np.mean([np.asarray(f["normal"], float) / np.linalg.norm(f["normal"]) for f in segment["facets"]], 0)
    return lean_deg(n, up)


def with_phone_up(doc: dict, M: np.ndarray) -> tuple[dict, dict]:
    """(the document with world.up and every measured angle from the phone, {segment index: [markers', phone's]})."""
    out = copy.deepcopy(doc)
    up = phone_up(M)
    old_up = np.asarray(doc.get("world", {}).get("up") or [0, 0, 1], float)
    out["world"] = {**out.get("world", {}), "up": up.round(6).tolist(), "gravityKnown": True,
                    "gravitySource": "device"}
    changed = {}
    checks = out.setdefault("quality", {}).setdefault("checks", {})
    listed = checks.get("declaredVsMeasuredDeg") or {}
    for seg in out["segments"]:
        for f in seg["facets"]:
            f["measuredAngleDeg"] = round(lean_deg(f["normal"], up), 3)
        before = round(segment_lean(seg, old_up / np.linalg.norm(old_up)), 3)
        seg["measuredAngleDeg"] = round(segment_lean(seg, up), 3)
        changed[str(seg["index"])] = [before, seg["measuredAngleDeg"]]
        if seg.get("declaredAngleDeg") is not None:
            seg["declaredVsMeasuredDeg"] = round(seg["measuredAngleDeg"] - seg["declaredAngleDeg"], 3)
            if str(seg["index"]) in listed:
                listed[str(seg["index"])] = seg["declaredVsMeasuredDeg"]
            if seg["index"] == 0 and "seg0DeclaredVsMeasuredDeg" in checks:
                checks["seg0DeclaredVsMeasuredDeg"] = seg["declaredVsMeasuredDeg"]
    quality = out["quality"]
    quality["gravity"] = "phone (scan placed on this model; angles from the phone's up)"
    quality["gravityBefore"] = {"up": old_up.round(6).tolist(), "measuredAngleDeg": {k: v[0] for k, v in changed.items()}}
    return out, changed
