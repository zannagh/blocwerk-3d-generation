"""How good a placement is, as one figure: the accuracy A (mm), a grade, the warnings behind it, tips for a better
scan, and the scan's size against the stored model. Written into placement.json as `report`, which result.json carries
as its `placement` block (blocwerk-scan-result/1).

A = sqrt(p90^2 + size^2), rounded to 0.5 mm:
- p90: the main wall's left-out holds in plane, 90 % mark (hold_fit.judge);
- size: how far the holds' own size would move the wall's ends, |scale_holds_vs_kept_pct| / 100 x half the main
  wall's width. When no opposing pair pins a size taken from the ICP, at least how far that size is off the stored
  model (|start_scale - 1|), and at least SIZE_UNPINNED_FLOOR: nothing confirms which of the two is right.
On the scans so far A was 11.5 to 12.5 mm while the real error against the sheets was 9 to 14 mm (p90).

Grade: good A <= GOOD_MM, fair up to FAIR_MM, poor above; any warning in POOR_WARNINGS makes it poor whatever A is.
Both limits can be set from the environment (BLOCWERK_GRADE_GOOD_MM, BLOCWERK_GRADE_FAIR_MM) until real scans
retune them. A placement by markers is judged by its left-out sheets' p90 alone: the sheets fix the size.
"""

import math
import os

GOOD_MM = float(os.environ.get("BLOCWERK_GRADE_GOOD_MM", "15"))
FAIR_MM = float(os.environ.get("BLOCWERK_GRADE_FAIR_MM", "20"))
SIZE_UNPINNED_FLOOR = 0.0025  # of half the width: what an unpinned size may be off and go unnoticed
MAX_TIPS = 3

# warning code: (tip code, the tip as the user reads it); the order is the tips' order
WARNINGS = {
    "few-holds-found": ("film-closer", "Film closer, 1-1.5 m from the wall, so the holds stand out."),
    "holds-in-one-line": ("cover-whole-wall", "Cover the whole wall, left to right and top to bottom."),
    "size-unconfirmed": ("film-wall-ends", "Film both ends of the wall and the walls beside it."),
    "size-unpinned": ("film-wall-ends", "Film both ends of the wall and the walls beside it."),
    "left-out-high": ("move-slowly", "Move slowly, in steady light, with no one climbing."),
    "main-plane-off": ("floor-in-view", "Start with the floor and kickboard in view."),
    "size-check-failed": ("film-wall-ends", "Film both ends of the wall and the walls beside it."),
}
POOR_WARNINGS = {"few-holds-found", "holds-in-one-line", "main-plane-off", "size-unconfirmed"}
TIPS = dict(WARNINGS.values())
FALLBACK_TIP = "move-slowly"  # poor by A alone, with nothing more specific to say


def round_half(x: float) -> float:
    return math.floor(x * 2 + 0.5) / 2


def accuracy_mm(numbers: dict, half_width_mm: float) -> float:
    """A for a placement by holds."""
    p90 = float(numbers["left_out_in_plane_mm_p50_p90_max"][1])
    share = abs(float(numbers.get("scale_holds_vs_kept_pct", 0.0))) / 100
    if numbers.get("size_unpinned") and not numbers.get("size_kept"):  # a kept size was not fitted to pin
        share = max(share, abs(float(numbers.get("start_scale", 1.0)) - 1), SIZE_UNPINNED_FLOOR)
    return round_half(math.hypot(p90, share * half_width_mm))


def grade_of(accuracy: float, warnings: list[str]) -> str:
    if any(w in POOR_WARNINGS for w in warnings) or accuracy > FAIR_MM:
        return "poor"
    return "good" if accuracy <= GOOD_MM else "fair"


def tips_for(grade: str, warnings: list[str]) -> list[str]:
    """Up to MAX_TIPS tip codes for a poor scan, from its warnings; none for a good or fair one."""
    if grade != "poor":
        return []
    tips = list(dict.fromkeys(WARNINGS[w][0] for w in WARNINGS if w in warnings))
    return (tips or [FALLBACK_TIP])[:MAX_TIPS]


def size_vs_model(scale: float, width_mm: float, height_mm: float) -> dict:
    """The size the scan measured against the stored model: the factor, and the main wall's [stored, scan] size."""
    return {"scale": round(float(scale), 5), "widthMm": [round(width_mm), round(width_mm * scale)],
            "heightMm": [round(height_mm), round(height_mm * scale)]}


def report(method: str, accuracy: float, warnings: list[str], size: dict | None) -> dict:
    """The `placement` block of result.json; without `sizeVsModel` when there is no size to report."""
    grade = grade_of(accuracy, warnings)
    return {"method": method, "accuracyMm": accuracy, "grade": grade, "warnings": list(warnings),
            "tips": tips_for(grade, warnings), **({"sizeVsModel": size} if size else {})}


def by_holds(numbers: dict, warnings: list[str], width_mm: float, height_mm: float) -> dict:
    """A placement by holds; the size reported is the one the placement fitted (1.0 when it kept the model's own size,
    a model made from a scan). No size report when the size-free check of a kept size failed (start.py)."""
    failed = numbers.get("size_check_failed")
    size = None if failed else size_vs_model(numbers["scale"], width_mm, height_mm)
    return report("holds", accuracy_mm(numbers, width_mm / 2), warnings, size)


def by_markers(numbers: dict, width_mm: float, height_mm: float) -> dict:
    accuracy = round_half(float(numbers["left_out_in_plane_mm_p50_p90_max"][1]))
    return report("markers", accuracy, [], size_vs_model(numbers["scale"], width_mm, height_mm))


def told(block: dict) -> str:
    """One line for the stage's log."""
    line = f"[place] accuracy {block['accuracyMm']} mm, grade {block['grade']}"
    if block["warnings"]:
        line += f"; warnings: {', '.join(block['warnings'])}"
    return line + "".join(f"\n[place] tip: {TIPS[t]}" for t in block["tips"])
