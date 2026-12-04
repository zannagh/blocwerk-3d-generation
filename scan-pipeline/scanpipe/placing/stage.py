"""Stage `place` as the pipeline runs it: what makes it run again, what it clears, and the first scan's frame."""

import hashlib
import json
from pathlib import Path

from ..findfacets.run import load_surfaces
from . import run
from .refusal import PlacementRefused

USED = "reference-for.json"  # in a first scan's facets/: the scans placed on it


def digest(*files: Path) -> str:
    """Content of the files a placement is made from."""
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes() if f.exists() else b"missing")
    return h.hexdigest()[:16]


def inputs(out: Path, reference: Path | None, wall_model: Path | None, by_markers: bool) -> dict | None:
    """A changed reference, model, camera poses or found surfaces reruns `place`; None: nothing to place."""
    scan = digest(out / "poses.json", out / "facets" / "surfaces.npz")
    if reference:
        return {"by": "reference scan", "reference": digest(reference / "model.json", reference / "cloud.npz"),
                "scan": scan}
    if by_markers and wall_model:
        return {"by": "markers", "model": digest(wall_model), "scan": scan}
    return None


def placed(out: Path, reference: Path | None) -> tuple[Path, Path] | None:
    """(the placed model, its placement) when `place` placed one: the marker model with the phone's angles, or the
    first scan's model; None otherwise."""
    placement = out / "place" / "placement.json"
    if not placement.exists():
        return None
    if json.loads(placement.read_text(encoding="utf-8"))["method"] == "markers":
        return out / "place" / "model.json", placement
    return (reference / "model.json", placement) if reference else None


def clear(out: Path):
    for name in ("placement.json", "refused.json", "model.json", run.DETECTIONS):
        (out / "place" / name).unlink(missing_ok=True)


def mark_used(reference: Path, out: Path):
    """Notes in the first scan that this scan was placed on its frame."""
    path = reference / USED
    used = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if str(out) not in used:
        path.write_text(json.dumps(used + [str(out)], indent=1), encoding="utf-8")


def used_by(out: Path) -> list[str]:
    """Scans placed on this scan's frame; its facets must then stay as they are."""
    path = out / "facets" / USED
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def place(out: Path, reference: Path | None, wall_model: Path | None, by_markers: bool) -> dict:
    """Places by the reference scan, or by the model's markers; without either, an old placement is removed.
    A refusal stops the run."""
    if inputs(out, reference, wall_model, by_markers) is None:
        clear(out)
        return {"placed": False}
    try:
        if reference:
            numbers = run.by_reference(out, reference, load_surfaces(out))
            mark_used(reference, out)
            return numbers
        return run.by_markers(out, wall_model)
    except PlacementRefused as refused:
        raise SystemExit("[place] refused, nothing placed: " + "; ".join(refused.reasons)) from refused
