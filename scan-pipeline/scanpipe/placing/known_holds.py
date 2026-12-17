"""The wall's known holds, as the server sends them for one generation: the facet each sits on and its centre in that
facet's millimetres (a along u, b along v, from the facet's origin), with its size when measured.

File (`--place-by-holds`, and what job mode writes from job.json's `holds`):
`{"schema": "blocwerk-known-holds/1", "generation": 8, "items": [{"id", "facet", "aMm", "bMm", "widthMm", "heightMm"}],
"offsetsMm": {"0": [-3.3, 7.0]}}`. Entries without a facet or a position are left out (counted in `skipped`); width and
height may be null. `offsetsMm` (optional) is the wall's calibration: per facet, how far the scan finds the holds from
their stored positions (hold_calibration.py); it is added to every position on that facet.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = "blocwerk-known-holds/1"


@dataclass
class KnownHolds:
    ids: list[str]
    facet: np.ndarray  # facet id per hold, as text
    ab: np.ndarray  # (n, 2) centre on the facet, model metres
    size: np.ndarray  # (n, 2) width along u, height along v, metres; nan when not measured
    generation: int | None = None
    skipped: int = 0
    offsets: dict | None = None  # facet -> (da, db) metres added to the stored positions

    def __len__(self) -> int:
        return len(self.ids)

    def on(self, facet_id: str) -> np.ndarray:
        """Indices of the holds on that facet."""
        return np.flatnonzero(self.facet == str(facet_id))


def number(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) else None


def parse(doc: dict) -> KnownHolds:
    """The holds of a known-holds document (or of job.json's `holds`)."""
    if not isinstance(doc, dict):
        raise ValueError("known holds: not an object")
    items = doc.get("items")
    if not isinstance(items, list):
        raise ValueError("known holds: no items list")
    ids, facet, ab, size, skipped = [], [], [], [], 0
    for item in items:
        a, b = (number(item.get(k)) if isinstance(item, dict) else None for k in ("aMm", "bMm"))
        if a is None or b is None or item.get("facet") in (None, ""):
            skipped += 1
            continue
        ids.append(str(item.get("id", len(ids))))
        facet.append(str(item["facet"]))
        ab.append((a / 1000, b / 1000))
        size.append(tuple(np.nan if number(item.get(k)) is None else number(item.get(k)) / 1000
                          for k in ("widthMm", "heightMm")))
    generation = doc.get("generation")
    offsets = offsets_of(doc.get("offsetsMm"))
    ab = np.array(ab, float).reshape(-1, 2)
    for k, f in enumerate(facet):
        ab[k] += offsets.get(f, (0.0, 0.0))
    return KnownHolds(ids, np.array(facet, dtype=object), ab, np.array(size, float).reshape(-1, 2),
                      generation if isinstance(generation, int) else None, skipped, offsets or None)


def offsets_of(value) -> dict:
    """{facet: (da, db) in metres} from `offsetsMm`; anything malformed is refused."""
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(isinstance(v, list) and len(v) == 2 and all(number(x) is not None
                                                                                        for x in v)
                                              for v in value.values()):
        raise ValueError("known holds: offsetsMm must map a facet to [a, b] in mm")
    return {str(k): (v[0] / 1000, v[1] / 1000) for k, v in value.items()}


def load(path: Path) -> KnownHolds:
    return parse(json.loads(Path(path).read_text(encoding="utf-8")))


def document(items: list[dict], generation: int | None, offsets_mm: dict | None = None) -> dict:
    """The file `--place-by-holds` reads."""
    doc = {"schema": SCHEMA, "generation": generation, "items": items}
    return {**doc, "offsetsMm": offsets_mm} if offsets_mm else doc
