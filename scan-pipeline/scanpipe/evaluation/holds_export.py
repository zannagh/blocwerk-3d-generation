"""A read-only export of a wall's holds (the server's Holds rows, CSV with a header) as a known-holds file.

    python -m scanpipe.evaluation.holds_export <holds.csv> <known-holds.json> [--generation N]

Columns used: Id, FacetId, PlaneAMm, PlaneBMm, WidthMm, HeightMm (as the database names them; case ignored). Empty
cells are null; rows without a facet or a position are kept and left out by the reader.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from ..placing.known_holds import document, parse

COLUMNS = {"id": "id", "facetid": "facet", "planeamm": "aMm", "planebmm": "bMm", "widthmm": "widthMm",
           "heightmm": "heightMm"}


def value(text: str, key: str):
    if text is None or text.strip() == "" or text.strip().upper() == "NULL":
        return None
    return text.strip() if key in ("id", "facet") else float(text)


def items(rows) -> list[dict]:
    out = []
    for row in rows:
        named = {COLUMNS[k.strip().strip('"').lower()]: v for k, v in row.items() if k and k.strip().strip('"').lower()
                 in COLUMNS}
        out.append({key: value(text, key) for key, text in named.items()})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="holds-export", description=__doc__.splitlines()[0])
    p.add_argument("csv", type=Path)
    p.add_argument("json", type=Path)
    p.add_argument("--generation", type=int)
    args = p.parse_args(argv)
    with open(args.csv, newline="", encoding="utf-8") as handle:
        doc = document(items(csv.DictReader(handle)), args.generation)
    holds = parse(doc)
    args.json.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"{len(holds)} holds with a facet position, {holds.skipped} without, written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
