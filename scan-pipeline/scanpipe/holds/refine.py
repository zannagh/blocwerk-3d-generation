"""scan-holds <pipeline out dir> <model.json> <detections.json> --facet <id> --out <file> [--colour]

Reads the app detector's boxes for one facet (a list of {"id", "a", "b", "half", "conf", "panel", "x", "y"}; a, b, half
in mm on the facet plane; panel a name from panels.json, or anything else for an orthophoto box), drops what the 3D
surface rules out, merges duplicates across panels and writes each remaining hold with its outline (facet mm).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2

from . import filters, heightmap, patch
from .detection import Detection
from .fuse import fuse_outlines
from .locate import lift
from .outlines import add_outlines

FIELDS = ("id", "a", "b", "half", "conf", "panel", "x", "y")


def refine(hm, dets, cameras=None, facet=None, rules=None, image=None):
    """cameras: panels.json's `panels` by name; only detections whose panel is in it are lifted."""
    rules, cameras = rules or filters.Rules(), cameras or {}
    placed = [lift(hm, d, cameras[d.panel], facet) if d.panel in cameras else d for d in dets]
    return add_outlines(hm, filters.apply(hm, placed, rules), rules.outline_min_mm2, image)


def model_of(model_json: Path) -> dict:
    doc = json.loads(Path(model_json).read_text(encoding="utf-8"))
    return json.loads(doc["Json"]) if "Json" in doc else doc


def facet_of(model_json: Path, fid: str) -> dict:
    doc = model_of(model_json)
    facets = [f for s in doc["segments"] for f in s["facets"]]
    found = next((f for f in facets if str(f["id"]) == fid), None)
    if found is None:
        raise SystemExit(f"scan-holds: no facet {fid!r} in {model_json}; it has {', '.join(str(f['id']) for f in facets)}")
    return found


def usable(dets: list[Detection], cameras: dict) -> list[Detection]:
    """Drops (with a warning) detections of a perspective panel that lack the box centre x and y."""
    kept = []
    for d in dets:
        if d.panel in cameras and (d.x is None or d.y is None):
            print(f"scan-holds: skipping {d.id}: panel {d.panel} is a perspective view but the detection has no x/y",
                  file=sys.stderr)
        else:
            kept.append(d)
    return kept


def facet_image(ortho: Path, fid: str, hm):
    img = cv2.imread(str(ortho / f"facet-{fid}.jpg"))
    return None if img is None else cv2.resize(img, hm.height.shape[::-1], interpolation=cv2.INTER_AREA)


def row(d: Detection) -> dict:
    return {"id": d.id, "a": round(d.a, 1), "b": round(d.b, 1), "half": round(d.half, 1), "conf": round(d.conf, 3),
            "panel": d.panel, "grown": d.grown, "outlineMm": d.outline}


def weight(text: str) -> tuple[str, float]:
    """`name=factor` from the command line; a factor is a number, 0 or more."""
    name, sep, factor = text.rpartition("=")
    try:
        value = float(factor)
    except ValueError:
        value = -1.0
    if not sep or not name or not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=FACTOR with a factor of 0 or more")
    return name, value


def rules_from(args, p) -> filters.Rules:
    if args.min_views < 0:
        p.error("--min-views must be 0 or more")
    if not math.isfinite(args.min_support) or args.min_support < 0:
        p.error("--min-support must be 0 or more")
    if args.min_views and args.min_support:
        p.error("use --min-views or --min-support, not both")
    if args.weight and not args.min_support:
        p.error("--weight needs --min-support")
    return filters.Rules(min_views=args.min_views, min_support=args.min_support, weights=dict(args.weight))


def arguments() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scan-holds", description=__doc__.splitlines()[0])
    p.add_argument("pipeline", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("detections", type=Path)
    p.add_argument("--facet", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--colour", action="store_true", help="also sharpen the outlines with the orthophoto's colour")
    p.add_argument("--min-views", type=int, default=0, metavar="N",
                   help="keep only holds that N different images (panel names) show; replaces the merge (off: 0)")
    p.add_argument("--min-support", type=float, default=0.0, metavar="S",
                   help="instead keep holds whose best confidences, summed over the images, reach S (off: 0)")
    p.add_argument("--weight", type=weight, action="append", default=[], metavar="NAME=FACTOR",
                   help="count the image NAME this much in that sum (default 1; repeatable)")
    p.add_argument("--image-outlines", type=Path, metavar="FILE",
                   help='outlines traced in the image, {id: {"outlineMm", "sure"}}: fused with the 3D shape')
    p.add_argument("--patches", type=Path, metavar="FILE", help="also write a compact 3D patch per hold (needs --scan-id)")
    p.add_argument("--scan-id", help="the scan's id, stored with the patches")
    return p


def write_patches(args, hm, kept, facet) -> None:
    world = model_of(args.model).get("world") or {}
    up = world.get("up") if world.get("gravityKnown") else None
    args.patches.write_text(json.dumps(patch.document(hm, kept, facet, args.scan_id, up), separators=(",", ":"), allow_nan=False), encoding="utf-8")


def main(argv=None):
    p = arguments()
    args = p.parse_args(argv)
    rules = rules_from(args, p)
    if args.patches and not args.scan_id:
        p.error("--patches needs --scan-id")
    facet = facet_of(args.model, args.facet)
    e = facet["extentMm"]
    hm = heightmap.load(args.pipeline / "ortho" / f"height-{args.facet}.png", e["aMin"], e["bMax"])
    panels = args.pipeline / "panels" / "panels.json"
    cameras = json.loads(panels.read_text(encoding="utf-8"))["panels"] if panels.exists() else {}
    dets = [Detection(**{k: r[k] for k in FIELDS if k in r}) for r in json.loads(args.detections.read_text(encoding="utf-8"))]
    dets = usable(dets, cameras)
    image = facet_image(args.pipeline / "ortho", args.facet, hm) if args.colour else None
    kept = refine(hm, dets, cameras, facet, rules, image)
    if args.image_outlines:
        counts = fuse_outlines(hm, kept, json.loads(args.image_outlines.read_text(encoding="utf-8")))
        print("image outlines: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in counts.items()))
    if args.patches:
        write_patches(args, hm, kept, facet)
    args.out.write_text(json.dumps({"version": 1, "facet": args.facet, "holds": [row(d) for d in kept]}), encoding="utf-8")
    print(f"{len(dets)} detections -> {len(kept)} holds, {sum(d.outline is not None for d in kept)} with outline")


if __name__ == "__main__":
    main()
