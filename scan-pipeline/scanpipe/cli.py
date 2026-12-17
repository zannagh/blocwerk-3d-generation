"""scan-process <package-dir> --out <dir> [--gpu-host | --colmap-image image]
    [--wall-model model.json [--place-by-markers | --place-by-holds holds.json]]
    [--reference first-scan/facets] [--ground-truth dir] [--photos ...]

Runs the stages in order. Each stage writes <out>/<stage>/ and, when it finished, a marker
<out>/.done/<stage>.json with its stats and runtime; a rerun skips finished stages
(--from <stage> reruns that stage and everything after it).
"""

import argparse
import json
import os
import time
from pathlib import Path

from . import bench, stages
from .package import ScanPackage

ORDER = ["keyframes", "sfm", "poses", "eval-poses", "dense", "surface", "eval-surface", "facets", "place", "ortho", "cloud", "photos",
         "photo-lens", "panels", "report", "viewer"]


def parse(argv=None):
    p = argparse.ArgumentParser(prog="scan-process", description=__doc__.splitlines()[0])
    p.add_argument("package", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu-host", action="store_true", help="run COLMAP (SfM, MVS) on the GPU host over ssh")
    p.add_argument("--colmap-image", help="run COLMAP (SfM, MVS, surface meshing) in this CUDA Docker image on this"
                   " machine; the image must be there already")
    p.add_argument("--wall-model", type=Path, help="wall geometry model.json; without it the facets stage finds the surfaces in the scan")
    p.add_argument("--reference", type=Path, help="facets/ folder of this wall's first scan: place this scan on it "
                   "(size adjusted); a doubtful match stops the run")
    p.add_argument("--place-by-markers", action="store_true", help="place --wall-model by its marker sheets in this "
                   "scan (size adjusted, angles from the phone's up); a doubtful fit stops the run")
    p.add_argument("--place-by-holds", type=Path, metavar="HOLDS_JSON", help="place --wall-model by these known holds "
                   "(blocwerk-known-holds/1) found again in the scan's relief (size adjusted, angles from the phone's "
                   "up); a doubtful fit stops the run")
    p.add_argument("--ground-truth", type=Path, help="home wall model dir (model.json, splat) for evaluation only")
    p.add_argument("--photos", type=Path, nargs="+", help="still photos of the wall (files or folders; HEIC, JPEG):"
                   " registered, used as colour reference and as photo-view panels")
    p.add_argument("--from", dest="start", choices=ORDER, help="rerun from this stage")
    p.add_argument("--only", choices=ORDER, help="run just this stage")
    p.add_argument("--remove-floor", action="store_true",
                   help="web mesh: take floor and mats out in front of a low kickboard (off by default; check the result:"
                        " it can also take a volume level with the mat or sloping into it, and level ledges over 45 cm deep)")
    p.add_argument("--keep-remote", action="store_true", help="keep the job's data on the GPU host or in its Docker volume")
    p.add_argument("--resume-dense", action="store_true", help="dense: keep the job's depth maps of a cut-off run and"
                   " redo only the empty or truncated ones (the run before must have kept its data: --keep-remote;"
                   " give it again to keep resuming)")
    args = p.parse_args(argv)
    if args.gpu_host and args.colmap_image:
        p.error("--gpu-host and --colmap-image are two places to run COLMAP: give one")
    if args.place_by_markers and not args.wall_model:
        p.error("--place-by-markers needs --wall-model (the marker model to place)")
    if args.place_by_holds and (not args.wall_model or args.place_by_markers):
        p.error("--place-by-holds needs --wall-model and is another way than --place-by-markers: give one")
    if args.reference and args.wall_model:
        p.error("--reference places this scan's own surfaces on the first scan's: leave out --wall-model")
    return args


def finished(marker: Path, fn, ctx) -> bool:
    """A stage is finished if its .done marker's inputs are the current ones and its output is whole."""
    if not marker.exists():
        return False
    return json.loads(marker.read_text(encoding="utf-8")).get("inputs") == fn.inputs(ctx) and fn.intact(ctx)


def main(argv=None):
    args = parse(argv)
    out = args.out.expanduser().resolve()
    package = ScanPackage.open(args.package)
    ctx = stages.Context(package=package, out=out, gpu_host=args.gpu_host, wall_model=args.wall_model,
                         ground_truth=args.ground_truth, keep_remote=args.keep_remote, remove_floor=args.remove_floor, photos=args.photos,
                         reference=args.reference, place_by_markers=args.place_by_markers,
                         known_holds=args.place_by_holds,
                         colmap_image=args.colmap_image, resume_dense=args.resume_dense)
    todo = [args.only] if args.only else ORDER[ORDER.index(args.start):] if args.start else ORDER
    run_stages(ctx, todo, forced=bool(args.start or args.only))


def run_stages(ctx, todo, forced=False, on_start=None):
    """Runs the stages named in `todo` in order, skipping finished and not applicable ones. `on_start(name)` is called
    before a stage runs (job mode reports it)."""
    done = ctx.out / ".done"
    done.mkdir(parents=True, exist_ok=True)
    iteration = bench.iteration_id()
    for name in todo:
        marker = done / f"{name}.json"
        fn = stages.STAGES[name]
        if finished(marker, fn, ctx) and not forced:
            print(f"[{name}] done earlier, skipped", flush=True)
            continue
        if not fn.applies(ctx):
            print(f"[{name}] not applicable, skipped", flush=True)
            continue
        if on_start:
            on_start(name)
        print(f"[{name}] running", flush=True)
        marker.unlink(missing_ok=True)  # a run that fails leaves the stage unfinished
        start = time.time()
        ctx.remote_peaks = None
        stats = fn(ctx)
        seconds = round(time.time() - start, 1)
        row = bench.record(ctx.out, iteration, name, seconds, ctx.host_of(name), stats, ctx.remote_peaks)
        partial = marker.with_name(marker.name + ".part")  # a marker is whole or not there
        with open(partial, "w", encoding="utf-8") as handle:
            json.dump({"stage": name, "seconds": seconds, "host": ctx.host_of(name), "iteration": iteration,
                       "inputs": fn.inputs(ctx), "benchmark": row, "stats": stats}, handle, indent=1)
        os.replace(partial, marker)
        print(f"[{name}] finished in {seconds:.0f} s: {json.dumps(stats)[:400]}", flush=True)

if __name__ == "__main__":
    main()
