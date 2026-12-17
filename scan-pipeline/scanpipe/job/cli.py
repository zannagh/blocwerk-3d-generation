"""scan-job: the pipeline as one job of the Blocwerk server.

  scan-job run   --bundle <dir> --scan <dir> --work <dir> --colmap-image <image>
  scan-job adopt --bundle <dir> --work <dir> --from <earlier out dir> --stages keyframes sfm poses dense surface [--trust]
  scan-job pack  --bundle <dir> --work <dir> [--placed-with <model file place used>]

`--bundle` is the unpacked job bundle (job.json, model.json), `--scan` the scan's files as uploaded (manifest.json
and the files it names), `--work` the job's own folder (kept between tries). `run` writes <work>/result.zip and
<work>/status.json; exit code 0 when the result is written, 1 when the job failed (status.json says why), 2 for wrong
arguments. `adopt` takes finished stages of an earlier run of the same scan; `pack` builds the zip from the output
as it is, without running a stage.
"""

import argparse
import sys
from pathlib import Path

from . import adopt, format as fmt, result, run, version


def parse(argv):
    p = argparse.ArgumentParser(prog="scan-job", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    go = sub.add_parser("run", help="run the job (goes on after the last finished stage)")
    take = sub.add_parser("adopt", help="take finished stages of an earlier run of this scan")
    pack = sub.add_parser("pack", help="build result.zip from the output as it is")
    for command in (go, take, pack):
        command.add_argument("--bundle", type=Path, required=True)
        command.add_argument("--work", type=Path, required=True)
    go.add_argument("--scan", type=Path, required=True)
    go.add_argument("--colmap-image", required=True, help="COLMAP's CUDA Docker image (must be on this machine)")
    pack.add_argument("--placed-with", type=Path, help="the model file `place` used, when it was not the bundle's "
                      "(an exported model row): accepted when its document equals the bundle model's")
    take.add_argument("--from", dest="source", type=Path, required=True)
    take.add_argument("--stages", nargs="+", required=True, choices=list(adopt.ADOPTABLE))
    take.add_argument("--trust", action="store_true", help="take stages the earlier run did not mark finished (a run "
                      "made by hand, checked); their files must still be there and not empty")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse(argv)
    work = args.work.expanduser().resolve()
    bundle = args.bundle.expanduser().resolve()
    if args.command == "run":
        return 0 if run.run(bundle, args.scan.expanduser().resolve(), work, args.colmap_image) else 1
    try:
        job = fmt.read_job(bundle / fmt.JOB_FILE)
        if args.command == "adopt":
            brought = adopt.adopt(args.source.expanduser(), work / "out", args.stages, job.scan_id, args.trust)
            print(f"[adopt] {len(brought)} item(s): {', '.join(brought)}")
            return 0
        model = None if job.create else bundle / job.model_file
        doc = result.build(work / "out", job, model, version.describe(), work / fmt.RESULT_ZIP,
                           args.placed_with.expanduser().resolve() if args.placed_with else None)
        print(f"[pack] {work / fmt.RESULT_ZIP}: {len(doc['files'])} files")
        return 0
    except (fmt.JobError, adopt.AdoptError, result.ResultError, OSError) as error:
        print(f"[{args.command}] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
