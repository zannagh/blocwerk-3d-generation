"""Job mode: one scan job of the Blocwerk server, from its bundle (job.json, model.json) and the scan's files to the
result zip. Evaluation, `facets` and the virtual `panels` are left out. A create job (no model in the bundle) runs
`facets` too: the surfaces found in the scan are the wall's new model, and `place` takes them as they are. The work
folder keeps the pipeline's output (`out/`), so a stopped job goes on at its first unfinished stage; COLMAP's Docker volumes are kept until the job
succeeds, and a resumed `dense` redoes only missing or broken depth maps.

<work>/status.json says what the run does (for the runner): `running` with the stage, then `succeeded` or `failed`
with the reason and whether another try may help.
"""

import hashlib
import json
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .. import cli, stages
from ..docker_runner import check_image
from ..package import ScanPackage
from ..placing import known_holds
from . import adopt, format as fmt, result, version

SKIPPED = ("eval-poses", "eval-surface", "facets", "panels")
STAGES = [name for name in cli.ORDER if name not in SKIPPED]
CREATE_STAGES = [name for name in cli.ORDER if name not in SKIPPED or name == "facets"]
REMOTE = ("sfm", "dense", "surface")  # the stages with a Docker volume
# a failure here is the scan's (too few camera positions; for a create job no wall or two in it), unless a tool or
# machine broke
SCENE = ("sfm", "poses", "facets")
MACHINE = (subprocess.CalledProcessError, OSError, MemoryError)


class Interrupted(Exception):
    """SIGTERM: the runner or the machine is stopping; the job goes on next time."""


def interrupt(signum, frame):
    raise Interrupted(f"stopped by signal {signum}")


class Refused(RuntimeError):
    """The job cannot succeed as it is (bad scan, wrong input): another try would fail the same way."""


def status(work: Path, state: str, **fields):
    fmt.write_json_atomic(work / fmt.STATUS_FILE, {"state": state, "updated": time.time(), **fields})


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def placement(job: fmt.Job, model: Path) -> str:
    """markers, holds or none; auto is markers when the wall has its markers on and the model has sheets."""
    if job.placement != "auto":
        return job.placement
    doc = json.loads(model.read_text(encoding="utf-8"))
    doc = json.loads(doc["Json"]) if isinstance(doc, dict) and "Json" in doc else doc
    has_sheets = isinstance(doc, dict) and bool(doc.get("markers"))
    return "markers" if job.wall_markers and has_sheets else "holds"


def holds_file(job: fmt.Job, work: Path) -> Path:
    """job.json's holds as the `place` stage reads them (none sent: an empty list, which `place` refuses)."""
    holds = job.holds or {}
    path = work / fmt.KNOWN_HOLDS_FILE
    doc = known_holds.document(holds.get("items") or [], holds.get("generation"), holds.get("offsetsMm"))
    if not path.exists() or json.loads(path.read_text(encoding="utf-8")) != doc:  # unchanged: `place` is not rerun
        fmt.write_json_atomic(path, doc)
    return path


def stages_of(job: fmt.Job) -> list[str]:
    return CREATE_STAGES if job.create else STAGES


def bundle_model(job: fmt.Job, bundle: Path) -> Path | None:
    """The bundle's model file, checked against the job; None for a create job, which has none."""
    if job.create:
        return None
    model = bundle / job.model_file
    if not model.is_file() or sha256(model) != job.model_sha256:
        raise Refused(f"the bundle's {job.model_file} is not the job's model (hash differs)")
    return model


def context(job: fmt.Job, bundle: Path, scan: Path, out: Path, colmap_image: str) -> stages.Context:
    """The pipeline's options for this job; the job's inputs are checked first."""
    model = bundle_model(job, bundle)
    try:
        package = ScanPackage.open(scan)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        raise Refused(f"the scan's manifest cannot be read: {error}") from error
    if not fmt.same_id(package.scan_id, job.scan_id):
        raise Refused(f"the scan's files are of scan {package.scan_id}, the job's is {job.scan_id}")
    missing = [p.file for p in job.photos if not (scan / p.file).is_file()]
    if missing:
        raise Refused(f"photo(s) missing from the scan: {', '.join(missing)}")
    ordered = sorted(job.photos, key=lambda p: (p.col, p.row) != (0, 0))  # the centre panel first
    mode = "scan" if job.create else placement(job, model)
    return stages.Context(package=package, out=out, wall_model=model, colmap_image=colmap_image, create=job.create,
                          place_by_markers=mode == "markers", keep_remote=True, resume_dense=True,
                          known_holds=holds_file(job, out.parent) if mode == "holds" else None,
                          photos=[scan / p.file for p in ordered] or None,
                          photo_panels={p.name: (p.col, p.row) for p in job.photos} or None)


def remove_containers(ctx: stages.Context | None):
    """After a stop: COLMAP containers of this job that still run are removed (the volumes stay for the next try)."""
    for name in REMOTE if ctx is not None and ctx.colmap_image else ():
        try:
            ctx.mesher(name).remove_containers()
        except (subprocess.CalledProcessError, OSError, SystemExit) as error:
            print(f"[job] could not remove the {name} containers: {error}", file=sys.stderr)


def release_volumes(ctx: stages.Context):
    """After success the job's Docker volumes go; a failure keeps them for the next try."""
    for name in REMOTE:
        try:
            ctx.mesher(name).cleanup()
        except (subprocess.CalledProcessError, OSError, SystemExit) as error:
            print(f"[job] could not remove the {name} volume (remove it by hand): {error}", file=sys.stderr)


def reason_of(error: BaseException, out: Path, stage: str | None) -> str:
    """A line for the wall's admins: the error, and for a failed command the last line of the stage's log."""
    text = str(error) or type(error).__name__
    if isinstance(error, subprocess.CalledProcessError) and stage:
        logs = sorted((out / stage).glob("*.log"), key=lambda p: p.stat().st_mtime)
        lines = [line for line in logs[-1].read_text(encoding="utf-8", errors="replace").splitlines()
                 if line.strip()] if logs else []
        text = f"{Path(str(error.cmd[0])).name} exited with {error.returncode}" + (f": {lines[-1]}" if lines else "")
    return (f"{stage}: {text}" if stage else text)[:1000]


def retryable(error: BaseException, stage: str | None) -> bool:
    """False when the same inputs would fail the same way; a missing Docker image or engine is the runner's to fix."""
    if isinstance(error, (Refused, fmt.JobError, result.ResultError)):
        return False
    message = str(error)
    if message.startswith("[colmap]") or isinstance(error, MACHINE) or isinstance(error, Interrupted):
        return True
    return not (message.startswith("[place] refused") or stage in SCENE)


def execute(job: fmt.Job, bundle: Path, scan: Path, work: Path, colmap_image: str, progress, held: dict) -> dict:
    out = work / "out"
    ctx = held["ctx"] = context(job, bundle, scan, out, colmap_image)
    checked = []

    def started(name):
        if name in REMOTE and not checked:  # only a stage that runs COLMAP needs Docker and the image
            checked.append(check_image(colmap_image))
        if name == "sfm":  # a new sparse model: depth maps of an earlier try no longer fit
            ctx.resume_dense = False
        progress(name)

    cli.run_stages(ctx, stages_of(job), on_start=started)
    progress("pack")
    doc = result.build(out, job, ctx.wall_model, version.describe(), work / fmt.RESULT_ZIP)
    release_volumes(ctx)
    return doc


def run(bundle: Path, scan: Path, work: Path, colmap_image: str) -> bool:
    """Runs the job; True when result.zip is written. status.json says what happened either way."""
    work.mkdir(parents=True, exist_ok=True)
    current, held = {"stage": None, "order": STAGES}, {}

    def progress(name):
        current["stage"] = name
        order = current["order"]
        index = order.index(name) + 1 if name in order else len(order)
        status(work, "running", stage=name, index=index, count=len(order), adopted=adopt.adopted(work / "out"))

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        job = fmt.read_job(bundle / fmt.JOB_FILE)
        current["order"] = stages_of(job)
        status(work, "running", stage="start", index=0, count=len(current["order"]), jobId=job.job_id)
        doc = execute(job, bundle, scan, work, colmap_image, progress, held)
    except (Exception, SystemExit) as error:  # every way a stage stops: the runner needs the reason
        traceback.print_exc()
        if isinstance(error, Interrupted):
            remove_containers(held.get("ctx"))
        status(work, "failed", stage=current["stage"], reason=reason_of(error, work / "out", current["stage"]),
               retryable=retryable(error, current["stage"]), adopted=adopt.adopted(work / "out"))
        return False
    finally:
        signal.signal(signal.SIGTERM, previous)
    status(work, "succeeded", result=fmt.RESULT_ZIP, files=len(doc["files"]),
           bytes=(work / fmt.RESULT_ZIP).stat().st_size, adopted=adopt.adopted(work / "out"))
    return True
