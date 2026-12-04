"""The pipeline stages as functions of a shared context (see cli.py for the order)."""

import socket
from dataclasses import dataclass
from pathlib import Path

from . import align, dense, keyframes, ortho, panels, photo_lens, photos, photos_io, report, sfm, surface, viewer, viewer_store
from .package import ScanPackage
from .runner import LocalRunner, PcRunner

STAGES = {}


@dataclass
class Context:
    package: ScanPackage
    out: Path
    gpu_pc: bool = False
    wall_model: Path | None = None
    ground_truth: Path | None = None
    keep_remote: bool = False
    remote_peaks: dict | None = None
    photos: list[Path] | None = None
    remove_floor: bool = False

    def dir(self, name: str) -> Path:
        d = self.out / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def runner(self, name: str):
        workdir = self.dir(name)
        if self.gpu_pc:
            return PcRunner(workdir, f"{self.package.scan_id[:8]}-{name}")
        return LocalRunner(workdir)

    def host_of(self, name: str) -> str:
        return "gpu-pc" if self.gpu_pc and name in ("sfm", "dense") else socket.gethostname()

    def gt_model(self) -> Path | None:
        return self.ground_truth / "model.json" if self.ground_truth else None


def photo_inputs(ctx: Context):
    """The photo files a run was given (None without --photos); a changed set reruns the stages that use them."""
    return photos_io.photo_inputs(ctx.photos) if ctx.photos else None


def lens_inputs(ctx: Context):
    """The photo files, and whether the cameras on disk have been refitted: a rerun of `photos` undoes that."""
    return {"photos": photo_inputs(ctx), "applied": photo_lens.applied(ctx.out)} if ctx.photos else None


def camera_inputs(ctx: Context):
    """The photo files and the cameras they are rendered from."""
    return {"photos": photo_inputs(ctx), "cameras": photo_lens.cameras_digest(ctx.out)} if ctx.photos else None


def viewer_inputs(ctx: Context):
    """The cameras and everything the tiles are rendered from."""
    if not ctx.photos or not ctx.wall_model or not (ctx.out / "surface" / "mesh.ply").exists():
        return None
    return {**camera_inputs(ctx), "scan": viewer_store.stamps(ctx.out, ctx.wall_model),
            "web": viewer_store.digests(ctx.out, viewer_store.WEB)}


def stage(name: str, applies=lambda ctx: True, inputs=lambda ctx: None, intact=lambda ctx: True):
    """`inputs(ctx)` is stored in the stage's .done marker; a rerun skips the stage only if it is unchanged and
    `intact(ctx)` still finds what the stage wrote."""
    def wrap(fn):
        fn.applies = applies
        fn.inputs = inputs
        fn.intact = intact
        STAGES[name] = fn
        return fn
    return wrap


@stage("keyframes")
def run_keyframes(ctx: Context) -> dict:
    return keyframes.run(ctx.package, ctx.dir("keyframes"))


@stage("sfm")
def run_sfm(ctx: Context) -> dict:
    runner = ctx.runner("sfm")
    stats = sfm.run(ctx.package, ctx.dir("keyframes"), ctx.dir("sfm"), runner)
    ctx.remote_peaks = runner.peaks
    if ctx.gpu_pc and not ctx.keep_remote:
        runner.cleanup()
    return stats


@stage("poses")
def run_poses(ctx: Context) -> dict:
    return align.run(ctx.package, ctx.dir("sfm") / "sparse", ctx.out)


@stage("eval-poses", applies=lambda ctx: ctx.ground_truth is not None)
def run_eval_poses(ctx: Context) -> dict:
    from .evaluation import poses as eval_poses
    return eval_poses.run(ctx)


@stage("dense", applies=lambda ctx: ctx.gpu_pc)
def run_dense(ctx: Context) -> dict:
    runner = ctx.runner("dense")
    stats = dense.run(ctx.out, runner)
    ctx.remote_peaks = runner.peaks
    if not ctx.keep_remote:
        runner.cleanup()
    return stats


@stage("surface")
def run_surface(ctx: Context) -> dict:
    return surface.run(ctx.package, ctx.out)


@stage("eval-surface", applies=lambda ctx: ctx.ground_truth is not None)
def run_eval_surface(ctx: Context) -> dict:
    from .evaluation import surface as eval_surface
    return eval_surface.run(ctx)


@stage("ortho", applies=lambda ctx: ctx.wall_model is not None)
def run_ortho(ctx: Context) -> dict:
    return ortho.run(ctx.package, ctx.out, ctx.wall_model)


@stage("photos", applies=lambda ctx: bool(ctx.photos), inputs=photo_inputs)
def run_photos(ctx: Context) -> dict:
    return photos.run(ctx.package, ctx.out, ctx.photos, ctx.ground_truth)


@stage("photo-lens", applies=lambda ctx: bool(ctx.photos) and ctx.wall_model is not None, inputs=lens_inputs)
def run_photo_lens(ctx: Context) -> dict:
    return photo_lens.run(ctx.out, ctx.wall_model)


@stage("panels", applies=lambda ctx: ctx.wall_model is not None, inputs=camera_inputs)
def run_panels(ctx: Context) -> dict:
    return panels.run(ctx.package, ctx.out, ctx.wall_model, use_photos=bool(ctx.photos))


@stage("report")
def run_report(ctx: Context) -> dict:
    return report.run(ctx)


@stage("viewer", applies=lambda ctx: bool(ctx.photos) and ctx.wall_model is not None, inputs=viewer_inputs,
       intact=lambda ctx: viewer_store.complete(ctx.out / "viewer"))
def run_viewer(ctx: Context) -> dict:
    return viewer.run(ctx.package, ctx.out, ctx.wall_model)

