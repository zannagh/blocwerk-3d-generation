"""The pipeline stages as functions of a shared context (see cli.py for the order)."""

import socket
from dataclasses import dataclass
from pathlib import Path

from . import align, keyframes, sfm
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


def stage(name: str, applies=lambda ctx: True):
    def wrap(fn):
        fn.applies = applies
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
