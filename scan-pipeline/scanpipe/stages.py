"""The pipeline stages as functions of a shared context (see cli.py for the order)."""

import hashlib
import json
import os
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from . import align, cloud, dense, keyframes, ortho, panels, photo_lens, photos, photos_io, report, sfm, surface, viewer, viewer_store
from .findfacets import run as findfacets
from .placing import stage as placing
from .docker_runner import DockerRunner
from .package import ScanPackage
from .runner import LocalRunner, RemoteRunner

STAGES = {}


@dataclass
class Context:
    package: ScanPackage
    out: Path
    gpu_host: bool = False
    wall_model: Path | None = None
    ground_truth: Path | None = None
    keep_remote: bool = False
    remote_peaks: dict | None = None
    photos: list[Path] | None = None
    remove_floor: bool = False
    reference: Path | None = None  # the facets/ folder of the wall's first scan
    place_by_markers: bool = False
    known_holds: Path | None = None  # place --wall-model by these holds (placing/known_holds.py) when not by markers
    colmap_image: str | None = None  # run COLMAP in this CUDA Docker image on this machine
    resume_dense: bool = False  # keep the job's depth maps of a cut-off run, redo the broken ones
    photo_panels: dict | None = None  # job mode: photo name -> (col, row) as the job gives them
    create: bool = False  # the scan makes the wall's model: `place` takes the facets found in it as they are

    def dir(self, name: str) -> Path:
        d = self.out / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def runner(self, name: str):
        workdir = self.dir(name)
        if self.gpu_host:
            return RemoteRunner(workdir, f"{self.package.scan_id[:8]}-{name}")
        return self.mesher(name)

    def mesher(self, name: str = "surface"):
        """COLMAP on this machine, in the image when one is given: what `surface` meshes with, also with --gpu-host."""
        workdir = self.dir(name)
        if self.colmap_image:
            out = hashlib.sha256(os.path.realpath(self.out).encode()).hexdigest()[:6]  # two runs of a scan keep their own volumes
            return DockerRunner(workdir, f"{self.package.scan_id[:8]}-{name}-{out}", self.colmap_image)
        return LocalRunner(workdir)

    def host_of(self, name: str) -> str:
        """Where the stage ran: gpu-host, docker (COLMAP in the image on this machine) or this machine's name."""
        if self.gpu_host and name in ("sfm", "dense"):
            return "gpu-host"
        return "docker" if self.colmap_image and name in ("sfm", "dense", "surface") else socket.gethostname()

    def placed(self) -> tuple[Path, Path] | None:
        """(placed model, placement) when `place` made them with this run's options; a placement from other options
        (an earlier run, then --from or --only past `place`) stops the run instead of being used or dropped."""
        wanted = placing.inputs(self.out, self.reference, self.wall_model, self.place_by_markers,
                                self.known_holds, self.create)
        on_disk = (self.out / "place" / "placement.json").exists()
        if wanted is None and not on_disk:
            return None
        marker = self.out / ".done" / "place.json"
        made_with = json.loads(marker.read_text(encoding="utf-8")).get("inputs") if marker.exists() else None
        found = placing.placed(self.out, self.reference)
        if wanted is None or not on_disk or made_with != wanted or found is None:
            raise SystemExit("[place] the placement on disk does not belong to this run's options: run again from "
                             "`place` (--from place), or give the options it was made with")
        return found

    def facet_model(self) -> Path:
        """The wall model that defines the facets: the one `place` placed, else the given one, else the one found in
        this scan."""
        placed = self.placed()
        return placed[0] if placed else self.wall_model or self.out / "facets" / "model.json"

    def placement(self) -> Path | None:
        """The exact placement of facet_model() when there is one; None: ortho fits the given model to the mesh."""
        placed = self.placed()
        return placed[1] if placed else None if self.wall_model else self.out / "facets" / "placement.json"

    def gt_model(self) -> Path | None:
        return self.ground_truth / "model.json" if self.ground_truth else None


def photo_inputs(ctx: Context):
    """The photo files a run was given (None without --photos); a changed set reruns the stages that use them."""
    return photos_io.photo_inputs(ctx.photos) if ctx.photos else None


def model_input(ctx: Context):
    """Which facets are used and where they stand (None: --wall-model fitted to the mesh); a change reruns the stages
    that use them."""
    placed = ctx.placed()
    if placed:
        return {"placed": placing.digest(*placed)}
    return None if ctx.wall_model else "facets found in the scan"


def lens_inputs(ctx: Context):
    """The photo files, and whether the cameras on disk have been refitted: a rerun of `photos` undoes that."""
    if not ctx.photos:
        return None
    lens = {"photos": photo_inputs(ctx), "applied": photo_lens.applied(ctx.out)}
    return {**lens, "facets": model_input(ctx)} if model_input(ctx) else lens


def camera_inputs(ctx: Context):
    """The photo files and the cameras they are rendered from."""
    return {"photos": photo_inputs(ctx), "cameras": photo_lens.cameras_digest(ctx.out)} if ctx.photos else None


def viewer_inputs(ctx: Context):
    """The cameras and everything the tiles are rendered from."""
    if not ctx.photos or not ctx.facet_model().exists() or not (ctx.out / "surface" / "mesh.ply").exists():
        return None
    found = {**camera_inputs(ctx), "scan": viewer_store.stamps(ctx.out, ctx.facet_model()),
             "web": viewer_store.digests(ctx.out, viewer_store.WEB)}
    if ctx.photo_panels is not None:
        found["panels"] = {name: list(cell) for name, cell in sorted(ctx.photo_panels.items())}
    return found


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


def release(runner, ctx: Context):
    """Removes the job's data on the GPU host or in its volume unless --keep-remote. A removal that fails is logged, not
    raised: in a `finally` it would hide the error that ended the stage."""
    if ctx.keep_remote or not runner.gpu:
        return
    try:
        runner.cleanup()
    except (subprocess.CalledProcessError, OSError) as error:
        print(f"[remote] could not remove the job's data (remove it by hand): {error}", file=sys.stderr, flush=True)


@stage("keyframes")
def run_keyframes(ctx: Context) -> dict:
    return keyframes.run(ctx.package, ctx.dir("keyframes"))


@stage("sfm")
def run_sfm(ctx: Context) -> dict:
    runner = ctx.runner("sfm")
    try:
        stats = sfm.run(ctx.package, ctx.dir("keyframes"), ctx.dir("sfm"), runner)
        ctx.remote_peaks = runner.peaks
    finally:
        release(runner, ctx)
    return stats


@stage("poses")
def run_poses(ctx: Context) -> dict:
    return align.run(ctx.package, ctx.dir("sfm") / "sparse", ctx.out)


@stage("eval-poses", applies=lambda ctx: ctx.ground_truth is not None)
def run_eval_poses(ctx: Context) -> dict:
    from .evaluation import poses as eval_poses
    return eval_poses.run(ctx)


@stage("dense", applies=lambda ctx: ctx.gpu_host or ctx.colmap_image is not None)
def run_dense(ctx: Context) -> dict:
    runner = ctx.runner("dense")
    try:
        stats = dense.run(ctx.out, runner, resume=ctx.resume_dense)
        ctx.remote_peaks = runner.peaks
    finally:
        release(runner, ctx)
    return stats


@stage("surface")
def run_surface(ctx: Context) -> dict:
    mesher = ctx.mesher()
    try:
        stats = surface.run(ctx.package, ctx.out, mesher=mesher)
        ctx.remote_peaks = mesher.peaks
    finally:
        release(mesher, ctx)
    return stats


@stage("eval-surface", applies=lambda ctx: ctx.ground_truth is not None)
def run_eval_surface(ctx: Context) -> dict:
    from .evaluation import surface as eval_surface
    return eval_surface.run(ctx)


def panel_inputs(ctx: Context):
    """The photos and the cameras they are rendered from; with found facets also that (a switch reruns panels)."""
    found = model_input(ctx)
    return {"facets": found, "cameras": camera_inputs(ctx)} if found else camera_inputs(ctx)


@stage("facets", applies=lambda ctx: ctx.wall_model is None)
def run_facets(ctx: Context) -> dict:
    later = placing.used_by(ctx.out)
    if later:  # rule 1: the wall's first frame stays; new facets would move every later scan's holds
        print(f"[facets] kept as it is: {len(later)} later scan(s) are placed on this frame "
              f"({ctx.out / 'facets' / placing.USED})", flush=True)
        return {"kept": "frame of later scans", "later_scans": later}
    return findfacets.run(ctx.out)


def place_inputs(ctx: Context):
    return placing.inputs(ctx.out, ctx.reference, ctx.wall_model, ctx.place_by_markers, ctx.known_holds, ctx.create)


@stage("place", inputs=place_inputs)
def run_place(ctx: Context) -> dict:
    manifest = ctx.package.manifest if ctx.package is not None else None
    return placing.place(ctx.out, ctx.reference, ctx.wall_model, ctx.place_by_markers, ctx.known_holds, manifest,
                         ctx.create)


@stage("ortho", inputs=model_input)
def run_ortho(ctx: Context) -> dict:
    return ortho.run(ctx.package, ctx.out, ctx.facet_model(), placement=ctx.placement())


CLOUD_SOURCES = ("dense/fused.ply", "ortho/facets-world.json", "poses.json")


def cloud_inputs(ctx: Context):
    """The dense cloud, the model's placement and the cameras the normals face; a change rewrites the cloud."""
    return {"version": 1, **viewer_store.digests(ctx.out, CLOUD_SOURCES)}


@stage("cloud", applies=lambda ctx: all((ctx.out / name).exists() for name in CLOUD_SOURCES), inputs=cloud_inputs,
       intact=lambda ctx: viewer_store.filled(ctx.out / cloud.OUT))
def run_cloud(ctx: Context) -> dict:
    return cloud.run(ctx.out)


@stage("photos", applies=lambda ctx: bool(ctx.photos), inputs=photo_inputs)
def run_photos(ctx: Context) -> dict:
    return photos.run(ctx.package, ctx.out, ctx.photos, ctx.ground_truth)


@stage("photo-lens", applies=lambda ctx: bool(ctx.photos), inputs=lens_inputs)
def run_photo_lens(ctx: Context) -> dict:
    return photo_lens.run(ctx.out, ctx.facet_model())


@stage("panels", inputs=panel_inputs)
def run_panels(ctx: Context) -> dict:
    return panels.run(ctx.package, ctx.out, ctx.facet_model(), use_photos=bool(ctx.photos))


@stage("report", inputs=model_input)
def run_report(ctx: Context) -> dict:
    return report.run(ctx)


@stage("viewer", applies=lambda ctx: bool(ctx.photos), inputs=viewer_inputs,
       intact=lambda ctx: viewer_store.complete(ctx.out / "viewer"))
def run_viewer(ctx: Context) -> dict:
    return viewer.run(ctx.package, ctx.out, ctx.facet_model(), panels=ctx.photo_panels)

