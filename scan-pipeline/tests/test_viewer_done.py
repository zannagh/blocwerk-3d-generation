"""When the viewer stage counts as done, and what makes tiles old."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scanpipe import cli, stages, viewer, viewer_store
from scanpipe.photo_camera import PhotoCamera


def scan(tmp_path):
    out = tmp_path / "out"
    for name in (*viewer_store.SOURCES, *viewer_store.WEB):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes(name.encode())
    (out / "photos").mkdir()
    camera = PhotoCamera(np.eye(3), np.zeros(3), 100.0, 32.0, 24.0, 0.0, 0.0, 64, 48)
    (out / "photos" / "photos.json").write_text(json.dumps({"photos": {"a": {"camera": camera.to_json()}}}))
    model = tmp_path / "model.json"
    model.write_text("{}", encoding="utf-8")
    photo = tmp_path / "a.jpg"
    photo.write_bytes(b"photo")
    return stages.Context(package=None, out=out, wall_model=model, photos=[photo]), camera


def written(out: Path) -> Path:
    """A whole viewer/ folder, and the photo's distances."""
    root = out / "viewer"
    (out / "photos" / "a.dist").write_bytes(b"x")
    for name in ("tiles/a/x1/0_0.webp", "mesh/texture.jpg", "mesh/0.bwm"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"x")
    doc = {"photos": [{"name": "a", "levels": {"1": ["0_0"]}}],
           "mesh": {"texture": "mesh/texture.jpg", "chunks": [{"file": "mesh/0.bwm"}]}}
    (root / "viewer.json").write_text(json.dumps(doc), encoding="utf-8")
    return root


@pytest.mark.parametrize("name", ["viewer.json", "tiles/a/x1/0_0.webp", "mesh/texture.jpg", "mesh/0.bwm", "../photos/a.dist"])
def test_the_stage_is_not_done_once_a_listed_file_is_gone_or_empty(tmp_path, name):
    ctx, _ = scan(tmp_path)
    fn = stages.STAGES["viewer"]
    root = written(ctx.out)
    marker = tmp_path / "viewer.json.done"
    marker.write_text(json.dumps({"inputs": fn.inputs(ctx)}), encoding="utf-8")
    assert cli.finished(marker, fn, ctx)
    (root / name).write_bytes(b"")
    assert not cli.finished(marker, fn, ctx)
    (root / name).unlink()
    assert not cli.finished(marker, fn, ctx)


def test_a_failed_run_leaves_the_stage_unfinished(tmp_path, monkeypatch):
    out = tmp_path / "out"
    (out / ".done").mkdir(parents=True)
    marker = out / ".done" / "surface.json"
    marker.write_text(json.dumps({"inputs": None}), encoding="utf-8")

    def full_disk(ctx):
        raise OSError("disk full")

    full_disk.applies, full_disk.inputs, full_disk.intact = lambda ctx: True, lambda ctx: None, lambda ctx: True
    monkeypatch.setitem(stages.STAGES, "surface", full_disk)
    monkeypatch.setattr(cli.ScanPackage, "open", lambda path: SimpleNamespace())
    with pytest.raises(OSError):
        cli.main([str(tmp_path), "--out", str(out), "--only", "surface"])
    assert not marker.exists()


@pytest.mark.parametrize("name", [*viewer_store.SOURCES, *viewer_store.WEB, "photos/photos.json", "model", "photo"])
def test_the_stage_runs_again_after_any_input_changed(tmp_path, name):
    ctx, camera = scan(tmp_path)
    before = stages.viewer_inputs(ctx)
    if name == "photos/photos.json":
        camera.f += 1
        (ctx.out / name).write_text(json.dumps({"photos": {"a": {"camera": camera.to_json()}}}))
    else:
        path = {"model": ctx.wall_model, "photo": ctx.photos[0]}.get(name) or ctx.out / name
        path.write_bytes(b"changed")
    assert stages.viewer_inputs(ctx) != before


CHANGES = [None, "photo", "camera", "model", "version", *viewer_store.SOURCES, *viewer_store.WEB]


@pytest.mark.parametrize("change", CHANGES)
def test_tiles_are_rebuilt_only_for_what_they_are_made_from(tmp_path, monkeypatch, change):
    ctx, camera = scan(tmp_path)
    jpg = ctx.out / "photos" / "a.jpg"
    cv2.imwrite(str(jpg), np.zeros((48, 64, 3), np.uint8))
    built = []

    def build(photo, cam, folder):
        built.append(folder)
        return {}

    def entry():
        return viewer.photo_entry(ctx.out, "a", camera, (0, 0), np.eye(4),
                                  viewer_store.stamps(ctx.out, ctx.wall_model), build)

    entry()
    if change == "photo":
        cv2.imwrite(str(jpg), np.ones((48, 64, 3), np.uint8) * 200)
    elif change == "camera":
        camera.f += 1
    elif change == "version":
        monkeypatch.setattr(viewer_store, "VERSION", viewer_store.VERSION + 1)
    elif change:
        (ctx.wall_model if change == "model" else ctx.out / change).write_bytes(b"changed")
    entry()
    assert len(built) == (1 if change is None or change in viewer_store.WEB else 2)


def test_a_write_that_breaks_off_leaves_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "viewer.json"
    viewer_store.write_json(path, {"a": 1})
    whole = Path.write_text

    def breaks_off(self, text, *args, **kwargs):
        whole(self, text[:3], *args, **kwargs)
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", breaks_off)
    with pytest.raises(OSError):
        viewer_store.write_json(path, {"a": 2})
    assert json.loads(path.read_bytes()) == {"a": 1}
