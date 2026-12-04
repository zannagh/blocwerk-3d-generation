"""The dense stage's start (a clean job unless resuming) and its check of the depth and normal maps before fusion."""

import json

import numpy as np
import pytest

from scanpipe import dense

MAPS = "mvs1600/stereo"


class FakeJob:
    """A runner that records its calls; its depth and normal maps are a dict {folder: {file: bytes}}."""
    gpu = True

    def __init__(self, workdir, maps):
        self.workdir, self.maps, self.calls, self.peaks, self.computes = workdir, maps, [], {}, False

    def reset(self):
        self.calls.append("reset")

    def push(self, *rel):
        self.calls.append("push")

    def pull(self, *rel):
        (self.workdir / "mvs1600").mkdir(exist_ok=True)
        (self.workdir / "mvs1600" / "fused.ply").write_text("ply")

    def colmap(self, command, *args, log=None):
        self.calls.append(command)
        if command == "patch_match_stereo" and self.computes:  # like COLMAP: maps that exist stay, the rest are computed
            for folder, files in self.maps.items():
                for name in {n for other in self.maps.values() for n in other} - set(files):
                    files[name] = 1000 if "depth" in folder else 3000

    def sizes(self, rel):
        return self.maps.get(rel, {})

    def remove(self, *rel):
        self.calls.append(("remove", rel))
        for path in rel:
            folder, name = path.rsplit("/", 1)
            self.maps[folder].pop(name)


def whole(names, size=1000):
    return {f"{MAPS}/depth_maps": {f"{n}.geometric.bin": size for n in names},
            f"{MAPS}/normal_maps": {f"{n}.geometric.bin": 3 * size for n in names}}


def scan(tmp_path, views=3):
    """Poses and keyframes for views a metre apart; the sparse model export is not what is tested here."""
    frames = np.arange(views)
    c2w = np.tile(np.eye(4), (views, 1, 1))
    c2w[:, 0, 3] = frames * 1.0
    np.savez(tmp_path / "keyframe-poses.npz", frames=frames, c2w=c2w, M=np.eye(4))
    (tmp_path / "keyframes").mkdir()
    (tmp_path / "keyframes" / "keyframes.json").write_text(
        json.dumps({"keyframes": [{"frame": int(f), "blur_px": 1.0} for f in frames]}))
    (tmp_path / "dense").mkdir()
    return [f"f{f:06d}.jpg" for f in frames]


@pytest.fixture
def no_sparse(monkeypatch):
    monkeypatch.setattr(dense, "export_model", lambda *args: 3)


def test_a_run_starts_with_an_empty_job_before_it_reads_anything(tmp_path):
    class Reset(Exception):
        pass

    job = FakeJob(tmp_path, {})
    job.reset = lambda: (_ for _ in ()).throw(Reset())
    with pytest.raises(Reset):  # without the reset it would stop at the missing keyframe-poses.npz
        dense.run(tmp_path, job)


def test_a_resume_keeps_the_job_it_finds(tmp_path):
    job = FakeJob(tmp_path, {})
    with pytest.raises(FileNotFoundError):
        dense.run(tmp_path, job, resume=True)
    assert job.calls == []


@pytest.mark.parametrize("damage", ["missing", "empty", "truncated"])
def test_fusion_is_refused_when_a_map_is_missing_empty_or_cut_off(tmp_path, no_sparse, damage):
    names = scan(tmp_path)
    maps = whole(names)
    folder = maps[f"{MAPS}/normal_maps"]
    key = f"{names[1]}.geometric.bin"
    if damage == "missing":
        del folder[key]
    else:
        folder[key] = 0 if damage == "empty" else 100
    job = FakeJob(tmp_path / "dense", maps)
    with pytest.raises(SystemExit, match=rf"1 of 6 .*normal_maps/{names[1]}.*{damage}"):
        dense.run(tmp_path, job)
    assert "stereo_fusion" not in job.calls and "patch_match_stereo" in job.calls


def test_whole_maps_are_fused(tmp_path, no_sparse):
    names = scan(tmp_path)
    job = FakeJob(tmp_path / "dense", whole(names))
    assert dense.run(tmp_path, job)["mvs_views"] == 3
    assert job.calls[0] == "reset" and job.calls[-1] == "stereo_fusion"


def test_a_resume_drops_the_empty_and_cut_off_maps_before_patch_match_but_not_the_whole_ones(tmp_path, no_sparse):
    names = scan(tmp_path)
    maps = whole(names)
    maps[f"{MAPS}/depth_maps"][f"{names[0]}.geometric.bin"] = 0
    maps[f"{MAPS}/normal_maps"][f"{names[2]}.geometric.bin"] = 50
    job = FakeJob(tmp_path / "dense", maps)
    job.computes = True
    dense.run(tmp_path, job, resume=True)
    removed = [c for c in job.calls if isinstance(c, tuple)]
    assert removed == [("remove", (f"{MAPS}/depth_maps/{names[0]}.geometric.bin",
                                   f"{MAPS}/normal_maps/{names[2]}.geometric.bin"))]
    assert "reset" not in job.calls and job.calls.index(removed[0]) < job.calls.index("patch_match_stereo")

