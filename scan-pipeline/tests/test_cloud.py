"""The cloud stage: the cleaned dense cloud, in the wall model's frame, as a binary PLY with normals and colours."""

import json
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

from scanpipe import cli, cloud, stages


def rotation(deg_z: float, deg_x: float) -> np.ndarray:
    a, b = np.radians(deg_z), np.radians(deg_x)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return rz @ rx


def placement(scale: float = 1.0) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = scale * rotation(30, 80)
    M[:3, 3] = [1.2, -0.4, 2.5]
    return M


def to_world(points: np.ndarray, M: np.ndarray) -> np.ndarray:
    return points @ M[:3, :3].T + M[:3, 3]


def scan(tmp_path: Path, M: np.ndarray) -> Path:
    """A 0.5 m square of wall at model z = 0 (5 mm grid, coloured), twelve points far off it, and one camera 1 m in
    front of the wall (model z = -1), all in the scan world."""
    out = tmp_path / "out"
    (out / "dense").mkdir(parents=True)
    (out / "ortho").mkdir()
    g = np.arange(0, 0.5, 0.005)
    wall = np.array([[x, y, 0.0] for x in g for y in g])
    rng = np.random.default_rng(7)
    stray = np.column_stack([rng.uniform(0, 0.5, 12), rng.uniform(0, 0.5, 12), rng.uniform(0.2, 0.6, 12)])
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(to_world(np.vstack([wall, stray]), M)))
    pcd.colors = o3d.utility.Vector3dVector(np.tile([0.8, 0.5, 0.2], (len(pcd.points), 1)))
    o3d.io.write_point_cloud(str(out / "dense" / "fused.ply"), pcd, write_ascii=False)
    camera = np.eye(4)
    camera[:3, 3] = to_world(np.array([[0.25, 0.25, -1.0]]), M)[0]
    (out / "poses.json").write_text(json.dumps({"frames": [{"pose": camera.T.reshape(-1).tolist()}]}), encoding="utf-8")
    (out / "ortho" / "facets-world.json").write_text(json.dumps({"model_to_world": M.tolist()}), encoding="utf-8")
    return out


@pytest.mark.parametrize("scale", [1.0, 1.03])
def test_the_cloud_is_cleaned_and_in_model_metres_with_normals_towards_the_room(tmp_path, scale):
    out = scan(tmp_path, placement(scale))

    stats = cloud.run(out)

    written = o3d.io.read_point_cloud(str(out / cloud.OUT))
    points, normals = np.asarray(written.points), np.asarray(written.normals)
    assert stats["points"] == len(points) > 1000
    assert np.abs(points[:, 2]).max() < 0.002
    assert points[:, :2].min() > -0.003 and points[:, :2].max() < 0.503
    assert np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
    assert (normals[:, 2] < -0.99).all()
    assert np.allclose(np.asarray(written.colors), [0.8, 0.5, 0.2], atol=0.01)


def test_the_file_is_binary_little_endian_with_normals_and_colours(tmp_path):
    out = scan(tmp_path, placement())

    cloud.run(out)

    raw = (out / cloud.OUT).read_bytes()
    header = raw[:raw.index(b"end_header")].decode("ascii")
    assert "format binary_little_endian 1.0" in header
    for name in ("x", "y", "z", "nx", "ny", "nz", "red", "green", "blue"):
        assert f" {name}\n" in header
    assert not list((out / "cloud").glob("*.partial.ply"))


def test_a_mirroring_placement_is_refused(tmp_path):
    M = placement()
    M[:3, 0] *= -1
    out = scan(tmp_path, placement())
    (out / "ortho" / "facets-world.json").write_text(json.dumps({"model_to_world": M.tolist()}), encoding="utf-8")

    with pytest.raises(RuntimeError, match="mirrors"):
        cloud.run(out)


def test_the_stage_runs_after_ortho_and_only_with_a_dense_cloud(tmp_path):
    assert cli.ORDER.index("cloud") == cli.ORDER.index("ortho") + 1
    out = scan(tmp_path, placement())
    ctx = stages.Context(package=None, out=out, wall_model=None, photos=[])
    run = stages.STAGES["cloud"]

    assert run.applies(ctx)
    first = run.inputs(ctx)
    (out / "dense" / "fused.ply").unlink()
    assert not run.applies(ctx)
    assert set(first) == {"version", *stages.CLOUD_SOURCES}
