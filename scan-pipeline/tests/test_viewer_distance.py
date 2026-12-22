"""photos/<name>.dist: the app finds with it the point in space a place in a photo shows."""

import struct

import numpy as np
import open3d as o3d
import pytest

from scanpipe import viewer_distance
from scanpipe.photo_camera import PhotoCamera


def camera():
    return PhotoCamera(np.eye(3), np.zeros(3), 800.0, 400.0, 300.0, -0.002, 0.0004, 800, 600)


def two_depths():
    """2 m away on the left half, 3 m on the right."""
    points, triangles = [], []
    for x0, x1, z in ((-3, 0, 2.0), (0, 3, 3.0)):
        k = len(points)
        points += [(x0, -3, z), (x1, -3, z), (x1, 3, z), (x0, 3, z)]
        triangles += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.array(points, np.float32)),
                        o3d.core.Tensor(np.array(triangles, np.uint32)))
    return scene


def read(data: bytes) -> np.ndarray:
    """As the app reads it."""
    assert data[:4] == b"BWD1"
    columns, rows = struct.unpack("<HH", data[4:8])
    assert len(data) == 8 + 2 * columns * rows
    return np.frombuffer(data[8:], "<u2").reshape(rows, columns)


@pytest.mark.parametrize("size", [1.0, 1.02])
def test_a_cell_holds_the_way_along_its_ray_in_model_millimetres(tmp_path, size):
    cam, M = camera(), np.diag([size, size, size, 1.0])
    viewer_distance.write(tmp_path / "a.dist", cam, two_depths(), M)
    cells = read((tmp_path / "a.dist").read_bytes())
    assert cells.shape == (75, 100)
    for row, col, z in ((37, 10, 2.0), (5, 90, 3.0)):
        ray = cam.rays(np.array((col + 0.5) * 8 - 0.5), np.array((row + 0.5) * 8 - 0.5))
        assert abs(cells[row, col] - 1000 * z / ray[2] / size) <= 1
    assert [f.name for f in tmp_path.iterdir()] == ["a.dist"]


def test_nothing_hit_and_too_far_are_zero():
    cells = read(viewer_distance.packed(np.array([[np.inf, 1.2344, 70.0]]), 1.0))
    assert cells.tolist() == [[0, 1234, 0]]
