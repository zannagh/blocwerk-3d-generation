"""Panels on a placement that changes the size (as `place` gives): poses and facet lookup stay exact."""

import numpy as np
import pytest
from scanpipe import panels


def placement(size):
    c, s = np.cos(0.4), np.sin(0.4)
    M = np.array([[c, 0, s, 1.5], [0, 1, 0, -0.2], [-s, 0, c, 2.0], [0, 0, 0, 1.0]])
    M[:3, :3] *= size
    return M


@pytest.mark.parametrize("size", [1.0, 0.994, 1.02])
def test_a_panel_pose_sees_a_model_point_where_the_scan_camera_sees_it(size):
    M, Rw, C = placement(size), np.eye(3), np.array([1.0, 0.5, -1.0])
    X = np.array([300.0, 900.0, 40.0])  # model mm
    world = M[:3, :3] @ (X / 1000) + M[:3, 3]
    scan = Rw @ (world - C)
    pose = panels.pose_entry(0, 0, Rw, C, 1000.0, M)
    app = np.array(pose["R"]).reshape(3, 3) @ X + pose["t"]
    assert np.allclose(app[:2] / app[2], scan[:2] / scan[2], atol=1e-9)
    R = np.array(pose["R"]).reshape(3, 3)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-6)


@pytest.mark.parametrize("size", [1.0, 0.994, 1.02])
def test_scan_points_go_back_to_model_metres(size):
    M = placement(size)
    X = np.array([[0.3, 0.9, 0.04], [2.0, 0.1, -0.01]])
    assert np.allclose(panels.to_model(X @ M[:3, :3].T + M[:3, 3], M), X, atol=1e-12)


@pytest.mark.parametrize("size", [1.0, 0.994, 1.02])
def test_web_mesh_positions_are_in_model_metres_on_a_scaled_placement(size):
    from scanpipe import webmesh
    from scanpipe.facets import Facet, transform
    main = Facet("0", "main", np.array([0.2, 0.0, 0.1]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]),
                 np.array([0, -1.0, 0]), 0.0, 4.0, 0.0, 3.0)
    M = placement(size)
    placed = transform([main], M)[0]
    model_points = main.point(np.array([1.0, 3.5]), np.array([2.0, 0.5])) + 0.03 * main.n
    pos = webmesh.to_frame(model_points @ M[:3, :3].T + M[:3, 3], placed, size)
    assert np.allclose(pos, [[1.0, 2.0, 0.03], [3.5, 0.5, 0.03]], atol=1e-5)


def test_a_mirrored_placement_gives_no_panel_pose():
    with pytest.raises(RuntimeError, match="mirrors"):
        panels.pose_entry(0, 0, np.eye(3), np.zeros(3), 1000.0, np.diag([-1.0, 1, 1, 1]))
