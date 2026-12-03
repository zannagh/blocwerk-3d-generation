import numpy as np
import open3d as o3d

from scanpipe.lidar_check import LidarDepths, carve, contradicted, free_space_votes, overrule


class Package:
    """Depth maps of a wall 2 m away, for frames 0, 10, 20, ..."""
    size = (640, 360)

    def depth_frame_indices(self):
        return np.arange(0, 300, 10)

    def depth_entries(self):
        return list(range(30))

    def load_depth(self, entry):
        return np.full((48, 64), 2.0, np.float32), np.full((48, 64), 2, np.uint8)


def project(frame, X):
    return 320 + 300 * X[:, 0] / X[:, 2], 180 + 300 * X[:, 1] / X[:, 2], X[:, 2]


def test_a_frame_without_a_near_depth_map_gives_no_depth():
    depth, conf = LidarDepths(Package()).sample(5, np.array([100.0]), np.array([100.0]))
    assert depth[0] == 0 and conf[0] == 0


def test_lidar_reopens_what_a_ghost_sheet_hides():
    ok = overrule(np.array([False, False]), np.array([0.5, 0.05]), np.array([2.0, 2.0]), np.array([2.0, 2.0]), np.array([2, 2]))
    assert ok.tolist() == [True, False]  # a small step (a hold) stays the mesh's decision


def test_lidar_blocks_what_the_mesh_missed_and_is_silent_without_depth():
    z = np.array([2.0, 2.0, 2.0])
    ok = overrule(np.ones(3, bool), np.zeros(3), z, np.array([1.2, 1.9, 0.0]), np.array([2, 2, 0]))
    assert ok.tolist() == [False, True, True]


def test_votes_tell_the_wall_from_a_ghost():
    at, past = free_space_votes(np.array([[0, 0, 2.0], [0, 0, 1.0]]), range(0, 300, 10), LidarDepths(Package()), project)
    assert at.tolist() == [30, 0] and past.tolist() == [0, 30]
    assert contradicted(at, past).tolist() == [False, True]


def test_carving_removes_the_ghost_only():
    wall = o3d.geometry.TriangleMesh.create_box(0.4, 0.4, 0.01).translate([-0.2, -0.2, 2.0])
    ghost = o3d.geometry.TriangleMesh.create_box(0.1, 0.1, 0.01).translate([0.0, 0.0, 1.0])
    mesh = wall + ghost
    share = carve(mesh, range(0, 300, 10), LidarDepths(Package()), project)
    assert np.isclose(share, 0.5) and np.asarray(mesh.vertices)[:, 2].min() > 1.9
