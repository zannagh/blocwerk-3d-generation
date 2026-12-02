import numpy as np
import open3d as o3d

from scanpipe.evaluation.outline import region_of
from scanpipe.facets import Facet
from scanpipe.surface import crop_box, crop_to_mvs


def facet(fid="5a") -> Facet:
    """A 2 x 2 m wall at x = 0 facing +x; u along y, v up."""
    return Facet(fid, "side", np.zeros(3), np.array([0., 1, 0]), np.array([0., 0, 1]), np.array([1., 0, 0]),
                 0.0, 2.0, 0.0, 2.0)


def overhang() -> Facet:
    return Facet("0", "main", np.zeros(3), np.array([1., 0, 0]), np.array([0., 0, 1]), np.array([0., -1, 0]),
                 0.0, 5.0, 0.0, 3.0)


def splat_patch(y0, y1, z0, z1, step=0.01) -> np.ndarray:
    yy, zz = np.meshgrid(np.arange(y0, y1, step), np.arange(z0, z1, step))
    return np.column_stack([np.zeros(yy.size), yy.ravel(), zz.ravel()])


def test_outline_follows_splat_not_overhang_side():
    # Panel only at y in 1..2 (the side the overhang rule would call "behind").
    inside = region_of(facet(), splat_patch(1.0, 2.0, 0.0, 2.0), overhang())
    pts = np.array([[0, 1.5, 1.0], [0, 0.5, 1.0], [0, 1.5, 2.5]])
    assert inside(pts).tolist() == [True, False, False]


def test_outline_ignores_splat_off_the_plane():
    splat = splat_patch(0.0, 2.0, 0.0, 2.0) + np.array([0.2, 0, 0])
    inside = region_of(facet(), splat, overhang())
    assert not inside(np.array([[0, 1.0, 1.0]]))[0]


def test_panel_without_splat_falls_back_to_front_rule():
    inside = region_of(facet(), np.zeros((0, 3)), overhang())
    assert inside(np.array([[0, -1.0, 0.0], [0, 1.0, 0.0]])).tolist() == [True, False]


def test_main_planes_count_whole():
    assert region_of(facet("0"), np.zeros((0, 3)), overhang())(np.array([[0, 5.0, 0.0]]))[0]


def wall_cloud(length: float, n=4000, tilt=0.0) -> np.ndarray:
    """A wall along x (thin in y, 3 m tall), optionally rotated about z."""
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(0, length, n), rng.uniform(0, 0.1, n), rng.uniform(0, 3.0, n)])
    c, s = np.cos(tilt), np.sin(tilt)
    return pts @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def as_cloud(points: np.ndarray) -> o3d.geometry.PointCloud:
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))


def test_crop_default_adds_no_reach():
    kept = np.asarray(crop_to_mvs(as_cloud(wall_cloud(4.9)),
                                  as_cloud(np.array([[5.4, 0.05, 1.0], [5.1, 0.05, 1.0]]))).points)
    assert kept.shape[0] == 1 and abs(kept[0, 0] - 5.1) < 1e-6


def test_crop_reach_extends_the_end_wall_only():
    mvs = as_cloud(wall_cloud(4.9))
    fill = as_cloud(np.array([[5.14, 0.05, 1.0], [5.5, 0.05, 1.0], [6.5, 0.05, 1.0]]))
    kept = np.asarray(crop_to_mvs(mvs, fill, reach=0.45).points)
    assert kept[:, 0].tolist() == [5.14, 5.5] or np.allclose(sorted(kept[:, 0]), [5.14, 5.5])


def test_crop_reach_keeps_a_floor_strip_out():
    # Floor 0.5 m below the wall base, spreading out in depth: not wall, must stay out even with reach.
    mvs = as_cloud(wall_cloud(4.9))
    floor = np.array([[2.0, 0.05, -0.5], [2.0, 0.5, -0.5], [2.0, 0.05, 3.5]])
    assert len(crop_to_mvs(mvs, as_cloud(floor), reach=0.45).points) == 0


def test_crop_reach_follows_a_rotated_wall():
    tilt = np.deg2rad(30)
    mvs = as_cloud(wall_cloud(4.9, tilt=tilt))
    c, s = np.cos(tilt), np.sin(tilt)
    along = np.array([[5.3, 0.05, 1.0], [5.3, 1.0, 1.0]]) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    assert len(crop_to_mvs(mvs, as_cloud(along), reach=0.45).points) == 1


def test_outline_keeps_the_rectangle_edges_and_fills_holes():
    inside = region_of(facet(), splat_patch(0.0, 2.0, 0.0, 2.0, 0.01), overhang())
    assert inside(np.array([[0, 0.02, 0.02], [0, 1.98, 1.98]])).all()
    splat = splat_patch(0.0, 2.0, 0.0, 2.0, 0.01)
    hole = ~((splat[:, 1] > 0.8) & (splat[:, 1] < 1.2) & (splat[:, 2] > 0.8) & (splat[:, 2] < 1.2))
    assert region_of(facet(), splat[hole], overhang())(np.array([[0, 1.0, 1.0]]))[0]
