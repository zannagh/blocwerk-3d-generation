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


def wall_cloud(x_max: float, n=4000) -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.column_stack([rng.uniform(0, x_max, n), rng.uniform(0, 0.1, n), rng.uniform(0, 3.0, n)])


def test_crop_box_reaches_further_along_the_wall_than_in_depth():
    lo, hi = crop_box(wall_cloud(5.0))
    assert hi[0] > 5.0 + 0.3 + 0.4 and hi[2] > 3.0 + 0.3 + 0.4
    assert hi[1] < 0.1 + 0.35


def test_crop_keeps_end_wall_fill_beyond_old_margin():
    mvs = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(wall_cloud(4.9)))
    fill = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.array([[5.14, 0.0, 1.0], [6.5, 0.0, 1.0]])))
    kept = np.asarray(crop_to_mvs(mvs, fill).points)
    assert kept.shape[0] == 1 and abs(kept[0, 0] - 5.14) < 1e-6
