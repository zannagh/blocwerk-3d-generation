import numpy as np

from scanpipe.ortho_views import Views


def views(k1=0.075, k2=-0.107):
    K = np.array([[[2560.0, 0, 1920], [0, 2560.0, 1080], [0, 0, 1]]])
    c2w = np.eye(4)[None]
    return Views(np.array([0]), c2w, np.linalg.inv(c2w), K, np.zeros(1), np.full(1, 1.5), [None], (3840, 2160), k1, k2)


def test_projection_centre_and_distortion():
    v = views()
    u, vv, z, d = v.project(0, np.array([[0.0, 0.0, -1.0], [0.5, 0.0, -1.0]]))
    assert np.allclose([u[0], vv[0]], [1920, 1080])
    r2 = 0.25
    assert np.isclose(u[1], 1920 + 2560 * 0.5 * (1 + 0.075 * r2 - 0.107 * r2 * r2))


def test_points_beyond_the_corners_do_not_fold_back_into_the_image():
    v = views()
    # 2.5 m to the side at 1 m depth: the radial polynomial would fold this back near the centre
    u, vv, _, _ = v.project(0, np.array([[2.5, 0.0, -1.0]]))
    assert not (0 <= u[0] < 3840)


def test_points_behind_the_camera_are_rejected():
    u, _, z, _ = views().project(0, np.array([[0.0, 0.0, 1.0]]))
    assert z[0] < 0 and u[0] < 0
