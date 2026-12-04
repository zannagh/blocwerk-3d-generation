import cv2
import numpy as np
import open3d as o3d

from scanpipe import viewer_faces
from scanpipe.facets import Facet
from scanpipe.photo_camera import PhotoCamera


def camera():
    return PhotoCamera(np.eye(3), np.zeros(3), 800.0, 400.0, 300.0, -0.002, 0.0004, 800, 600)


def facet(fid, a0, a1, b0=-3.0, b1=3.0, z=2.0, turned=False):
    u, v = np.array((1.0, 0, 0)), np.array((0, 1.0, 0))
    if not turned:  # the normal u x v then points back at the camera
        u, v = v, u
        a0, a1, b0, b1 = b0, b1, a0, a1
    return Facet(fid, fid, np.array((0.0, 0.0, z)), u, v, np.cross(u, v), a0, a1, b0, b1)


def wall(*rects):
    """A mesh of rectangles (x0, x1, z) spanning the whole height."""
    points, triangles = [], []
    for x0, x1, z in rects:
        k = len(points)
        points += [(x0, -3, z), (x1, -3, z), (x1, 3, z), (x0, 3, z)]
        triangles += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.array(points, np.float32)),
                        o3d.core.Tensor(np.array(triangles, np.uint32)))
    return scene


def inside(face, x, y):
    return cv2.pointPolygonTest(np.array(face["outline"], np.float32), (x, y), False) >= 0


LENS = {"refined": True, "facet_px_old_new_n": {"left": [9.0, 1.4, 50], "right": [6.0, 5.8, 13]}}


def test_every_face_in_the_photo_is_listed_with_its_outline_and_error():
    facets = [facet("left", -3.0, 0.0), facet("right", 0.0, 3.0), facet("elsewhere", 5.0, 6.0)]
    out = viewer_faces.faces(camera(), wall((-3, 3, 2.0)), facets, LENS)
    assert [(f["id"], f["errorPx"]) for f in out] == [("left", 1.4), ("right", 5.8)]
    left, right = out
    assert inside(left, 1, 1) and inside(left, 395, 300) and not inside(left, 410, 300)
    assert inside(right, 799, 599) and not inside(right, 390, 300)
    assert all(len(f["outline"]) >= 3 and np.array(f["outline"]).min() >= 0 for f in out)
    assert np.array(right["outline"]).max(0).tolist() == [800, 600]


def test_an_unmeasured_face_and_a_photo_without_a_lens_stage_have_no_error():
    facets = [facet("left", -3.0, 0.0), facet("new", 0.0, 3.0)]
    scene = wall((-3, 3, 2.0))
    assert [f["errorPx"] for f in viewer_faces.faces(camera(), scene, facets, LENS)] == [1.4, None]
    assert [f["errorPx"] for f in viewer_faces.faces(camera(), scene, facets, None)] == [None, None]


def test_a_face_measured_on_too_few_patches_has_no_error():
    lens = {"refined": True, "facet_px_old_new_n": {"nine": [2.0, 1.0, 9], "ten": [2.0, 1.0, 10]}}
    assert viewer_faces.error_of(lens, "nine") is None and viewer_faces.error_of(lens, "ten") == 1.0


def test_a_small_face_is_dropped_only_when_it_is_good(monkeypatch):
    monkeypatch.setattr(viewer_faces, "MIN_RAYS", 10 ** 6)  # every face counts as small
    rows = {"good": [9.0, 5.0, 50], "bad": [9.0, 5.1, 50], "thin": [9.0, 1.0, 9]}
    names = ["good", "bad", "thin", "unmeasured"]
    facets = [facet(n, -1.0 + i / 2, -0.5 + i / 2) for i, n in enumerate(names)]  # the photo spans -1 to 1 m
    out = viewer_faces.faces(camera(), wall((-3, 3, 2.0)), facets, {"refined": True, "facet_px_old_new_n": rows})
    assert [(f["id"], f["errorPx"]) for f in out] == [("bad", 5.1), ("thin", None), ("unmeasured", None)]


def test_a_bad_face_hit_by_a_single_ray_is_listed():
    sliver = facet("sliver", 0.001, 0.019, 0.001, 0.019)
    scene = wall((-3, 3, 2.0))
    assert (viewer_faces.owners(camera(), scene, [sliver])[0] == 0).sum() == 1
    (found,) = viewer_faces.faces(camera(), scene, [sliver], None)
    assert found["errorPx"] is None and inside(found, 404, 304)


def test_a_camera_that_was_not_refined_reports_the_registered_error():
    assert viewer_faces.error_of({**LENS, "refined": False}, "left") == 9.0


def test_a_face_hidden_behind_another_or_turned_away_is_not_listed():
    front, behind = facet("front", -3.0, 3.0), facet("behind", -3.0, 3.0, z=3.0)
    away = facet("away", -3.0, 3.0, turned=True)
    out = viewer_faces.faces(camera(), wall((-3, 3, 2.0), (-3, 3, 3.0)), [away, front, behind], None)
    assert [f["id"] for f in out] == ["front"]
