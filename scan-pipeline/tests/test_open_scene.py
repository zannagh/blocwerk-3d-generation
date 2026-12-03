"""open_scene() and DepthRenders.visible() on a tiny package, with and without LiDAR depth maps."""
import json

import cv2
import numpy as np
import open3d as o3d
import pytest
from PIL import Image

from scanpipe.lidar_check import LidarDepths, carve
from scanpipe.ortho_views import DepthRenders, open_scene
from scanpipe.package import ScanPackage

W, H, F = 640, 360, 300.0
INTRINSICS = {"fx": F, "fy": F, "cx": W / 2, "cy": H / 2}
POSE = np.eye(4).T.ravel().tolist()  # camera at the origin, looking along -z


def package(tmp_path, depth_m=None, depth_key=True, autofocus=False, frames=30):
    camera = [{"exposureDurationSeconds": 0.002, "lensPosition": (0.5 + 0.1 * (i % 2) if autofocus else 0.5)} for i in range(frames)]
    manifest = {"scanId": "t", "video": {"width": W, "height": H},
                "frames": [{"t": i / 10, "pose": POSE, "intrinsics": INTRINSICS, "camera": camera[i]} for i in range(frames)]}
    if depth_key:
        manifest["depth"] = []
    if depth_m is not None:
        (tmp_path / "depth").mkdir()
        for i in range(frames):
            names = {"file": f"depth/f{i:06d}.png", "confidenceFile": f"depth/f{i:06d}-c.png"}
            Image.fromarray(np.full((48, 64), int(depth_m * 1000), np.uint16)).save(tmp_path / names["file"])
            Image.fromarray(np.full((48, 64), 2, np.uint8)).save(tmp_path / names["confidenceFile"])
            manifest["depth"].append(names)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    out = tmp_path / "out"
    (out / "keyframes" / "images").mkdir(parents=True)
    cv2.imwrite(str(out / "keyframes" / "images" / "f000000.jpg"), np.zeros((H, W, 3), np.uint8))
    (out / "keyframes" / "keyframes.json").write_text(json.dumps({"keyframes": [{"frame": 0, "image": "f000000.jpg", "blur_px": 0.5}]}))
    (out / "poses.json").write_text(json.dumps({"frames": [{"pose": POSE, "intrinsics": INTRINSICS}] * frames}))
    np.savez(out / "keyframe-poses.npz", frames=np.array([0]), c2w=np.eye(4)[None])
    return ScanPackage.open(tmp_path), out


def sheet(z, half=2.0, step=0.02):
    """A finely divided square at distance z, facing the camera."""
    n = int(2 * half / step) + 1
    xs, ys = np.meshgrid(np.linspace(-half, half, n), np.linspace(-half, half, n))
    verts = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, -z)], 1)
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    tris = np.concatenate([np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)])
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(tris))


def sees(views, depth, z, lidar=True):
    """Whether view 0 sees the point straight ahead at distance z."""
    u, v, zz, d = views.project(0, np.array([[0.0, 0.0, -z]]))
    return bool(depth.visible(0, u, v, d, zz if lidar else None)[0])


@pytest.mark.parametrize("depth_key", [True, False])
@pytest.mark.parametrize("autofocus", [True, False])
def test_without_depth_maps_the_mesh_alone_decides(tmp_path, depth_key, autofocus):
    pk, out = package(tmp_path, depth_key=depth_key, autofocus=autofocus)
    mesh = sheet(2.0) + sheet(1.0, half=0.1)
    count = len(mesh.vertices)
    views, depth = open_scene(pk, out, mesh)
    assert depth.lidar is None and len(mesh.vertices) == count and np.isfinite(views.focus).all()
    assert sees(views, depth, 1.0) and not sees(views, depth, 2.0)


def test_lidar_without_maps_answers_nothing(tmp_path):
    pk, _ = package(tmp_path, depth_key=False)
    depth, conf = LidarDepths(pk).sample(0, np.array([10.0]), np.array([10.0]))
    assert depth[0] == 0 and conf[0] == 0


def test_open_scene_carves_the_ghost_and_reopens_the_wall(tmp_path):
    pk, out = package(tmp_path, depth_m=2.0)
    mesh = sheet(2.0) + sheet(1.0, half=0.1)
    views, depth = open_scene(pk, out, mesh, step=1)
    assert np.asarray(mesh.vertices)[:, 2].max() < -1.9
    assert depth.lidar is not None and sees(views, depth, 2.0)


def test_lidar_overrules_a_ghost_that_is_still_in_the_mesh(tmp_path):
    pk, out = package(tmp_path, depth_m=2.0)
    views, _ = open_scene(pk, out, sheet(2.0), step=1)
    ghost = sheet(2.0) + sheet(1.0, half=0.1)
    with_lidar, without = DepthRenders(views, ghost, lidar=LidarDepths(pk)), DepthRenders(views, ghost)
    assert sees(views, with_lidar, 2.0) and not sees(views, without, 2.0)
    assert not sees(views, with_lidar, 2.0, lidar=False)  # no depth along the axis given: the mesh decides


def test_lidar_blocks_what_the_mesh_misses_but_not_on_the_flat_plane(tmp_path):
    pk, out = package(tmp_path, depth_m=1.0)
    views, _ = open_scene(pk, out, sheet(1.0), step=1)
    depth = DepthRenders(views, sheet(2.0), lidar=LidarDepths(pk))
    assert not sees(views, depth, 2.0) and sees(views, DepthRenders(views, sheet(2.0)), 2.0)
    depth.extra = 0.30  # the flat-plane mode uses the mesh alone
    assert sees(views, depth, 2.0)


def test_carving_an_empty_mesh_removes_nothing(tmp_path):
    pk, _ = package(tmp_path, depth_m=2.0)
    assert carve(o3d.geometry.TriangleMesh(), [0, 1], LidarDepths(pk), lambda f, X: (X[:, 0], X[:, 1], X[:, 2])) == 0.0
