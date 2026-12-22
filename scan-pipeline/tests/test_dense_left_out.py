"""An image COLMAP finds no source images for gets no depth map; the fusion goes on without it. The model is a real
sparse model (pycolmap), so what counts as "no source images" is what COLMAP reads."""

import json

import numpy as np
import pycolmap
import pytest
from test_dense_maps import MAPS, FakeJob, scan, whole

from scanpipe import dense

POINTS = 8


def sparse_model(folder, names, apart=(), barely=()):
    """Cameras a metre apart in a row; each sees points with the next one, 3 m away. `apart` share no point with any
    other image; `barely` share some with their neighbour, but 100 m away: under 1 degree, too flat for COLMAP."""
    rec = pycolmap.Reconstruction()
    rec.add_camera_with_trivial_rig(pycolmap.Camera.create_from_model_name(1, "SIMPLE_PINHOLE", 1000.0, 1600, 1200))
    seen, shared = {name: 0 for name in names}, []
    for i, (name, following) in enumerate(zip(names, names[1:])):
        lonely = {name, following} & (set(apart) | set(barely))
        if {name, following} & set(apart):
            continue
        for k in range(POINTS):
            shared.append(([i + 0.5, 0.1 * k, 100.0 if lonely else 3.0], [(name, seen[name]), (following, seen[following])]))
            seen[name] += 1
            seen[following] += 1
    for i, name in enumerate(names):
        image = pycolmap.Image(name=name, keypoints=np.full((seen[name], 2), 100.0), camera_id=1, image_id=i + 1)
        rec.add_image_with_trivial_frame(image, pycolmap.Rigid3d(pycolmap.Rotation3d(), np.array([-float(i), 0, 0])))
    ids = {name: i + 1 for i, name in enumerate(names)}
    for xyz, track in shared:
        rec.add_point3D(np.array(xyz), pycolmap.Track([pycolmap.TrackElement(ids[n], k) for n, k in track]))
    folder.mkdir(parents=True)
    rec.write(str(folder))


def job_without(tmp_path, names, gone):
    maps = whole([n for n in names if n not in gone])
    return FakeJob(tmp_path / "dense", maps)


@pytest.mark.parametrize("kind", ["apart", "barely"])
@pytest.mark.parametrize("resume", [False, True])
def test_an_image_without_source_images_does_not_stop_the_fusion(tmp_path, capsys, kind, resume):
    names = scan(tmp_path, views=20)
    sparse_model(tmp_path / "sfm" / "sparse", names, **{kind: [names[7]]})
    job = job_without(tmp_path, names, [names[7]])
    dense.run(tmp_path, job, resume=resume)
    assert job.calls[-1] == "stereo_fusion"
    assert not [c for c in job.calls if isinstance(c, tuple)]  # the maps that are there stay
    assert f"fusing without {names[7]}" in capsys.readouterr().out


def test_an_image_that_has_source_images_is_missing_whatever_the_log_says(tmp_path):
    names = scan(tmp_path, views=20)
    sparse_model(tmp_path / "sfm" / "sparse", names, apart=[names[7]])
    (tmp_path / "dense" / "dense.log").write_text(  # of an earlier try
        f"Ignoring reference image {names[12]}, because it has no source images.\n")
    job = job_without(tmp_path, names, [names[7], names[12]])
    with pytest.raises(SystemExit, match=rf"2 of 40 .*{names[12]}.*missing"):
        dense.run(tmp_path, job, resume=True)
    assert "stereo_fusion" not in job.calls


@pytest.mark.parametrize("count, fuses", [(2, True), (3, False)])
def test_only_a_few_images_may_be_left_out(tmp_path, count, fuses):
    names = scan(tmp_path, views=100)
    gone = [names[i] for i in (10, 40, 70)[:count]]
    sparse_model(tmp_path / "sfm" / "sparse", names, apart=gone)
    job = job_without(tmp_path, names, gone)
    if fuses:
        dense.run(tmp_path, job)
    else:
        with pytest.raises(SystemExit, match="3 of 100 images have no source images"):
            dense.run(tmp_path, job)
    assert ("stereo_fusion" in job.calls) == fuses


def test_no_maps_at_all_stops_even_with_a_left_out_image(tmp_path):
    names = scan(tmp_path, views=20)
    sparse_model(tmp_path / "sfm" / "sparse", names, apart=[names[0]])
    with pytest.raises(SystemExit, match="38 of 40"):
        dense.run(tmp_path, job_without(tmp_path, names, names))


@pytest.mark.parametrize("damage", ["empty", "alone"])
def test_a_left_out_image_with_a_broken_or_single_map_is_not_excused(tmp_path, damage):
    names = scan(tmp_path, views=20)
    sparse_model(tmp_path / "sfm" / "sparse", names, apart=[names[7]])
    job = job_without(tmp_path, names, [names[7]])
    job.maps[f"{MAPS}/depth_maps"][f"{names[7]}.geometric.bin"] = 0 if damage == "empty" else 1000
    with pytest.raises(SystemExit, match="not fusing"):
        dense.run(tmp_path, job)
