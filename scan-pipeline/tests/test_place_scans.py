"""Matching a scan to the wall's reference scan: the same wall is placed, anything doubtful refused."""

import json

import numpy as np
import pytest
import synthetic_wall as sw
from scanpipe import facets as facet_model
from scanpipe.findfacets import planes, run
from scanpipe.placing import reference, scan_match
from scanpipe.placing.refusal import PlacementRefused
from scanpipe.placing.similarity import apply, parts

TURN = np.radians(70)
T = np.array([[np.cos(TURN), 0, np.sin(TURN), 2], [0, 1, 0, .3], [-np.sin(TURN), 0, np.cos(TURN), -5], [0, 0, 0, 1]])


@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    points, normals, c2w = sw.wall(seed=0)
    d = tmp_path_factory.mktemp("ref")
    run.write(d, run.find_surfaces(points, normals, c2w))
    M = np.array(json.loads((d / "placement.json").read_text())["model_to_world"])
    reference.save_cloud(d / "cloud.npz", points, normals, facet_model.load_facets(d / "model.json"), M)
    return reference.Reference.load(d), M


def new_scan(M=T, seed=1):
    """The same wall scanned again (other noise and sampling), placed in the room by M."""
    points, normals, c2w = sw.wall(seed=0)
    rng = np.random.default_rng(seed)
    points = points + rng.normal(0, 0.002, points.shape)
    keep = rng.random(len(points)) < 0.8
    return transform(points[keep], normals[keep], c2w, M)


def transform(points, normals, c2w, M):
    s = abs(parts(M)[0])  # a mirror has a negative determinant, not a negative size
    pose = c2w.copy()
    pose[:, :3, 3] = apply(M, c2w[:, :3, 3])
    pose[:, :3, :3] = M[:3, :3] / s @ c2w[:, :3, :3]
    return apply(M, points), normals @ (M[:3, :3] / s).T, pose


def mirrored(scan):
    """A mirror image of the wall seen by real (right-handed) cameras: only their sideways axis turns back."""
    points, normals, c2w = scan
    pose = c2w.copy()
    pose[:, :3, 0] *= -1
    return points, normals, pose


def try_match(ref, points, normals, c2w):
    kept = run.find_surfaces(points, normals, c2w).kept
    return scan_match.match(ref[0], kept, *planes.thin(points, normals, reference.CLOUD_CELL))


def error_mm(ref, M_found, M_true):
    """Largest distance on the main wall between the found and the true placement."""
    f = ref[0].facets[0]
    a, b = np.meshgrid(np.linspace(f.a0, f.a1, 5), np.linspace(f.b0, f.b1, 5))
    x = f.point(a.ravel(), b.ravel())
    return np.linalg.norm(apply(M_found, x) - apply(M_true, x), axis=1).max() * 1000


def test_the_same_wall_turned_and_moved_is_placed(ref):
    M, numbers = try_match(ref, *new_scan())
    assert error_mm(ref, M, T @ ref[1]) < 5
    assert numbers["tiles_alike"] > 0.8


def test_a_slightly_different_size_is_found(ref):
    S = T.copy()
    S[:3, :3] *= 1.008
    M, numbers = try_match(ref, *new_scan(S))
    assert numbers["scale"] == pytest.approx(1.008, abs=0.002)
    assert error_mm(ref, M, S @ ref[1]) < 6


@pytest.mark.parametrize("name,scan,reason", [
    ("another wall", lambda: transform(*sw.wall(seed=5), T), ""),
    ("mirrored", lambda: mirrored(new_scan(T @ np.diag([-1.0, 1, 1, 1]))), ""),
    ("scaled 3 %", lambda: new_scan(np.diag([1.03, 1.03, 1.03, 1]) @ T), "size differs"),
])
def test_bad_input_is_refused(ref, name, scan, reason):
    with pytest.raises(PlacementRefused) as refused:
        try_match(ref, *scan())
    assert reason in " ".join(refused.value.reasons)


def shuffled(points, main, share, seed=3, size=0.25):
    """`share` of the 25 cm squares of the main wall have their holds swapped with other squares (holds moved)."""
    a, b, h = main.to_abn(points)
    hold = (h > 0.01) & (h < 0.3)
    i, j = np.floor(a / size).astype(int), np.floor(b / size).astype(int)
    cells = np.unique(np.stack([i, j], 1)[hold], axis=0)
    rng = np.random.default_rng(seed)
    chosen = cells[rng.permutation(len(cells))[:int(share * len(cells))]]
    out = points.copy()
    for x, y in zip(chosen, chosen[rng.permutation(len(chosen))]):
        m = hold & (i == x[0]) & (j == x[1])
        out[m] += (y[0] - x[0]) * size * main.u + (y[1] - x[1]) * size * main.v
    return out


@pytest.fixture(scope="module")
def dense_ref(tmp_path_factory):
    """A wall with as many holds as a real one (about 40 per square metre)."""
    points, normals, c2w = sw.wall(seed=0, holds=480)
    d = tmp_path_factory.mktemp("dense")
    run.write(d, run.find_surfaces(points, normals, c2w))
    M = np.array(json.loads((d / "placement.json").read_text())["model_to_world"])
    reference.save_cloud(d / "cloud.npz", points, normals, facet_model.load_facets(d / "model.json"), M)
    return reference.Reference.load(d), M, (points, normals, c2w)


def test_a_quarter_of_the_holds_moved_is_still_placed_right(dense_ref):
    points, normals, c2w = dense_ref[2]
    main = facet_model.transform(dense_ref[0].facets, dense_ref[1])[0]
    M, _ = try_match(dense_ref, *transform(shuffled(points, main, 0.25), normals, c2w, T))
    assert error_mm(dense_ref, M, T @ dense_ref[1]) < 5


def test_half_of_the_holds_moved_is_refused(dense_ref):
    points, normals, c2w = dense_ref[2]
    main = facet_model.transform(dense_ref[0].facets, dense_ref[1])[0]
    with pytest.raises(PlacementRefused):
        try_match(dense_ref, *transform(shuffled(points, main, 0.5), normals, c2w, T))


def test_a_scan_without_a_wall_like_the_main_wall_is_refused(ref):
    points, normals, c2w = new_scan(T @ np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]]))
    with pytest.raises((PlacementRefused, RuntimeError)):
        try_match(ref, points, normals, c2w)


@pytest.mark.parametrize("shift_mm,placed", [(0, True), (30, False)])
def test_squares_still_shifted_after_the_fit_are_refused(ref, shift_mm, placed):
    points, normals, _ = new_scan()
    main = ref[0].facets[0]
    M = T @ ref[1]
    M[:3, 3] += M[:3, :3] @ main.u * shift_mm / 1000  # the model put shift_mm along the wall
    numbers = scan_match.tile_numbers(ref[0], M, planes.thin(points, normals, reference.CLOUD_CELL)[0])
    assert (numbers["tile_shift_mm_p50_p90"][0] <= scan_match.TILE_SHIFT_MM) == placed, numbers
