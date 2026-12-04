import json

import numpy as np
import pytest

from scanpipe import viewer_store, viewer_tiles


def builder(names=("0_0",), content=b"a", fail=False):
    calls = []

    def build(folder):
        calls.append(folder)
        (folder / "x2").mkdir()
        for name in names:
            (folder / "x2" / f"{name}.webp").write_bytes(content)
        if fail:
            raise RuntimeError("crash")
        return {"2": list(names)}

    return build, calls


def scan(tmp_path):
    out = tmp_path / "out"
    (out / "surface").mkdir(parents=True)
    (out / "surface" / "mesh.ply").write_bytes(b"mesh one")
    model = tmp_path / "model.json"
    model.write_text("{}", encoding="utf-8")
    return out, model


def test_tiles_are_kept_while_nothing_changed_and_rebuilt_after_a_new_mesh_or_model(tmp_path):
    out, model = scan(tmp_path)
    folder = out / "viewer" / "tiles" / "a"
    build, calls = builder()
    for _ in range(2):
        viewer_store.rebuilt(folder, viewer_store.stamps(out, model), build)
    assert len(calls) == 1
    (out / "surface" / "mesh.ply").write_bytes(b"mesh two")
    viewer_store.rebuilt(folder, viewer_store.stamps(out, model), build)
    model.write_text('{"x": 1}', encoding="utf-8")
    viewer_store.rebuilt(folder, viewer_store.stamps(out, model), build)
    assert len(calls) == 3


def test_a_crash_leaves_nothing_that_counts_even_when_the_old_key_returns(tmp_path):
    folder = tmp_path / "a"
    viewer_store.rebuilt(folder, {"camera": "A"}, builder(content=b"A")[0])
    with pytest.raises(RuntimeError):
        viewer_store.rebuilt(folder, {"camera": "B"}, builder(content=b"B", fail=True)[0])
    assert viewer_store.saved_levels(folder, {"camera": "A"}) is None
    viewer_store.rebuilt(folder, {"camera": "A"}, builder(content=b"A")[0])
    assert (folder / "x2" / "0_0.webp").read_bytes() == b"A"


def test_old_tiles_do_not_survive_a_rebuild_and_a_missing_or_cut_off_file_rebuilds(tmp_path):
    folder = tmp_path / "a"
    viewer_store.rebuilt(folder, {"k": 1}, builder(names=("0_0", "1_0"))[0])
    viewer_store.rebuilt(folder, {"k": 2}, builder(names=("0_0",))[0])
    assert [p.name for p in (folder / "x2").iterdir()] == ["0_0.webp"]
    (folder / "x2" / "0_0.webp").unlink()
    assert viewer_store.saved_levels(folder, {"k": 2}) is None
    viewer_store.rebuilt(folder, {"k": 2}, builder()[0])
    (folder / "done.json").write_text('{"key": {"k"', encoding="utf-8")
    assert viewer_store.saved_levels(folder, {"k": 2}) is None


def test_a_json_file_is_replaced_whole(tmp_path):
    path = tmp_path / "viewer.json"
    viewer_store.write_json(path, {"a": 1})
    with pytest.raises(TypeError):
        viewer_store.write_json(path, {"a": object()})
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}


def test_a_noisy_tile_stays_under_the_limit():
    noise = np.random.default_rng(0).integers(0, 255, (1536, 1536, 4), np.uint8)
    noise[..., 3] = 255
    assert len(viewer_tiles.encode(noise)) <= viewer_tiles.LIMIT
