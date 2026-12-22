"""Which tiles are still good, and writing so that a crash never leaves something that reads as finished.

A photo's tiles are built in a folder beside the target and swapped in; its done.json names everything they were made
from. Old tiles count only if all of that is unchanged and every listed file is there.
"""

import hashlib
import json
import os
import shutil
from pathlib import Path

VERSION = 1  # raise when the tiles' making changes
SOURCES = ("surface/mesh.ply", "poses.json", "keyframes/keyframes.json", "ortho/facets-world.json")
WEB = ("web/mesh.gltf.json", "web/mesh-texture.jpg")  # cut into pieces on every run; the tiles do not use them


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def stamps(out: Path, wall_model: Path) -> dict:
    """What every photo's tiles are rendered from, besides the photo and its camera."""
    return {"version": VERSION, "wallModel": file_digest(wall_model), **digests(out, SOURCES)}


def digests(out: Path, names) -> dict:
    return {name: file_digest(out / name) for name in names if (out / name).exists()}


def filled(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def tile_files(folder: Path, levels: dict) -> list[Path]:
    return [folder / f"x{level}" / f"{name}.webp" for level, names in levels.items() for name in names]


def complete(viewer: Path) -> bool:
    """Whether viewer.json is there and so is every file it lists, and each photo's distances (viewer_distance)."""
    try:
        doc = json.loads((viewer / "viewer.json").read_text(encoding="utf-8"))
        files = [viewer / doc["mesh"]["texture"], *(viewer / c["file"] for c in doc["mesh"]["chunks"])]
        for photo in doc["photos"]:
            files += tile_files(viewer / "tiles" / photo["name"], photo["levels"])
            files.append(viewer.parent / "photos" / f"{photo['name']}.dist")
        return all(filled(f) for f in files)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def write_json(path: Path, doc, **kwargs) -> None:
    """All or nothing."""
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(doc, **kwargs), encoding="utf-8")
    os.replace(temp, path)


def saved_levels(folder: Path, key: dict):
    """The tile names of an earlier build that still counts, or None."""
    try:
        done = json.loads((folder / "done.json").read_text(encoding="utf-8"))
        if done["key"] != key:
            return None
        levels = done["levels"]
        return levels if all(filled(f) for f in tile_files(folder, levels)) else None
    except (OSError, ValueError, KeyError, AttributeError):
        return None


def rebuilt(folder: Path, key: dict, build) -> dict:
    """Tile names of `folder`: the earlier ones if they still count, else `build(temp folder)`'s, swapped in whole."""
    levels = saved_levels(folder, key)
    if levels is not None:
        return levels
    (folder / "done.json").unlink(missing_ok=True)  # from here on the old tiles do not count
    temp = folder.with_name(folder.name + ".building")
    shutil.rmtree(temp, ignore_errors=True)
    temp.mkdir(parents=True)
    levels = build(temp)
    write_json(temp / "done.json", {"key": key, "levels": levels})
    shutil.rmtree(folder, ignore_errors=True)
    temp.rename(folder)
    return levels
