"""Downloads that go on where they stopped: bytes arrive in `<name>.part`, a `Range` request continues it, and the file
gets its final name only after its size and SHA-256 matched. A file at its final name is therefore whole and checked,
and a second run skips it."""

import hashlib
import http.client
import os
from pathlib import Path

from .api import CHUNK, NETWORK, Api
from .errors import Stopped, Transient


class Corrupt(Transient):
    """The file arrived but its size or hash is wrong: the part is dropped and the next try starts over."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def receive(response, part: Path, append: bool, stop) -> None:
    if not append:
        part.unlink(missing_ok=True)
    with open(part, "ab") as handle:
        while True:
            try:
                block = response.read(CHUNK)
            except http.client.IncompleteRead as cut:
                handle.write(cut.partial)  # what arrived before the connection dropped: the next try goes on after it
                raise
            except OSError as error:  # the connection, not the disk: only the answer is read here
                raise Transient(f"{part.stem}: connection lost ({error})") from None
            if not block:
                return
            if stop is not None and stop.is_set():
                raise Stopped("download stopped")
            handle.write(block)


def fetch(api: Api, path: str, dest: Path, size: int, digest: str, stop=None) -> bool:
    """Downloads `path` to `dest` unless it is there; True when bytes were fetched. Raises Transient (and Corrupt)
    for the caller's retry."""
    if dest.is_file() and dest.stat().st_size == size:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    if have < size:
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with api.request("GET", path, headers=headers) as response:
                # 206: the server continues at `have`; 200: it sends the whole file again
                receive(response, part, append=response.status == 206, stop=stop)
        except NETWORK as error:  # the bytes so far stay in the part; the next try continues there
            raise Transient(f"{dest.name}: connection lost ({error})") from None
    elif not part.exists():
        part.touch()  # an empty file
    if part.stat().st_size < size:  # the body ended early: the next try goes on from here
        raise Transient(f"{dest.name}: {part.stat().st_size} of {size} bytes arrived")
    if part.stat().st_size != size or sha256(part) != digest.lower():
        part.unlink()
        raise Corrupt(f"{dest.name}: size or SHA-256 does not match")
    os.replace(part, dest)
    return True
