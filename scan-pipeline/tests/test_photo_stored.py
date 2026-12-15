import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from scanpipe import photo_stored, photos_io, viewer

FIXTURE = Path(__file__).parent / "data" / "jfif_icc_exif_xmp_iptc.jpg"
# SHA-256 of what the server's StoredPhotoSanitizer.Sanitize makes of FIXTURE (792 bytes), printed once by the server's
# own C# code. The fixture has JFIF, an ICC profile, EXIF (orientation 1, lens), XMP, an APP13 block, a comment and
# bytes after the end marker.
SERVER_HASH = "3527491886284b6902fa2a7633916cefe942b1e4ec6e30c95853fbdf2042960f"


def test_the_hash_is_the_one_the_server_computes():
    assert photo_stored.stored_sha256(FIXTURE.read_bytes()) == SERVER_HASH


def test_only_jfif_icc_and_the_image_survive():
    kept = photo_stored.stored_bytes(FIXTURE.read_bytes())
    assert len(kept) == 792
    assert [hex(m) for m, _, _ in photo_stored.segments(kept) if m][:2] == ["0xe0", "0xe2"]
    for gone in (b"Exif", b"xmpmeta", b"Photoshop", b"made for the hash test", b"trailer"):
        assert gone not in kept
    assert kept.endswith(b"\xff\xd9")
    assert cv2.imdecode(np.frombuffer(kept, np.uint8), cv2.IMREAD_COLOR).shape == (24, 32, 3)


def test_a_photo_the_pipeline_wrote_hashes_like_the_same_photo_without_its_lens_tags(tmp_path):
    image = np.full((20, 30, 3), 90, np.uint8)
    with_lens = photos_io.Photo("a", image, 14.0, {}, _lens_exif())
    without = photos_io.Photo("a", image, 14.0, {}, b"")
    photos_io.write_jpeg(tmp_path / "with.jpg", with_lens)
    photos_io.write_jpeg(tmp_path / "without.jpg", without)
    a, b = [(tmp_path / n).read_bytes() for n in ("with.jpg", "without.jpg")]
    assert a != b and hashlib.sha256(a).hexdigest() != hashlib.sha256(b).hexdigest()
    assert photo_stored.stored_sha256(a) == photo_stored.stored_sha256(b)


def test_viewer_json_lists_the_stored_hash_not_the_file_hash(tmp_path, monkeypatch):
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "p.jpg").write_bytes(FIXTURE.read_bytes())
    monkeypatch.setattr(viewer.viewer_store, "rebuilt", lambda *a, **k: {})
    cam = type("C", (), {"width": 32, "height": 24})()
    monkeypatch.setattr(viewer, "model_camera", lambda *a: {})
    entry = viewer.photo_entry(tmp_path, "p", cam, (0, 0), None, {}, lambda *a: {})
    assert entry["photoSha256"] == SERVER_HASH


def test_an_exif_orientation_the_server_would_write_back_is_refused():
    jpeg = FIXTURE.read_bytes()
    turned = jpeg.replace(bytes.fromhex("011200030000000100010000"), bytes.fromhex("011200030000000100060000"))
    assert turned != jpeg
    with pytest.raises(ValueError, match="orientation"):
        photo_stored.stored_bytes(turned)


@pytest.mark.parametrize("bad", [b"", b"\xff\xd8", b"not a jpeg", FIXTURE.read_bytes()[:300]])
def test_a_broken_jpeg_is_refused(bad):
    with pytest.raises(ValueError):
        photo_stored.stored_bytes(bad)


def _lens_exif() -> bytes:
    return photos_io.kept_exif({}, {0x920A: (14, 1), 0xA405: 14})
