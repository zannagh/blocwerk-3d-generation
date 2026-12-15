"""A photo as the Blocwerk server stores it, so the hash viewer.json lists is the one the server checks.

The result's photos/<name>.jpg carries a kept EXIF block (lens tags, see photos_io.write_jpeg). The server never
stores that block: before it compares a viewer photo's hash it sanitizes the staged photo, which drops every
metadata segment except the plain JFIF header, the ICC profile and the Adobe colour marker, and everything after
the image's end marker. This module does the same to the bytes, without touching the file, so the lens EXIF stays
in photos/<name>.jpg for the stages that read it.

Port of the server's StoredPhotoSanitizer.Sanitize (keepColour: true), which calls ImageMetadataStripper.StripJpeg
with KeepJpegSegment and JpegStructure.Parse (src/Blocwerk.Core/Capture in zannagh/blocwerk). The server also writes
an EXIF block back when the photo's own EXIF orientation is 2 to 8; the pipeline's photos have the orientation applied
to their pixels and tagged 1 (or no EXIF at all), so there is nothing to write back, and a photo that says otherwise
is refused here instead of hashed to a value the server would not compute.
"""

import hashlib

SOS, EOI = 0xDA, 0xD9
EXIF_ORIENTATION = 0x0112


def segments(jpeg: bytes):
    """(marker, start, end) of each piece of the primary image between SOI and EOI; marker 0 is entropy-coded data.
    Mirrors JpegStructure.Parse: 0xFF fill, standalone markers (TEM, RSTn), 0xFF00 stuffing."""
    if len(jpeg) < 4 or jpeg[0] != 0xFF or jpeg[1] != 0xD8:
        raise ValueError("not a JPEG (no start-of-image marker)")
    pos = 2
    while True:
        while pos + 1 < len(jpeg) and jpeg[pos] == 0xFF and jpeg[pos + 1] == 0xFF:
            pos += 1
        if pos + 1 >= len(jpeg) or jpeg[pos] != 0xFF or jpeg[pos + 1] in (0x00, 0xD8):
            raise ValueError("corrupt or truncated JPEG (segment marker expected)")
        marker = jpeg[pos + 1]
        if marker == EOI:
            return
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            yield marker, pos, pos + 2
            pos += 2
            continue
        if pos + 4 > len(jpeg):
            raise ValueError("truncated JPEG (segment header cut off)")
        length = int.from_bytes(jpeg[pos + 2:pos + 4], "big")
        if length < 2 or length > len(jpeg) - pos - 2:
            raise ValueError(f"corrupt JPEG (segment 0x{marker:02X} length out of range)")
        yield marker, pos, pos + 2 + length
        pos += 2 + length
        if marker == SOS:
            end = _entropy_end(jpeg, pos)
            yield 0, pos, end
            pos = end


def _entropy_end(jpeg: bytes, pos: int) -> int:
    """Offset of the first 0xFF that starts a real marker (not 0xFF00, not RSTn)."""
    while True:
        pos = jpeg.find(b"\xff", pos)
        if pos < 0 or pos + 1 >= len(jpeg):
            raise ValueError("truncated JPEG (image data has no end)")
        if jpeg[pos + 1] == 0x00 or 0xD0 <= jpeg[pos + 1] <= 0xD7:
            pos += 2
            continue
        return pos


def keeps(marker: int, payload: bytes) -> bool:
    """ImageMetadataStripper.KeepJpegSegment with keepColour: true."""
    if marker == 0xE0:
        return payload.startswith(b"JFIF\0")
    if marker == 0xE2:
        return payload.startswith(b"ICC_PROFILE\0")
    if marker == 0xEE:
        return payload.startswith(b"Adobe")
    return not (0xE1 <= marker <= 0xEF or marker == 0xFE)


def stored_bytes(jpeg: bytes) -> bytes:
    """The bytes the server keeps of this JPEG: SOI, the kept segments, every scan, EOI."""
    out, scanned = [jpeg[:2]], False
    for marker, start, end in segments(jpeg):
        scanned |= marker == 0
        if marker == 0 or end - start == 2 or keeps(marker, jpeg[start + 4:end]):
            out.append(jpeg[start:end])
        elif marker == 0xE1 and _orientation_turns(jpeg[start + 4:end]):
            raise ValueError("the photo's EXIF orientation is not 1; the pipeline turns the pixels itself")
    if not scanned:
        raise ValueError("truncated JPEG (no image data)")
    out.append(b"\xff\xd9")
    return b"".join(out)


def _orientation_turns(payload: bytes) -> bool:
    """Whether an Exif APP1 payload names an orientation of 2 to 8 in IFD0 (what the server would write back)."""
    if not payload.startswith(b"Exif\0\0") or len(payload) < 20 or payload[6:8] not in (b"II", b"MM"):
        return False
    tiff, order = payload[6:], "little" if payload[6:8] == b"II" else "big"
    ifd = int.from_bytes(tiff[4:8], order)
    count = int.from_bytes(tiff[ifd:ifd + 2], order) if ifd + 2 <= len(tiff) else 0
    for i in range(count):
        entry = tiff[ifd + 2 + 12 * i:ifd + 14 + 12 * i]
        if len(entry) == 12 and int.from_bytes(entry[:2], order) == EXIF_ORIENTATION:
            return 2 <= int.from_bytes(entry[8:10], order) <= 8
    return False


def stored_sha256(jpeg: bytes) -> str:
    """The SHA-256 (hex) of `stored_bytes`: what ScanViewerPhotoCheck compares a viewer photo against."""
    return hashlib.sha256(stored_bytes(jpeg)).hexdigest()
