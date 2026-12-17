"""Still photos of the wall (optional input of a wall update): loading and the EXIF lens.

HEIC is read with pillow-heif when it is installed, else converted with macOS `sips`. The EXIF
orientation is applied, so pixel (0, 0) is the top-left of the photo as the user sees it. The
starting focal length comes from the 35 mm equivalent focal length (diagonal convention). The photo
written for later stages (write_jpeg) keeps the camera and lens tags, so a run that takes it as input still knows
its lens; its orientation tag is 1, as the pixels are already turned.
"""

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

FULL_FRAME_DIAGONAL_MM = 43.27
KEPT_TAGS = (0x010F, 0x0110)  # Make, Model
KEPT_EXIF_TAGS = (0x829A, 0x829D, 0x8827, 0x920A, 0xA405, 0xA433, 0xA434)  # exposure, f-number, ISO, focal
# length, 35 mm equivalent, lens make, lens model
ORIENTATION, EXIF_IFD = 0x0112, 0x8769
PHOTO_SUFFIXES = (".heic", ".jpg", ".jpeg", ".png")


@dataclass
class Photo:
    name: str
    image: np.ndarray  # BGR, orientation applied
    f35: float  # 35 mm equivalent focal length, 0 if unknown
    exposure: dict
    exif: bytes = b""  # APP1 payload of the kept tags (KEPT_TAGS, KEPT_EXIF_TAGS), empty without a lens tag

    @property
    def size(self) -> tuple[int, int]:
        return self.image.shape[1], self.image.shape[0]

    def focal_px(self, f35: float | None = None) -> float:
        """Focal length in pixels of a 35 mm equivalent focal length: `f35`, else the EXIF one, else 26 mm."""
        w, h = self.size
        return (f35 or self.f35 or 26.0) / FULL_FRAME_DIAGONAL_MM * float(np.hypot(w, h))


def list_photos(paths: list[Path]) -> list[Path]:
    """Files given directly, plus the photo files inside any directory given."""
    out = []
    for p in paths:
        p = Path(p).expanduser()
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in PHOTO_SUFFIXES)
        elif p.suffix.lower() in PHOTO_SUFFIXES:
            out.append(p)
    return out


def unique_stems(files: list[Path]) -> None:
    """Photos are stored by file stem; two files with one stem would overwrite each other."""
    seen: dict[str, Path] = {}
    for f in files:
        if f.stem in seen:
            raise ValueError(f"two photos share the name {f.stem!r}: {seen[f.stem]} and {f}; rename one")
        seen[f.stem] = f


def photo_inputs(paths: list[Path]) -> list:
    """What a photos run depends on: each photo file's path, size and modification time."""
    return [[str(f.resolve()), f.stat().st_size, f.stat().st_mtime_ns] for f in list_photos(paths)]


def _open_image(path: Path, tmp: Path) -> Image.Image:
    if path.suffix.lower() != ".heic":
        return Image.open(path)
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
        return Image.open(path)
    except ImportError:
        if shutil.which("sips") is None:
            raise RuntimeError(f"{path.name}: HEIC needs pillow-heif or macOS sips")
        jpg = tmp / (path.stem + ".jpg")
        subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "95", str(path), "--out", str(jpg)],
                       check=True, capture_output=True)
        return Image.open(jpg)


def load_photo(path: Path) -> Photo:
    with tempfile.TemporaryDirectory() as tmp:
        im = _open_image(Path(path), Path(tmp))
        im.load()
    exif = im.getexif().get_ifd(0x8769)
    rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    exposure = {"exposure_s": _num(exif.get(0x829A)), "iso": _num(exif.get(0x8827)),
                "f_number": _num(exif.get(0x829D)), "focal_mm": _num(exif.get(0x920A))}
    return Photo(Path(path).stem, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), _num(exif.get(0xA405)) or 0.0, exposure,
                 kept_exif(im.getexif(), exif))


def kept_exif(base, exif_ifd) -> bytes:
    """The camera and lens tags as an EXIF block with orientation 1; empty when the photo names no focal length."""
    if exif_ifd.get(0x920A) is None and exif_ifd.get(0xA405) is None:
        return b""
    out = Image.Exif()
    for tag in KEPT_TAGS:
        if base.get(tag) is not None:
            out[tag] = base[tag]
    out[ORIENTATION] = 1
    out[EXIF_IFD] = {tag: exif_ifd[tag] for tag in KEPT_EXIF_TAGS if exif_ifd.get(tag) is not None}
    return out.tobytes()


def write_jpeg(path: Path, photo: Photo, quality: int = 95) -> None:
    """The photo as JPEG, with its kept EXIF block right after the start marker when it has one."""
    ok, buf = cv2.imencode(".jpg", photo.image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"{photo.name}: JPEG encoding failed")
    data = buf.tobytes()
    if photo.exif:
        data = data[:2] + b"\xff\xe1" + (len(photo.exif) + 2).to_bytes(2, "big") + photo.exif + data[2:]
    Path(path).write_bytes(data)


def _num(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, tuple):
        value = value[0]
    try:
        return round(float(value), 6)
    except (TypeError, ValueError):
        return None
