"""Still photos of the wall (optional input of a wall update): loading and the EXIF lens.

HEIC is read with pillow-heif when it is installed, else converted with macOS `sips`. The EXIF
orientation is applied, so pixel (0, 0) is the top-left of the photo as the user sees it. The
starting focal length comes from the 35 mm equivalent focal length (diagonal convention).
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
PHOTO_SUFFIXES = (".heic", ".jpg", ".jpeg", ".png")


@dataclass
class Photo:
    name: str
    image: np.ndarray  # BGR, orientation applied
    f35: float  # 35 mm equivalent focal length, 0 if unknown
    exposure: dict

    @property
    def size(self) -> tuple[int, int]:
        return self.image.shape[1], self.image.shape[0]

    def focal_px(self, default_f35: float = 26.0) -> float:
        """Starting focal length in pixels from the 35 mm equivalent focal length."""
        w, h = self.size
        return (self.f35 or default_f35) / FULL_FRAME_DIAGONAL_MM * float(np.hypot(w, h))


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
    return Photo(Path(path).stem, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), _num(exif.get(0xA405)) or 0.0, exposure)


def _num(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, tuple):
        value = value[0]
    try:
        return round(float(value), 6)
    except (TypeError, ValueError):
        return None
