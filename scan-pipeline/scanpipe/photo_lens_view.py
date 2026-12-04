"""What a registered photo should look like: the dense mesh seen through its camera (lens included), coloured by the
facets' orthophotos. Cheap next to a keyframe render, and independent of the photo."""

import cv2
import numpy as np
import open3d as o3d

SAMPLING = 0.002  # m per px of the orthophotos used here: about the photo's own
BEHIND, FRONT = -0.05, 0.45  # m off a facet's plane
ROWS = 256


def load_textures(ortho_dir, facets):
    """The facets that have an orthophoto, and those images at SAMPLING."""
    out = []
    for f in facets:
        image = cv2.imread(str(ortho_dir / f"facet-{f.fid}.jpg"))
        if image is None:
            continue
        size = (max(int((f.a1 - f.a0) / SAMPLING), 1), max(int((f.b1 - f.b0) / SAMPLING), 1))
        out.append((f, cv2.resize(image, size, interpolation=cv2.INTER_AREA)))
    return out


def colour(points, textures):
    """(BGR, facet index or -1) of world points (n, 3): from the facet whose plane is nearest."""
    bgr, owner = np.zeros((len(points), 3), np.uint8), np.full(len(points), -1)
    best = np.full(len(points), np.inf)
    for i, (f, image) in enumerate(textures):
        a, b, n = f.to_abn(points)
        with np.errstate(invalid="ignore"):
            inside = (a >= f.a0) & (a < f.a1) & (b > f.b0) & (b <= f.b1) & (n > BEHIND) & (n < FRONT) & (np.abs(n) < best)
        x = np.clip(((a[inside] - f.a0) / SAMPLING).astype(int), 0, image.shape[1] - 1)
        y = np.clip(((f.b1 - b[inside]) / SAMPLING).astype(int), 0, image.shape[0] - 1)
        bgr[inside], owner[inside], best[inside] = image[y, x], i, np.abs(n[inside])
    owner[bgr.max(-1) < 6] = -1  # nothing seen there
    return bgr, owner


def render(cam, scene, textures, scale: float):
    """(image, world points, facet index) per pixel of the photo at `scale`."""
    w, h = round(cam.width * scale), round(cam.height * scale)
    image = np.zeros((h, w, 3), np.uint8)
    points = np.full((h, w, 3), np.nan, np.float32)
    owner = np.full((h, w), -1)
    for y0 in range(0, h, ROWS):
        ys, xs = np.mgrid[y0:min(y0 + ROWS, h), 0:w].astype(float)
        d = cam.rays((xs + 0.5) / scale - 0.5, (ys + 0.5) / scale - 0.5)
        rays = np.concatenate([np.broadcast_to(cam.centre, d.shape), d], -1).astype(np.float32)
        t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        hit = np.isfinite(t)
        X = cam.centre + np.where(hit, t, 0)[..., None] * d
        bgr, who = colour(X[hit], textures)
        rows = slice(y0, y0 + len(ys))
        image[rows][hit], owner[rows][hit], points[rows][hit] = bgr, who, X[hit]
    return image, points, owner
