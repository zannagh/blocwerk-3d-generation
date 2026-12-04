"""One texture for all facets of the web mesh: the web app stores one texture per scan mesh.

The main facet's image sits at the top left at its own sampling; the other facets' images are packed in shelves
beside and below it, at the main facet's sampling or, if they do not fit, a little coarser. Each chart gets a
gutter of repeated edge pixels, so filtering and mipmaps do not pull in a neighbour.
"""

import cv2
import numpy as np

SIZE = 4096  # widest and tallest atlas a phone's WebGL takes
GUTTER = 8
SHRINK = 0.95


def shelves(sizes: list[tuple[int, int]], width: int = SIZE):
    """Top-left corner per (w, h), in the given order for the first, tallest first for the rest; and the height used."""
    order = [0] + sorted(range(1, len(sizes)), key=lambda i: -sizes[i][1])
    places = [None] * len(sizes)
    x = y = height = 0
    for i in order:
        w, h = sizes[i][0] + 2 * GUTTER, sizes[i][1] + 2 * GUTTER
        if x + w > width:
            x, y, height = 0, y + height, 0
        places[i] = (x + GUTTER, y + GUTTER)
        x, height = x + w, max(height, h)
    return places, y + height


def scaled_sizes(images, k: float, others: float):
    return [(max(1, int(im.shape[1] * k * (1 if i == 0 else others))),
             max(1, int(im.shape[0] * k * (1 if i == 0 else others)))) for i, im in enumerate(images)]


def build(images: list[np.ndarray], main_px: int):
    """(atlas, charts (x, y, w, h) per image, sampling of the others relative to the main facet's).

    images[0] is the main facet, scaled so that its longer side is `main_px`."""
    k = main_px / max(images[0].shape[:2])
    others = 1.0
    while True:
        sizes = scaled_sizes(images, k, others)
        places, height = shelves(sizes)
        if height <= SIZE and max(w for w, _ in sizes) + 2 * GUTTER <= SIZE:
            break
        others *= SHRINK
    right = max(x + w for (x, _), (w, _) in zip(places, sizes)) + GUTTER
    atlas = np.zeros(((height + 3) // 4 * 4, (right + 3) // 4 * 4, 3), np.uint8)
    charts = []
    for image, (x, y), (w, h) in zip(images, places, sizes):
        small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        padded = cv2.copyMakeBorder(small, GUTTER, GUTTER, GUTTER, GUTTER, cv2.BORDER_REPLICATE)
        atlas[y - GUTTER:y + h + GUTTER, x - GUTTER:x + w + GUTTER] = padded
        charts.append((x, y, w, h))
    return atlas, charts, round(others, 3)


def chart_uv(a, b, facet, chart, atlas_shape) -> np.ndarray:
    """Atlas UVs of facet positions (a, b); positions just outside the facet stay on the chart's edge."""
    x, y, w, h = chart
    s = np.clip((a - facet.a0) / (facet.a1 - facet.a0), 0, 1)
    t = np.clip((facet.b1 - b) / (facet.b1 - facet.b0), 0, 1)
    return np.stack([(x + s * w) / atlas_shape[1], (y + t * h) / atlas_shape[0]], 1).astype(np.float32)
