"""Where the photo really shows what the camera says it should: patches of the predicted picture found in the photo."""

import cv2
import numpy as np

PATCH, STEP, SEARCH = 48, 48, 24  # px at the matching scale
MIN_SCORE, MIN_SEEN, MIN_TEXTURE = 0.5, 0.9, 12.0


def normalised(image):
    """Grey with local mean and contrast removed, so exposure and colour do not drive the match."""
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    d = g - cv2.GaussianBlur(g, (0, 0), 8)
    return d / (np.sqrt(cv2.GaussianBlur(d * d, (0, 0), 8)) + 6)


def peak(score):
    """Subpixel (x, y) and value of the best match; None at the border of the search window."""
    y, x = np.unravel_index(int(np.argmax(score)), score.shape)
    if not (0 < x < score.shape[1] - 1 and 0 < y < score.shape[0] - 1):
        return None
    out = []
    for lo, mid, hi in ((score[y, x - 1], score[y, x], score[y, x + 1]), (score[y - 1, x], score[y, x], score[y + 1, x])):
        curve = lo - 2 * mid + hi
        out.append(0.0 if curve == 0 else 0.5 * (lo - hi) / curve)
    return np.array((x + out[0], y + out[1])), float(score[y, x])


def match(predicted, photo, seen):
    """(patch centres in the predicted picture, where the photo shows them), both (n, 2) px."""
    a, b = normalised(predicted), normalised(photo)
    grey = cv2.cvtColor(predicted, cv2.COLOR_BGR2GRAY)
    centres, found = [], []
    h, w = grey.shape
    for y in range(SEARCH, h - PATCH - SEARCH, STEP):
        for x in range(SEARCH, w - PATCH - SEARCH, STEP):
            box = (slice(y, y + PATCH), slice(x, x + PATCH))
            if seen[box].mean() < MIN_SEEN or grey[box].std() < MIN_TEXTURE:
                continue
            window = b[y - SEARCH:y + PATCH + SEARCH, x - SEARCH:x + PATCH + SEARCH]
            best = peak(cv2.matchTemplate(window, a[box], cv2.TM_CCOEFF_NORMED))
            if best and best[1] >= MIN_SCORE:
                c = np.array((x + PATCH // 2, y + PATCH // 2), float)
                centres.append(c)
                found.append(c + best[0] - SEARCH)
    return np.array(centres).reshape(-1, 2), np.array(found).reshape(-1, 2)
