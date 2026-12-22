"""Why parts of a photo have no tile: per wall face the share of its pixels for each reason, for the run's summary."""

import numpy as np

REASONS = ("covered", "noFrame", "notSharper", "differs", "edges")
NO_FACE = 255


def reasons(alpha, good, sharper, bad) -> np.ndarray:
    """Index into REASONS per pixel; the first that applies."""
    return np.select([alpha > 0, ~good, ~sharper, bad], range(4), 4).astype(np.uint8)


def table(why: np.ndarray, face: np.ndarray, names: list[str]) -> dict:
    """{outside: % of the photo that shows no wall face, faces: {id: {ofPhoto: %, and per reason % of the face}}}."""
    faces = {}
    for i, name in enumerate(names):
        on = face == i
        if on.any():
            counts = np.bincount(why[on], minlength=len(REASONS))
            faces[name] = {"ofPhoto": percent(on.mean()),
                           **{r: percent(c / on.sum()) for r, c in zip(REASONS, counts)}}
    return {"outside": percent((face == NO_FACE).mean()), "faces": faces}


def percent(share) -> float:
    return round(100 * float(share), 1)
