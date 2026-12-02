"""One 2D hold detection, placed on a wall facet."""

from dataclasses import dataclass, field


@dataclass
class Detection:
    """Facet position (a, b) and half-size in mm; `panel` names the image it was found in.

    x and y are the box centre in the panel image (0..1), needed only for perspective panels."""

    id: str
    a: float
    b: float
    half: float
    conf: float
    panel: str = ""
    x: float | None = None
    y: float | None = None
    evidence: object | None = field(default=None, repr=False)
    outline: list | None = field(default=None, repr=False)
    grown: bool = False
