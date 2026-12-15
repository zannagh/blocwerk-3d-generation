"""One flat surface found in a scan."""

from dataclasses import dataclass, field

import numpy as np

UP = np.array([0.0, 1.0, 0.0])


@dataclass
class Surface:
    """A plane (point c, outward normal n), its in-plane axes u (along) and v (up) and the points on it."""
    c: np.ndarray
    n: np.ndarray
    u: np.ndarray
    v: np.ndarray
    points: np.ndarray
    solid: np.ndarray | None = None  # (k, 2) in-plane centres of the cells that belong to it
    area: float = 0.0
    support: float = 0.0  # share of `area` with points on the plane itself
    relief: float = 0.0  # share of `area` with something standing in front of the plane
    views: int = 0
    holds: np.ndarray | None = None  # (k, 2) in-plane centres of small separate things in front (holds)
    polygon: np.ndarray | None = None  # (k, 2) convex outline, in-plane
    notes: list[str] = field(default_factory=list)  # what a person should look at
    kickboard: bool = False
    edges: list[dict] = field(default_factory=list)  # what ends each side of the outline (edges.classify)

    @classmethod
    def of(cls, c, n, points) -> "Surface":
        u, v = axes(n)
        return cls(np.asarray(c, float), np.asarray(n, float), u, v, points)

    @property
    def tilt(self) -> float:
        """Lean out of the vertical in degrees: + overhang, 90 = roof, -90 = floor."""
        return float(np.degrees(np.arcsin(np.clip(-self.n[1], -1, 1))))

    def local(self, x: np.ndarray):
        """In-plane coordinates and height out of the plane."""
        d = x - self.c
        return d @ self.u, d @ self.v, d @ self.n

    def box(self) -> np.ndarray:
        """(aMin, aMax, bMin, bMax) of the outline, or of the cells before there is one."""
        ab = self.polygon if self.polygon is not None else self.solid
        return np.array([ab[:, 0].min(), ab[:, 0].max(), ab[:, 1].min(), ab[:, 1].max()])

    def size(self) -> tuple[float, float]:
        x = self.box()
        return x[1] - x[0], x[3] - x[2]


def axes(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """u horizontal, v up the surface, u x v = n. A level surface takes the world x axis instead."""
    u = np.cross(UP, n)
    if np.linalg.norm(u) < 0.25:
        u = np.array([1.0, 0, 0]) - n[0] * n
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)
