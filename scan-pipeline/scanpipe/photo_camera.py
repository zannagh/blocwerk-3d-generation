"""A registered still photo's camera: OpenCV axes, world -> camera x_cam = R X + t, radial lens."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class PhotoCamera:
    R: np.ndarray
    t: np.ndarray
    f: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    width: int = 0
    height: int = 0

    @property
    def centre(self) -> np.ndarray:
        return -self.R.T @ self.t

    def params(self) -> np.ndarray:
        return np.r_[Rotation.from_matrix(self.R).as_rotvec(), self.t, np.log(self.f), self.k1, self.k2]

    def with_params(self, p: np.ndarray) -> "PhotoCamera":
        return PhotoCamera(Rotation.from_rotvec(p[:3]).as_matrix(), p[3:6].copy(), float(np.exp(p[6])), self.cx,
                           self.cy, float(p[7]), float(p[8]), self.width, self.height)

    def project(self, X: np.ndarray):
        """Pixel (u, v) in the photo, depth z and distance for world points X (..., 3)."""
        Xc = X @ self.R.T + self.t
        z = Xc[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = Xc[..., 0] / z, Xc[..., 1] / z
            r2 = x * x + y * y
            d = 1 + self.k1 * r2 + self.k2 * r2 * r2
            inside = (z > 0) & (r2 < self.r2_max())
            u = np.where(inside, self.f * x * d + self.cx, -1e4)
            v = np.where(inside, self.f * y * d + self.cy, -1e4)
        return u, v, z, np.linalg.norm(Xc, axis=-1)

    def r2_max(self) -> float:
        hw, hh = max(self.cx, self.width - self.cx), max(self.cy, self.height - self.cy)
        return 1.2 * (hw ** 2 + hh ** 2) / self.f ** 2

    def rays(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """World directions (unit) of the photo pixels (u, v) (distorted positions)."""
        xd, yd = (u - self.cx) / self.f, (v - self.cy) / self.f
        x, y = xd.copy(), yd.copy()
        for _ in range(10):
            r2 = x * x + y * y
            g = 1 + self.k1 * r2 + self.k2 * r2 * r2
            x, y = xd / g, yd / g
        d = np.stack([x, y, np.ones_like(x)], -1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return d @ self.R

    def to_json(self) -> dict:
        return {"R": self.R.ravel().round(9).tolist(), "t": self.t.round(6).tolist(), "f": round(self.f, 2),
                "cx": self.cx, "cy": self.cy, "k1": round(self.k1, 5), "k2": round(self.k2, 5),
                "width": self.width, "height": self.height, "centre": self.centre.round(4).tolist()}

    @classmethod
    def from_json(cls, d: dict) -> "PhotoCamera":
        return cls(np.array(d["R"]).reshape(3, 3), np.array(d["t"]), d["f"], d["cx"], d["cy"], d["k1"], d["k2"],
                   d["width"], d["height"])
