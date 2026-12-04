"""A photo's own camera (lens included) as a render grid at `scale` times the photo's size."""

from dataclasses import dataclass

from .panels import CameraGrid

WALL_DISTANCE = 3.0  # m, only for the grid's mm per px (hole sizes, thin things)


@dataclass
class PhotoGrid(CameraGrid):
    cam: object = None
    scale: float = 1.0

    def rays(self, x, y):
        return self.cam.rays((x + 0.5) / self.scale - 0.5, (y + 0.5) / self.scale - 0.5)


def photo_grid(cam, scene, scale: float) -> PhotoGrid:
    return PhotoGrid(cam.centre, cam.R, cam.f * scale, scene, w=round(cam.width * scale),
                     h=round(cam.height * scale), g=WALL_DISTANCE / (cam.f * scale), cam=cam, scale=scale)
