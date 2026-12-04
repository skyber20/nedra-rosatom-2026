from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Axis:
    collar: tuple[int, int]
    toe: tuple[int, int]
    collar_m: float
    depth_m: float

    def __post_init__(self):
        if self.toe[1] <= self.collar[1] or self.depth_m <= 0:
            raise ValueError("Axis must have a positive vertical span and depth")

    def x(self, y):
        fraction = (y - self.collar[1]) / (self.toe[1] - self.collar[1])
        return self.collar[0] + fraction * (self.toe[0] - self.collar[0])

    @property
    def metres_per_pixel(self):
        return self.depth_m / (self.toe[1] - self.collar[1])

    def elevation(self, y):
        return self.collar_m - (y - self.collar[1]) * self.metres_per_pixel

    def y_at(self, elevation):
        return self.collar[1] + (self.collar_m - elevation) / self.metres_per_pixel


def load_raster(spec: dict) -> Image.Image:
    path = Path(spec["image"])
    if sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(f"{path}: coordinates belong to a different raster")
    with Image.open(path) as image:
        return image.convert("RGB")


def neutral_ink(image: Image.Image) -> np.ndarray:
    """Local contrast of nearly neutral ink, including strokes on tinted paper."""
    rgb = np.asarray(image)
    light = rgb.max(axis=2)
    chroma = light - rgb.min(axis=2)
    background = cv2.morphologyEx(light, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    weight = np.clip((76.0 - chroma) / 52.0, 0, 1)
    return ((background - light) * weight).astype(np.uint8)


def strip_box(image: Image.Image, axis: Axis, margin: int, pad_y: int = 0):
    a, b = axis.collar, axis.toe
    return (max(0, min(a[0], b[0]) - margin), max(0, a[1] - pad_y),
            min(image.width, max(a[0], b[0]) + margin + 1), min(image.height, b[1] + pad_y + 1))
