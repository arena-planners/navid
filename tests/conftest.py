from __future__ import annotations

import math

import numpy as np
import pytest

INSTRUCTION = (
    "Walk out of the bedroom and turn left. Go down the hallway past the wooden table and stop in front of the "
    "white door on the right."
)

_H, _W = 480, 640
_HFOV = math.radians(90.0)


def corridor_frame(x: float, y: float, yaw: float, seed: int = 0) -> np.ndarray:
    """A 640x480 RGB view down a lit corridor with a door at its end, seen from `(x, y, yaw)`."""
    rng = np.random.default_rng(seed)
    rows = np.arange(_H, dtype=np.float32)[:, None]
    cols = np.arange(_W, dtype=np.float32)[None, :]
    bearing = np.arctan((cols - _W / 2) / (_W / 2) * math.tan(_HFOV / 2)) + yaw
    horizon = _H / 2
    depth_to_end = max(8.0 - x, 0.5)
    wall_left = math.atan2(1.0 - y, depth_to_end)
    wall_right = math.atan2(-1.0 - y, depth_to_end)
    in_corridor = (bearing < wall_left) & (bearing > wall_right)
    half_height = np.where(in_corridor, 120.0 / depth_to_end, 200.0)
    ceiling = rows < horizon - half_height
    floor = rows > horizon + half_height
    image = np.empty((_H, _W, 3), dtype=np.float32)
    image[...] = np.where(in_corridor[..., None], [0.82, 0.80, 0.74], [0.70, 0.66, 0.58])
    image = np.where(ceiling[..., None], [0.92, 0.92, 0.90], image)
    image = np.where(floor[..., None], [0.45, 0.32, 0.20], image)
    door = in_corridor & (np.abs(bearing - math.atan2(0.4 - y, depth_to_end)) < 0.06) & ~ceiling & ~floor
    image = np.where(door[..., None], [0.96, 0.96, 0.96], image)
    table = (np.abs(bearing - math.atan2(0.8 - y, max(4.0 - x, 0.3))) < 0.12) & (rows > horizon + 30) & ~ceiling
    image = np.where(table[..., None], [0.40, 0.25, 0.12], image)
    image += rng.normal(0.0, 0.015, image.shape)
    return (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)


@pytest.fixture(scope="session")
def frame() -> np.ndarray:
    return corridor_frame(0.0, 0.0, 0.0)
