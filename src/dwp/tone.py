"""Tones: paint in numbers from 0 (dark) to 1 (light) first, then give them the colours of a ramp.

Working in tones is what keeps a picture inside a few colours and makes its light easy to steer.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from dwp.color import Ramp, dither_pattern
from dwp.fields import Field


def colorize(
    tones: Field, ramp: Ramp, where: NDArray[np.bool_] | None = None, *, dither: float = 0
) -> NDArray[np.uint8]:
    """Give every tone its colour: 0 the ramp's darkest, 1 its lightest.

    ``where`` keeps the rest see-through. ``dither`` mixes neighbouring colours in a regular pattern: 1 fully,
    0.3 a little.
    """
    height, width = tones.shape
    place = np.clip(tones, 0, 1) * len(ramp) + dither_pattern(width, height) * dither
    picture = np.zeros((height, width, 4), np.uint8)
    picture[..., :3] = ramp[np.clip(np.floor(place), 0, len(ramp) - 1).astype(int)]
    picture[..., 3] = 255 if where is None else np.where(where, 255, 0)
    return picture


def spread(tones: Field, low: float = 0, high: float = 1) -> Field:
    """Stretch tones so that the darkest becomes ``low`` and the lightest ``high``."""
    darkest, lightest = float(tones.min()), float(tones.max())
    if lightest - darkest < 1e-9:
        return np.full_like(tones, (low + high) / 2)
    return low + (tones - darkest) / (lightest - darkest) * (high - low)


def _neighbour(field: Field, x: int, y: int, seamless: bool) -> Field:
    """The value (x, y) further, for every pixel."""
    if seamless:
        return np.roll(field, (-y, -x), (0, 1))
    height, width = field.shape
    rows = np.clip(np.arange(height) + y, 0, height - 1)
    columns = np.clip(np.arange(width) + x, 0, width - 1)
    return field[rows][:, columns]


def light(
    heights: Field, *, angle: float = 135, strength: float = 1, reach: int = 1, seamless: bool = True
) -> Field:
    """How much light falls on a relief: 0 on flat ground, above 0 on slopes that face the light, below on others.

    ``angle`` says where the light comes from: 0 right, 90 above, 135 the upper left. Add the result to your tones.
    """
    slope_x = (_neighbour(heights, reach, 0, seamless) - _neighbour(heights, -reach, 0, seamless)) / 2
    slope_y = (_neighbour(heights, 0, reach, seamless) - _neighbour(heights, 0, -reach, seamless)) / 2
    direction = np.radians(angle)
    return (-slope_x * np.cos(direction) + slope_y * np.sin(direction)) * strength


def hollows(heights: Field, *, reach: int = 2, seamless: bool = True) -> Field:
    """How deep a pixel lies below its surroundings: 0 on the open, up to 1 in a deep gap. Darken tones with it."""
    total = np.zeros_like(heights)
    count = 0
    for y in range(-reach, reach + 1):
        for x in range(-reach, reach + 1):
            if (x, y) != (0, 0) and x * x + y * y <= reach * reach + 1:
                total += np.maximum(_neighbour(heights, x, y, seamless) - heights, 0)
                count += 1
    return np.clip(total / count, 0, 1)
