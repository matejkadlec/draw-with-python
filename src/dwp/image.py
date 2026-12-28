"""Pictures: making, combining, cutting, scaling, saving and loading them.

A picture is a numpy array of ``uint8`` with the shape (height, width, 4): red, green, blue, alpha. Positions are
``x`` from the left and ``y`` from the top. Every function returns a new picture and leaves its input as it was.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image as PillowImage

from dwp.color import Color, rgb

Picture = NDArray[np.uint8]


def blank(width: int, height: int, color: Color | None = None) -> Picture:
    """An empty, see-through picture, or one filled with ``color``."""
    picture = np.zeros((height, width, 4), np.uint8)
    if color is not None:
        picture[...] = (*rgb(color), 255)
    return picture


def paste(base: Picture, top: Picture, x: int = 0, y: int = 0) -> Picture:
    """Lay ``top`` over ``base`` with its upper left corner at (x, y). What sticks out is cut off."""
    result = base.copy()
    left, upper = max(0, x), max(0, y)
    right, lower = min(base.shape[1], x + top.shape[1]), min(base.shape[0], y + top.shape[0])
    if right <= left or lower <= upper:
        return result
    source = top[upper - y : lower - y, left - x : right - x].astype(float)
    target = result[upper:lower, left:right].astype(float)
    over = source[..., 3:] / 255
    under = target[..., 3:] / 255 * (1 - over)
    alpha = over + under
    mixed = (source[..., :3] * over + target[..., :3] * under) / np.maximum(alpha, 1e-9)
    result[upper:lower, left:right, :3] = np.round(mixed)
    result[upper:lower, left:right, 3] = np.round(alpha[..., 0] * 255)
    return result


def tile(picture: Picture, width: int, height: int, x: int = 0, y: int = 0) -> Picture:
    """Fill ``width`` x ``height`` with copies of ``picture``, shifted by (x, y)."""
    rows = (np.arange(height) - y) % picture.shape[0]
    columns = (np.arange(width) - x) % picture.shape[1]
    return picture[rows][:, columns]


def crop(picture: Picture, x: int, y: int, width: int, height: int) -> Picture:
    """Cut out a rectangle. Parts outside the picture come out see-through."""
    return paste(blank(width, height), picture, -x, -y)


def trim(picture: Picture) -> Picture:
    """Cut off the see-through border."""
    rows, columns = np.nonzero(picture[..., 3])
    if len(rows) == 0:
        return picture.copy()
    return picture[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1].copy()


def scale(picture: Picture, factor: int) -> Picture:
    """Enlarge by a whole number, every pixel becoming a sharp square."""
    return np.repeat(np.repeat(picture, factor, 0), factor, 1)


def shrink(picture: Picture, width: int, height: int) -> Picture:
    """Make a large picture smaller by averaging. See-through pixels don't bleed their colour into the edges."""
    alpha = picture[..., 3:].astype(np.float32) / 255
    layers = np.concatenate([picture[..., :3] * alpha, alpha * 255], -1)
    small = np.stack(
        [
            np.asarray(
                PillowImage.fromarray(layers[..., i]).resize((width, height), PillowImage.Resampling.BOX)
            )
            for i in range(4)
        ],
        -1,
    )
    colors = small[..., :3] * 255 / np.maximum(small[..., 3:], 1e-6)
    return np.clip(np.round(np.concatenate([colors, small[..., 3:]], -1)), 0, 255).astype(np.uint8)


def save(picture: Picture, path: str | Path) -> Path:
    """Write a PNG, making its folder when needed. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    PillowImage.fromarray(picture).save(path)
    return path


def load(path: str | Path) -> Picture:
    """Read a picture file."""
    with PillowImage.open(path) as file:
        return np.array(file.convert("RGBA"))
