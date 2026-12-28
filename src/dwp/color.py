"""Colours: ramps from dark to light, palettes, and matching in OKLab.

OKLab is a colour space in which equal steps look about equal. Ramps are built in it and colours are matched in it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

Color = str | Sequence[int]
"""A colour as ``"#8dcfec"`` or as three numbers from 0 to 255."""

Ramp = NDArray[np.uint8]
"""Colours from dark to light, one row each: the shape is (steps, 3)."""


def rgb(color: Color) -> tuple[int, int, int]:
    """Read a colour as three numbers from 0 to 255."""
    if isinstance(color, str):
        digits = color.removeprefix("#")
        if not re.fullmatch("[0-9a-fA-F]{6}", digits):
            raise ValueError(f"{color!r} is not a colour like '#8dcfec'")
        return int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16)
    red, green, blue = (int(part) for part in color)
    if not all(0 <= part <= 255 for part in (red, green, blue)):
        raise ValueError(f"{tuple(color)} is not a colour: its numbers go from 0 to 255")
    return red, green, blue


def to_hex(color: Color) -> str:
    """Write a colour as ``"#8dcfec"``."""
    return "#{:02x}{:02x}{:02x}".format(*rgb(color))


_TO_CONES = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_TO_LAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
_FROM_CONES = np.linalg.inv(_TO_CONES)
_FROM_LAB = np.linalg.inv(_TO_LAB)


def to_oklab(colors: ArrayLike) -> NDArray[np.float64]:
    """Turn RGB (0 to 255, last axis) into OKLab: lightness 0 to 1, green to red, blue to yellow."""
    values = np.asarray(colors, float)[..., :3] / 255
    linear = np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)
    return np.cbrt(linear @ _TO_CONES.T) @ _TO_LAB.T


def from_oklab(lab: ArrayLike) -> NDArray[np.uint8]:
    """Turn OKLab back into RGB (0 to 255). Colours a screen cannot show are clipped."""
    linear = np.clip((np.asarray(lab, float) @ _FROM_LAB.T) ** 3 @ _FROM_CONES.T, 0, 1)
    values = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.round(values * 255).astype(np.uint8)


def ramp(*colors: Color, steps: int | None = None, hue_shift: float = 0) -> Ramp:
    """Colours from dark to light.

    With only colours given, those are the ramp. With ``steps``, that many colours are spread evenly between them.
    ``hue_shift`` turns the hue of the shadows by so many degrees and that of the lights the other way, which makes
    a ramp of one hue livelier.
    """
    given = np.array([rgb(color) for color in colors], np.uint8)
    if steps is None and hue_shift == 0:
        return given
    steps = steps or len(given)
    lab = to_oklab(given)
    spots = np.linspace(0, len(given) - 1, steps)
    spread = np.stack([np.interp(spots, np.arange(len(given)), lab[:, i]) for i in range(3)], -1)
    turn = np.radians(hue_shift) * np.linspace(1, -1, steps)
    green_red, blue_yellow = spread[:, 1].copy(), spread[:, 2].copy()
    spread[:, 1] = green_red * np.cos(turn) - blue_yellow * np.sin(turn)
    spread[:, 2] = green_red * np.sin(turn) + blue_yellow * np.cos(turn)
    return from_oklab(spread)


@dataclass(frozen=True)
class Palette:
    """The colours a project allows itself."""

    colors: Ramp
    names: tuple[str, ...] = ()


def read_palette(path: str | Path) -> Palette:
    """Read a GIMP palette (``.gpl``), which Aseprite and LibreSprite write too."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    if not lines or lines[0].strip() != "GIMP Palette":
        raise ValueError(f"{path} is not a GIMP palette")
    # Aseprite adds a fourth number, the alpha, and says so in the head
    numbers = 4 if any(line.strip() == "Channels: RGBA" for line in lines) else 3
    colors, names = [], []
    for line in lines[1:]:
        parts = line.split(maxsplit=numbers)
        if len(parts) >= numbers and all(part.isdigit() for part in parts[:numbers]):
            colors.append(rgb([int(part) for part in parts[:3]]))
            names.append(parts[numbers].strip() if len(parts) > numbers else "")
    if not colors:
        raise ValueError(f"{path} holds no colours")
    return Palette(np.array(colors, np.uint8), tuple(names))


def _colors_of(palette: Palette | Ramp) -> Ramp:
    return palette.colors if isinstance(palette, Palette) else palette


def snap(picture: NDArray[np.uint8], palette: Palette | Ramp) -> NDArray[np.uint8]:
    """Give every pixel the palette's closest colour. Alpha stays."""
    allowed = _colors_of(palette)
    result = picture.copy()
    unique, where = np.unique(picture[..., :3].reshape(-1, 3), axis=0, return_inverse=True)
    distance = ((to_oklab(unique)[:, None] - to_oklab(allowed)[None]) ** 2).sum(-1)
    result[..., :3] = allowed[distance.argmin(1)][where.reshape(-1)].reshape(*picture.shape[:2], 3)
    return result


def find_palette(picture: NDArray[np.uint8], count: int, *, seed: int = 0) -> Ramp:
    """The ``count`` colours that stand for the picture best, from dark to light."""
    seen, amount = np.unique(picture[picture[..., 3] > 0][:, :3], axis=0, return_counts=True)
    if len(seen) <= count:
        return seen[np.argsort(to_oklab(seen)[:, 0], kind="stable")]
    lab, weight = to_oklab(seen), amount.astype(float)
    random = np.random.default_rng(int(seed) % 2**32)
    centers = lab[[int(random.choice(len(lab), p=weight / weight.sum()))]]
    nearest = ((lab - centers[0]) ** 2).sum(-1)
    while len(centers) < count:  # start far apart: a colour is the likelier the worse it is covered so far
        chance = weight * nearest
        pick = int(random.choice(len(lab), p=chance / chance.sum()))
        centers = np.concatenate([centers, lab[[pick]]])
        nearest = np.minimum(nearest, ((lab - lab[pick]) ** 2).sum(-1))
    for _ in range(20):
        group = _nearest(lab, centers)
        total = np.bincount(group, weight, count)
        sums = np.stack([np.bincount(group, weight * lab[:, i], count) for i in range(3)], -1)
        moved = np.where(total[:, None] > 0, sums / np.maximum(total, 1e-9)[:, None], centers)
        if np.allclose(moved, centers, atol=1e-5):
            break
        centers = moved
    return from_oklab(centers[np.argsort(centers[:, 0], kind="stable")])


def _nearest(points: NDArray[np.float64], centers: NDArray[np.float64]) -> NDArray[np.intp]:
    # |p - c|^2 without the part that is the same for every centre
    return (points @ centers.T * -2 + (centers**2).sum(1)).argmin(1)


def reduce_colors(picture: NDArray[np.uint8], count: int, *, seed: int = 0) -> NDArray[np.uint8]:
    """Redraw the picture with its ``count`` best colours."""
    if not picture[..., 3].any():
        return picture.copy()
    return snap(picture, find_palette(picture, count, seed=seed))


_DITHER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 - 15 / 32


def dither_pattern(width: int, height: int) -> NDArray[np.float64]:
    """A regular 4 x 4 pattern of small steps around 0 (-0.47 to 0.47), to be added to tones before colouring."""
    return np.tile(_DITHER, (height // 4 + 1, width // 4 + 1))[:height, :width]
