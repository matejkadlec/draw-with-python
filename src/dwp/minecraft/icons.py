"""Item, spell and effect icons: painted grounds, frames, and how an icon looks in its slot.

Items are see-through pictures (16 x 16 in the game). Spells and effects usually fill their slot: a painted ground
first, then reliefs over it with ``dwp.paste``.
"""

from __future__ import annotations

import numpy as np

from dwp import ramps
from dwp.color import Color, Ramp, rgb
from dwp.fields import noise
from dwp.image import Picture, blank, paste
from dwp.tone import colorize


def ground(
    size: int,
    ramp: Ramp,
    *,
    middle: tuple[float, float] | None = None,
    reach: float = 0.75,
    rays: int = 0,
    clouds: float = 0.25,
    bright: float = 0.8,
    seed: int = 0,
) -> Picture:
    """A painted ground: bright behind the subject and dark toward the rim.

    ``middle`` is the brightest place, the picture's middle unless given. ``reach`` is how far the light goes, in
    sizes of the picture. ``rays`` adds so many beams, ``clouds`` some unrest, and ``bright`` limits the lightest
    tone, so that the subject stays the brightest thing.
    """
    y, x = np.mgrid[0:size, 0:size] + 0.5
    middle_x, middle_y = middle or (size / 2, size / 2)
    away = np.hypot(x - middle_x, y - middle_y) / (size * reach)
    tones = np.clip(1 - away, 0, 1) * bright
    if rays:
        # turned a little, so that no pixel lies exactly on the edge of a beam
        beam = np.cos((np.arctan2(y - middle_y, x - middle_x) + 0.013) * rays) > 0
        tones += np.where(beam, 0.07, -0.05) * np.clip(away * 3, 0, 1) * np.clip(1.4 - away, 0, 1)
    tones += clouds * (noise(size, size, size / 4, seed=seed, octaves=2, seamless=False) - 0.5)
    return colorize(np.clip(tones, 0, bright), ramp, dither=0.25)


def framed(icon: Picture, ramp: Ramp = ramps.BRONZE, *, cut_corners: bool = False) -> Picture:
    """The icon in a frame of one pixel, lit from the upper left. The picture grows by 2 pixels each way.

    ``cut_corners`` takes the corners off, which sets one kind of icon apart from another at a glance.
    """
    height, width = icon.shape[:2]
    result = blank(width + 2, height + 2)
    result[0, :-1], result[:-1, 0] = (*ramp[-2], 255), (*ramp[-2], 255)
    result[-1, 1:], result[1:, -1] = (*ramp[1], 255), (*ramp[1], 255)
    result[0, -1] = result[-1, 0] = (*ramp[len(ramp) // 2], 255)
    result = paste(result, icon, 1, 1)
    if cut_corners:
        reach = max(2, (width + 2) // 8)
        y, x = np.mgrid[0 : height + 2, 0 : width + 2]
        from_corner = np.minimum(x, width + 1 - x) + np.minimum(y, height + 1 - y)
        rim = from_corner == reach
        result[rim] = (*ramp[len(ramp) // 2], 255)
        result[from_corner < reach] = 0
    return result


def in_slot(icon: Picture, *, slot: Picture | None = None, count: str | int = "") -> Picture:
    """How an item looks in an inventory slot, for judging it: 16 x 16 in a slot of 18 x 18."""
    from dwp.minecraft.gui import slot as make_slot

    height, width = icon.shape[:2]
    result = make_slot(width + 2, height + 2) if slot is None else slot
    result = paste(result, icon, (result.shape[1] - width) // 2, (result.shape[0] - height) // 2)
    if str(count):
        digits = number(count)
        x, y = result.shape[1] - digits.shape[1] - 1, result.shape[0] - digits.shape[0] - 1
        result = paste(result, digits, x, y)
    return result


_DIGITS = {
    "0": "### #.# #.# #.# ###",
    "1": ".#. ##. .#. .#. ###",
    "2": "### ..# ### #.. ###",
    "3": "### ..# .## ..# ###",
    "4": "#.# #.# ### ..# ..#",
    "5": "### #.. ### ..# ###",
    "6": "### #.. ### #.# ###",
    "7": "### ..# .#. .#. .#.",
    "8": "### #.# ### #.# ###",
    "9": "### #.# ### ..# ###",
}


def number(text: str | int, *, color: Color = "#ffffff", shadow: Color | None = "#2a2a2a") -> Picture:
    """A small number of digits 3 x 5 pixels large, such as a count or a rank."""
    text = str(text)
    unknown = set(text) - set(_DIGITS)
    if unknown:
        raise ValueError(f"only digits can be drawn, not {''.join(sorted(unknown))!r}")
    result = blank(len(text) * 4, 6)
    for index, digit in enumerate(text):
        shape = np.array([[pixel == "#" for pixel in row] for row in _DIGITS[digit].split()])
        for tint, shift in ((shadow, 1), (color, 0)):
            if tint is not None:
                mark = np.zeros((*shape.shape, 4), np.uint8)
                mark[shape] = (*rgb(tint), 255)
                result = paste(result, mark, index * 4 + shift, shift)
    return result
