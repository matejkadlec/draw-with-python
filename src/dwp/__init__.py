"""Draw pixel art in code. Pictures are numpy arrays: RGBA, ``uint8``, height x width x 4."""

from importlib.metadata import version

from dwp import ramps
from dwp.color import (
    Palette,
    dither_pattern,
    find_palette,
    from_oklab,
    ramp,
    read_palette,
    reduce_colors,
    rgb,
    snap,
    to_hex,
    to_oklab,
)
from dwp.compare import changed, same
from dwp.image import Picture, blank, crop, load, paste, save, scale, shrink, tile, trim
from dwp.noise import Cells, cells, chance, grain, noise, noise_at
from dwp.tone import colorize, hollows, light, spread

__version__ = version("draw-with-python")

__all__ = [
    "Cells",
    "Palette",
    "Picture",
    "blank",
    "cells",
    "chance",
    "changed",
    "colorize",
    "crop",
    "dither_pattern",
    "find_palette",
    "from_oklab",
    "grain",
    "hollows",
    "light",
    "load",
    "noise",
    "noise_at",
    "paste",
    "ramp",
    "ramps",
    "read_palette",
    "reduce_colors",
    "rgb",
    "same",
    "save",
    "scale",
    "shrink",
    "snap",
    "spread",
    "tile",
    "to_hex",
    "to_oklab",
    "trim",
]
