"""Draw pixel art in code. Pictures are numpy arrays: RGBA, ``uint8``, height x width x 4."""

from importlib.metadata import version as _version

from dwp import letters, ramps
from dwp.checks import check, seam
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
from dwp.fields import Cells, cells, chance, grain, noise, noise_at
from dwp.image import Picture, blank, crop, load, paste, save, scale, shrink, tile, trim
from dwp.pixel import depth_inside, drop_specks, flip, mirror, outline, recolor, sprite
from dwp.reliefs import relief
from dwp.scene import Quads, Scene, extrude, join_quads
from dwp.shape import Along, Around, Canvas, arc, bezier, smooth
from dwp.sheets import before_after, label, sheet
from dwp.tone import colorize, hollows, light, spread

__version__ = _version("draw-with-python")

__all__ = [
    "Along",
    "Around",
    "Canvas",
    "Cells",
    "Palette",
    "Picture",
    "Quads",
    "Scene",
    "arc",
    "before_after",
    "bezier",
    "blank",
    "cells",
    "chance",
    "changed",
    "check",
    "colorize",
    "crop",
    "depth_inside",
    "dither_pattern",
    "drop_specks",
    "extrude",
    "find_palette",
    "flip",
    "from_oklab",
    "grain",
    "hollows",
    "join_quads",
    "label",
    "letters",
    "light",
    "load",
    "mirror",
    "noise",
    "noise_at",
    "outline",
    "paste",
    "ramp",
    "ramps",
    "read_palette",
    "recolor",
    "reduce_colors",
    "relief",
    "rgb",
    "same",
    "save",
    "scale",
    "seam",
    "sheet",
    "shrink",
    "smooth",
    "snap",
    "spread",
    "sprite",
    "tile",
    "to_hex",
    "to_oklab",
    "trim",
]
