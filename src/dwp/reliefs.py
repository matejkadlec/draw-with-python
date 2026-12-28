"""Reliefs: shapes painted in tones, brought down to the pixel grid, coloured by a ramp and outlined.

This is how icons are drawn: one relief per material, pasted over each other.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from dwp.color import Color, Ramp
from dwp.image import Picture
from dwp.pixel import depth_inside, outline
from dwp.shape import Canvas
from dwp.tone import colorize, light


def relief(
    width: int,
    height: int,
    draw: Callable[[Canvas], object],
    ramp: Ramp,
    edge: Color | None = None,
    *,
    swell: float = 0,
    angle: float = 135,
    cover: float = 0.45,
    detail: int = 8,
) -> Picture:
    """Let ``draw`` paint shapes in tones on a canvas and turn them into pixels.

    ``edge`` is the colour of the outline. ``swell`` rounds the shape over so many pixels from its border and lights
    it from ``angle`` (135 is the upper left), on top of the tones that were painted. A pixel belongs to the shape
    when at least the share ``cover`` of it is covered.
    """
    canvas = Canvas(width, height, detail=detail)
    draw(canvas)
    tones, covered = canvas.average()
    solid = covered >= cover
    if swell > 0:
        away = np.clip(depth_inside(np.pad(solid, 2)) / swell, 0, 1)
        heights = np.sqrt(1 - (1 - away) ** 2)
        tones = tones + light(heights, angle=angle, strength=0.7, seamless=False)[2:-2, 2:-2]
    picture = colorize(tones, ramp, solid)
    return picture if edge is None else outline(picture, edge)
