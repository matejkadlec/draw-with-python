"""Checks for what the eye misses: the size, half see-through pixels, colours outside the palette, seams."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from dwp.color import Palette, Ramp, read_palette, to_hex
from dwp.image import Picture

MOST_SEAM = 1.8
"""A stronger step than this counts as a seam. Lower finds more, but takes joints between bricks for seams."""


def seam(picture: Picture) -> float:
    """How much stronger the step across the edge of a tile is than the strongest step inside it.

    Far above 1, the edge shows as a line on a wall. It finds hard edges, not soft ones: a wall on a sheet shows more.
    A tile with one frame around it, or one brick, has such a line on purpose.
    """
    values = picture[..., :3].astype(float)
    worst = 0.0
    for field in (values, values.transpose(1, 0, 2)):
        if field.shape[1] < 3:
            continue
        steps = np.abs(np.roll(field, -1, 1) - field).max(-1).mean(0)
        # the 4 keeps nearly plain tiles from being judged by a difference nobody sees
        worst = max(worst, float((steps[-1] + 4) / (steps[:-1].max() + 4)))
    return worst


def check(
    picture: Picture,
    size: int | tuple[int, int] | None = None,
    *,
    palette: Palette | Ramp | str | Path | None = None,
    most_colors: int | None = None,
    tile: bool = False,
    allow_black: bool = False,
) -> list[str]:
    """What is wrong with a picture, in plain words. An empty list means that nothing was found.

    ``size`` is one number for a square or (width, height). ``palette`` is a palette, a ramp or a ``.gpl`` file.
    ``tile`` also asks for a picture without see-through pixels whose edges join.
    """
    problems = []
    height, width = picture.shape[:2]
    if size is not None:
        wanted = (size, size) if isinstance(size, int) else tuple(size)
        if (width, height) != wanted:
            problems.append(f"it is {width}x{height}, not {wanted[0]}x{wanted[1]}")
    alpha = picture[..., 3]
    half = int(((alpha > 0) & (alpha < 255)).sum())
    if half:
        problems.append(f"{half} pixels are half see-through")
    if not alpha.any():
        problems.append("it is empty")
        return problems
    colors = np.unique(picture[alpha > 0][:, :3], axis=0)
    if palette is not None:
        allowed = _allowed(palette)
        strange = [color for color in colors.tolist() if tuple(color) not in allowed]
        if strange:
            some = ", ".join(to_hex(color) for color in strange[:5]) + (", ..." if len(strange) > 5 else "")
            problems.append(f"{len(strange)} colours are not in the palette: {some}")
    if most_colors is not None and len(colors) > most_colors:
        problems.append(f"it has {len(colors)} colours, more than {most_colors}")
    if not allow_black and (colors.max(1) < 8).any():
        problems.append("it has pure black, which looks like a hole; take a very dark colour")
    if tile:
        if (alpha < 255).any():
            problems.append("a tile has no see-through pixels, this one has")
        elif (strength := seam(picture)) > MOST_SEAM:
            problems.append(
                f"its edges may not join: the step across them is {strength:.1f} times the strongest one "
                "inside, so look at it as a wall"
            )
    return problems


def _allowed(palette: Palette | Ramp | str | Path | Sequence[Sequence[int]]) -> set[tuple[int, ...]]:
    if isinstance(palette, (str, Path)):
        palette = read_palette(palette)
    colors = palette.colors if isinstance(palette, Palette) else np.asarray(palette)
    return {tuple(color) for color in colors.tolist()}
