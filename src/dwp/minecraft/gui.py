"""Parts of windows: frames that stretch, parchment, slots and tabs. Everything is drawn at the game's own scale."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from dwp import ramps
from dwp.color import Color, Ramp, rgb
from dwp.fields import Field, chance, noise
from dwp.image import Picture, blank, paste
from dwp.pixel import depth_inside
from dwp.tone import colorize


def stretch(picture: Picture, width: int, height: int, border: int, *, repeat: bool = True) -> Picture:
    """Bring a frame to another size: the corners stay, the sides and the middle repeat (or are pulled)."""
    old_height, old_width = picture.shape[:2]
    if width < 2 * border or height < 2 * border:
        raise ValueError(f"{width}x{height} is too small for a border of {border}")

    def places(new: int, old: int) -> np.ndarray:
        inner_new, inner_old = new - 2 * border, old - 2 * border
        inner = np.arange(inner_new)
        inner = inner % inner_old if repeat else inner * inner_old // max(inner_new, 1)
        return np.concatenate([np.arange(border), border + inner, np.arange(old - border, old)])

    return picture[places(height, old_height)][:, places(width, old_width)]


def bevel(width: int, height: int, tones: Sequence[float], ramp: Ramp, *, sunken: bool = False) -> Picture:
    """A frame of nested lines, one tone each from outside in, lit from the upper left. The middle stays open."""
    y, x = np.mgrid[0:height, 0:width]
    line = np.minimum(np.minimum(x, width - 1 - x), np.minimum(y, height - 1 - y))
    # which side a pixel belongs to; the corners at the lower left and the upper right are split
    lit = np.minimum(x, y) < np.minimum(width - 1 - x, height - 1 - y)
    if sunken:
        lit = ~lit
    shade = np.zeros((height, width))
    for index, tone in enumerate(tones):
        shade = np.where(line == index, tone + np.where(lit, 0.16, -0.16), shade)
    return colorize(np.clip(shade, 0, 0.99), ramp, line < len(tones))


def ornate_frame(
    width: int, height: int, *, ramp: Ramp = ramps.BRONZE, gem: Ramp | None = None, edge: Color = "#17111a"
) -> Picture:
    """A metal frame 6 pixels wide with a groove and round studs in the corners, holding gems when ``gem`` is given."""
    frame = bevel(width, height, [0, 0.62, 0.82, 0.3, 0.55, 0], ramp)
    y, x = np.mgrid[0:height, 0:width]
    line = np.minimum(np.minimum(x, width - 1 - x), np.minimum(y, height - 1 - y))
    frame[(line == 0) | (line == 5)] = (*rgb(edge), 255)
    # a small notch now and then along the groove
    along = np.where(np.minimum(x, width - 1 - x) < np.minimum(y, height - 1 - y), y, x)
    frame[(line == 3) & (along % 8 == 4)] = (*ramp[-2], 255)
    size = 11
    v, u = np.mgrid[0:size, 0:size] - size // 2
    away = np.hypot(u, v)
    tones = np.clip(0.55 - (u + v) * 0.07, 0, 0.99)
    stud = colorize(tones, ramp, away < 5.6)
    stud[(away >= 4.6) & (away < 5.6)] = (*rgb(edge), 255)
    heart = away < 2.7
    if gem is not None:
        stud[heart] = colorize(np.clip(0.55 - (u + v) * 0.16, 0, 0.99), gem)[heart]
        stud[(away >= 2.7) & (away < 3.3)] = (*rgb(edge), 255)
    else:
        stud[heart] = colorize(np.clip(0.5 + (u + v) * 0.1, 0, 0.99), ramp)[heart]
    for left in (-2, width - size + 2):
        for top in (-2, height - size + 2):
            frame = paste(frame, stud, left, top)
    return frame


def parchment(
    width: int,
    height: int,
    *,
    seed: int = 0,
    ramp: Ramp = ramps.PARCHMENT,
    torn: float = 0,
    fibres: float = 0.5,
) -> Picture:
    """Old paper: soft stains, short fibres, darker toward its border. ``torn`` eats so many pixels into the edges."""
    paper = noise(width, height, 22, seed=seed, octaves=3, seamless=False)
    tones = 0.74 + 0.34 * (paper - 0.5)
    y, x = np.mgrid[0:height, 0:width]
    line = np.minimum(np.minimum(x, width - 1 - x), np.minimum(y, height - 1 - y)).astype(float)
    solid = np.ones((height, width), bool)
    if torn > 0:
        solid = line >= _ragged(width, height, torn, seed)
        line = depth_inside(solid) - 1
    tones -= 0.34 * np.exp(-line / 3.2) + 0.12 * np.exp(-line / 14)
    hair = (chance(x // 3, y, seed=seed + 5) < 0.02 * fibres) & (chance(x, y, seed=seed + 6) < 0.8)
    tones -= np.where(hair, 0.13, 0)
    spots = noise(width, height, 9, seed=seed + 9, seamless=False)
    tones -= 0.16 * np.clip((spots - 0.76) / 0.24, 0, 1)
    return colorize(np.clip(tones, 0.02, 0.97), ramp, solid, dither=0.5)


def _ragged(width: int, height: int, deep: float, seed: int) -> Field:
    """How far the edge of torn paper reaches in, by the nearest side."""
    y, x = np.mgrid[0:height, 0:width]
    sides = np.stack([y, height - 1 - y, x, width - 1 - x])
    nearest = sides.argmin(0)
    result = np.zeros((height, width))
    for side in range(4):
        length, place = (width, x) if side < 2 else (height, y)
        bite = noise(length, 1, 7, seed=seed + 20 + side, octaves=3, seamless=False)[0]
        result = np.where(nearest == side, np.round(bite * deep)[place], result)
    return result


def slot(
    width: int = 18, height: int = 18, *, ramp: Ramp = ramps.BRONZE, inside: Color = "#2b2118"
) -> Picture:
    """A sunken place for an item: 18 x 18 around an item of 16 x 16."""
    result = blank(width, height, inside)
    y, x = np.mgrid[0:height, 0:width]
    depth = np.clip(1 - np.minimum(x, y) / 5, 0, 1) * 0.35
    result[..., :3] = (result[..., :3] * (1 - depth[..., None])).astype(np.uint8)
    return paste(result, bevel(width, height, [0.42], ramp, sunken=True))


def tab(
    width: int, height: int, *, active: bool, ramp: Ramp = ramps.PARCHMENT, edge: Color = "#2a1a10"
) -> Picture:
    """A tab that hangs from the lower edge of a window. The active one is lighter and has no line on top."""
    y, x = np.mgrid[0:height, 0:width]
    round_corner = (np.minimum(x, width - 1 - x) + (height - 1 - y)) < 2
    tones = np.full((height, width), 0.74 if active else 0.42)
    tones += 0.1 * (noise(width, height, 8, seed=3, octaves=2, seamless=False) - 0.5)
    tones += (
        np.where(x == 1, 0.12, 0) - np.where(x == width - 2, 0.12, 0) - np.where(y == height - 2, 0.12, 0)
    )
    if not active:
        tones -= np.clip(0.3 - y * 0.08, 0, 1)  # it lies in the window's shadow
    result = colorize(np.clip(tones, 0, 0.99), ramp, ~round_corner)
    border = (x == 0) | (x == width - 1) | (y == height - 1)
    border |= (np.minimum(x, width - 1 - x) + (height - 1 - y)) == 2
    if not active:
        border |= y == 0
    result[border & ~round_corner] = (*rgb(edge), 255)
    return result


def divider(width: int, *, ramp: Ramp = ramps.BRONZE, tones: tuple[float, float] = (0.35, 0.8)) -> Picture:
    """A thin line with a small diamond in the middle, pointed at both ends. 5 pixels high."""
    y, x = np.mgrid[0:5, 0:width]
    from_middle = np.abs(x - (width - 1) / 2)
    line = (y == 2) & (from_middle < width / 2) | (y == 3) & (from_middle < width / 2 - 3)
    diamond = from_middle + np.abs(y - 2) < 3
    shade = np.where(y <= 2, tones[1], tones[0])
    return colorize(shade, ramp, line | diamond)


def window(
    width: int,
    height: int,
    *,
    seed: int = 0,
    paper: Ramp = ramps.PARCHMENT,
    metal: Ramp = ramps.BRONZE,
    gem: Ramp | None = None,
) -> Picture:
    """A window of parchment in an ornate frame."""
    result = blank(width, height)
    result = paste(result, parchment(width - 6, height - 6, seed=seed, ramp=paper), 3, 3)
    return paste(result, ornate_frame(width, height, ramp=metal, gem=gem))
