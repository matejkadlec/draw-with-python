"""Work on single pixels: sprites from text, outlines, clean edges, new colours."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from dwp.color import Color, Ramp, rgb, to_oklab
from dwp.image import Picture

Mask = NDArray[np.bool_]


def sprite(rows: Sequence[str] | str, colors: Mapping[str, Color]) -> Picture:
    """A picture from text, one character per pixel. ``.`` and spaces are see-through.

    Rows may come as one text over several lines; shorter rows are filled up on the right.
    """
    if isinstance(rows, str):
        lines = [line.strip() for line in rows.strip("\n").splitlines()]
        rows = [line for line in lines if line]
    picture = np.zeros((len(rows), max(len(row) for row in rows), 4), np.uint8)
    for y, row in enumerate(rows):
        for x, character in enumerate(row):
            if character in ". ":
                continue
            if character not in colors:
                raise ValueError(f"row {y + 1} uses {character!r}, which has no colour")
            picture[y, x] = (*rgb(colors[character]), 255)
    return picture


def _around(mask: Mask, corners: bool) -> Mask:
    """The pixels that touch the mask, with those in it."""
    padded = np.pad(mask, 1)
    grown = padded.copy()
    for axis in (0, 1):
        for step in (-1, 1):
            grown |= np.roll(padded, step, axis)
    if corners:
        for down in (-1, 1):
            for across in (-1, 1):
                grown |= np.roll(padded, (down, across), (0, 1))
    return grown[1:-1, 1:-1]


def outline(picture: Picture, color: Color, corners: bool = False, inside: bool = False) -> Picture:
    """Draw a line of one pixel around what is there, or on its own border with ``inside``.

    ``corners`` closes the line over the corners too, which makes it look heavier.
    """
    solid = picture[..., 3] > 0
    line = (
        solid & _around(~np.pad(solid, 1), corners)[1:-1, 1:-1]
        if inside
        else _around(solid, corners) & ~solid
    )
    result = picture.copy()
    result[line] = (*rgb(color), 255)
    return result


def depth_inside(mask: Mask) -> NDArray[np.float64]:
    """How far every pixel of the mask is from the nearest pixel outside it, in pixels. Outside it is 0."""
    padded = np.pad(mask, 1)
    border = np.argwhere(~padded & _around(padded, True))
    inside = np.argwhere(padded)
    result = np.zeros(padded.shape)
    for start in range(0, len(inside), 2048):
        part = inside[start : start + 2048]
        distance = ((part[:, None] - border[None]) ** 2).sum(-1).min(1)
        result[part[:, 0], part[:, 1]] = np.sqrt(distance)
    return result[1:-1, 1:-1]


def flip(picture: Picture) -> Picture:
    """Mirror left and right."""
    return picture[:, ::-1].copy()


def mirror(half: Picture, share_middle: bool = False) -> Picture:
    """Add the mirrored half on the right. With ``share_middle`` the last column stays single."""
    other = half[:, ::-1]
    return np.concatenate([half, other[:, 1:] if share_middle else other], 1)


def recolor(picture: Picture, before: Ramp, after: Ramp) -> Picture:
    """Exchange the colours of one ramp for those of another, by their place from dark to light.

    Only pixels with exactly a colour of ``before`` change.
    """
    result = picture.copy()
    for index, color in enumerate(before):
        place = index / max(len(before) - 1, 1) * (len(after) - 1)
        result[(picture[..., :3] == color).all(-1) & (picture[..., 3] > 0), :3] = after[round(place)]
    return result


def _patches(picture: Picture) -> NDArray[np.int64]:
    """Number the patches of touching pixels of one colour (up, down, left, right)."""
    height, width = picture.shape[:2]
    colors = picture.astype(np.int64) @ np.array([1 << 24, 1 << 16, 1 << 8, 1])
    label = np.arange(height * width).reshape(height, width)
    while True:
        before = label
        for axis in (0, 1):
            for back in (False, True):
                view = [slice(None), slice(None)]
                other = [slice(None), slice(None)]
                view[axis], other[axis] = (
                    (slice(1, None), slice(None, -1)) if back else (slice(None, -1), slice(1, None))
                )
                here, there = tuple(view), tuple(other)
                lower = np.minimum(label[here], label[there])
                label = label.copy()
                label[here] = np.where(colors[here] == colors[there], lower, label[here])
        if np.array_equal(label, before):
            return label


def drop_specks(picture: Picture, smallest: int = 2) -> Picture:
    """Give patches with fewer pixels than ``smallest`` the closest colour next to them. Fewer specks, calmer picture."""
    result = picture.copy()
    label = _patches(picture)
    numbers, sizes = np.unique(label, return_counts=True)
    for number in numbers[sizes < smallest]:
        patch = label == number
        if result[patch][0, 3] == 0:
            continue
        beside = _around(patch, False) & ~patch & (result[..., 3] > 0)
        if beside.any():
            options = np.unique(result[beside], axis=0)
            own = to_oklab(result[patch][0, :3])
            result[patch] = options[((to_oklab(options) - own) ** 2).sum(-1).argmin()]
    return result
