"""Work on single pixels: sprites from text, outlines, clean edges, new colours."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from textwrap import dedent

import numpy as np
from numpy.typing import NDArray

from dwp.color import Color, Ramp, rgb, to_oklab
from dwp.image import Picture

Mask = NDArray[np.bool_]


def sprite(rows: Sequence[str] | str, colors: Mapping[str, Color]) -> Picture:
    """A picture from text, one character per pixel. ``.`` and spaces are see-through.

    Rows may come as one text over several lines: the indentation they share is taken off, and empty lines at the
    start and the end. Shorter rows are filled up on the right.
    """
    if isinstance(rows, str):
        lines = [line.rstrip() for line in dedent(rows).splitlines()]
        filled = [index for index, line in enumerate(lines) if line]
        rows = lines[filled[0] : filled[-1] + 1] if filled else []
    if not rows:
        raise ValueError("a sprite needs at least one row")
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


def outline(picture: Picture, color: Color, *, corners: bool = False, inside: bool = False) -> Picture:
    """Draw a line of one pixel around what is there, or on its own border with ``inside``.

    ``corners`` closes the line over the corners too, which makes it look heavier. Half see-through pixels beside the
    line, the soft edge of a picture from a ``Scene``, get its colour beneath them, so that nothing shines through.
    """
    solid = picture[..., 3] > 0
    line = (
        solid & _around(~np.pad(solid, 1), corners)[1:-1, 1:-1]
        if inside
        else _around(solid, corners) & ~solid
    )
    result = picture.copy()
    result[line] = (*rgb(color), 255)
    soft = _around(line, True) & solid & (picture[..., 3] < 255)
    share = picture[soft][:, 3:] / 255
    result[soft, :3] = np.round(picture[soft][:, :3] * share + np.array(rgb(color)) * (1 - share))
    result[soft, 3] = 255
    return result


def depth_inside(mask: Mask) -> NDArray[np.float64]:
    """How far every pixel of the mask is from the nearest pixel outside it, in pixels. Outside it is 0."""
    padded = np.pad(mask, 1)
    border = np.argwhere(~padded & _around(padded, True))  # the padding makes sure that there is one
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


def mirror(half: Picture, *, share_middle: bool = False) -> Picture:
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


def _patches(picture: Picture, seamless: bool) -> NDArray[np.int64]:
    """Number the patches of touching pixels of one colour (up, down, left, right)."""
    height, width = picture.shape[:2]
    colors = picture.astype(np.int64) @ np.array([1 << 24, 1 << 16, 1 << 8, 1])
    label = np.arange(height * width).reshape(height, width)
    links = []
    for axis in (0, 1):
        for step in (-1, 1):
            linked = np.roll(colors, step, axis) == colors
            if not seamless:
                rim: list[slice | int] = [slice(None), slice(None)]
                rim[axis] = 0 if step == 1 else -1
                linked[tuple(rim)] = False
            links.append((step, axis, linked))
    while True:
        before = label
        for step, axis, linked in links:
            label = np.where(linked, np.minimum(label, np.roll(label, step, axis)), label)
        if np.array_equal(label, before):
            return label


def drop_specks(picture: Picture, smallest: int = 2, *, seamless: bool = False) -> Picture:
    """Give patches with fewer pixels than ``smallest`` the closest colour next to them. Fewer specks, calmer picture.

    For a tile say ``seamless=True``: then a patch goes on across the edge, and the edge keeps joining.
    """
    result = picture.copy()
    for _ in range(8):  # small patches beside each other can leave a small one behind
        if not _fill_specks(result, smallest, seamless):
            break
    return result


def _fill_specks(picture: Picture, smallest: int, seamless: bool) -> bool:
    """Fill the small patches of the given picture itself. Says whether it changed."""
    height, width = picture.shape[:2]
    changed = False
    label = _patches(picture, seamless).ravel()
    order = np.argsort(label, kind="stable")
    starts = np.flatnonzero(np.diff(label[order], prepend=-1))
    for places in np.split(order, starts[1:]):
        if len(places) >= smallest or picture[places[0] // width, places[0] % width, 3] == 0:
            continue
        own = {(int(place) // width, int(place) % width) for place in places}
        beside = set()
        for y, x in own:
            for down, across in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                place = (y + down, x + across)
                if seamless:
                    place = (place[0] % height, place[1] % width)
                if 0 <= place[0] < height and 0 <= place[1] < width and place not in own:
                    beside.add(place)
        options = {tuple(picture[place][:3].tolist()) for place in beside if picture[place][3] > 0}
        if options:
            colors = np.array(sorted(options), np.uint8)
            rows, columns = zip(*own, strict=True)
            speck = to_oklab(picture[rows[0], columns[0], :3])
            picture[rows, columns, :3] = colors[((to_oklab(colors) - speck) ** 2).sum(-1).argmin()]
            changed = True
    return changed
