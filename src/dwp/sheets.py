"""Review sheets: a picture large and at its real size, on dark and light ground. Look at one before you go on."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image as PillowImage
from PIL import ImageDraw, ImageFont

from dwp.color import Color, rgb
from dwp.compare import changed
from dwp.image import Picture, blank, paste, save, scale, tile

DARK, LIGHT, SHEET, TEXT = "#2c2f3a", "#dcd8d0", "#1b1c22", "#ffd100"
GAP = 10


def label(text: str, *, size: int = 16, color: Color = TEXT) -> Picture:
    """A line of text as a picture, for sheets. Accents are left out, since the font does not know them all."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode() or "?"
    font = ImageFont.load_default(size)
    left, _, right, _ = font.getbbox(text)
    _, _, _, height = font.getbbox("Ag")  # the same for every text, so labels line up
    image = PillowImage.new("RGBA", (int(right - left) + 2, int(height) + 1), (*rgb(color), 0))
    ImageDraw.Draw(image).text((1 - left, 0), text, font=font, fill=(*rgb(color), 255))
    return np.array(image)


def _panel(width: int, height: int, *pictures: Picture, color: str) -> Picture:
    """The pictures next to each other in the middle of a ground."""
    panel = blank(width, height, color)
    x = (width - sum(p.shape[1] for p in pictures) - GAP * (len(pictures) - 1)) // 2
    for picture in pictures:
        panel = paste(panel, picture, x, (height - picture.shape[0]) // 2)
        x += picture.shape[1] + GAP
    return panel


def _beside(*pictures: Picture, down: bool = False, gap: int = GAP) -> Picture:
    axis = 0 if down else 1
    across = max(p.shape[1 - axis] for p in pictures)
    along = sum(p.shape[axis] for p in pictures) + gap * (len(pictures) - 1)
    result = blank(across, along, SHEET) if down else blank(along, across, SHEET)
    place = 0
    for picture in pictures:
        result = paste(result, picture, 0 if down else place, place if down else 0)
        place += picture.shape[axis] + gap
    return result


def _is_tile(picture: Picture) -> bool:
    return bool((picture[..., 3] == 255).all())


def _card(picture: Picture, name: str, tiled: bool, large: int) -> Picture:
    height, width = picture.shape[:2]
    factor = max(1, large // max(height, width))
    big = scale(picture, factor)
    side = max(large, big.shape[1]) + 2 * GAP
    tall = big.shape[0] + 2 * GAP
    parts = [_panel(side, tall, big, color=DARK)]
    if tiled:
        # as a wall in the game: one block about 48 pixels wide
        step = max(1, 48 // width)
        wall = tile(picture, -(-side // step), -(-(large * 2 // 3) // step))
        parts.append(paste(blank(side, large * 2 // 3), scale(wall, step)))
    small = [picture, scale(picture, 2)] if max(height, width) * 3 + 3 * GAP <= side else [picture]
    low = max(p.shape[0] for p in small) + 2 * GAP
    parts += [_panel(side, low, *small, color=color) for color in (DARK, LIGHT)]
    card = _beside(*parts, down=True, gap=0)
    return _beside(label(f"{name}  {width}x{height}"), card, down=True, gap=6)


def sheet(
    pictures: Sequence[Picture] | Picture,
    path: str | Path | None = None,
    names: Sequence[str] | None = None,
    *,
    tiled: Sequence[bool] | bool | None = None,
    large: int = 240,
    columns: int = 6,
) -> Picture:
    """A sheet with every picture enlarged, as a wall when it is a tile, and at one and two times its real size.

    A picture without see-through pixels counts as a tile unless ``tiled`` says otherwise, for all of them or one by
    one. ``large`` is about how wide the enlarged picture gets. With ``path`` the sheet is saved too.
    """
    if isinstance(pictures, np.ndarray) and pictures.ndim == 3:
        pictures = [pictures]
    if len(pictures) == 0:
        raise ValueError("a sheet needs at least one picture")
    if isinstance(names, str):
        names = [names]
    names = names or [f"{index + 1}" for index in range(len(pictures))]
    if tiled is None:
        tiled = [_is_tile(picture) for picture in pictures]
    elif isinstance(tiled, bool):
        tiled = [tiled] * len(pictures)
    for what, given in (("names", names), ("tiled", tiled)):
        if len(given) != len(pictures):
            raise ValueError(f"{what} has {len(given)} entries for {len(pictures)} pictures")
    cards = [
        _card(picture, name, wall, large) for picture, name, wall in zip(pictures, names, tiled, strict=True)
    ]
    rows = [_beside(*cards[start : start + columns]) for start in range(0, len(cards), columns)]
    inner = _beside(*rows, down=True, gap=2 * GAP)
    result = paste(blank(inner.shape[1] + 2 * GAP, inner.shape[0] + 2 * GAP, SHEET), inner, GAP, GAP)
    if path is not None:
        save(result, path)
    return result


def before_after(
    before: Picture, after: Picture, path: str | Path | None = None, *, large: int = 240
) -> Picture:
    """A sheet with both versions and, when they are of one size, the pixels that changed."""
    pictures, names = [before, after], ["before", "after"]
    if before.shape == after.shape:
        marks = after.copy()
        marks[..., :3] = marks[..., :3] // 4
        marks[..., 3] = 255
        marks[changed(before, after)] = (255, 0, 90, 255)
        pictures.append(marks)
        names.append("changed")
    tiled = [_is_tile(before), _is_tile(after), False][: len(pictures)]
    return sheet(pictures, path, names, tiled=tiled, large=large)
