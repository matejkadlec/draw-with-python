"""Our own block letters, for titles and logos: heavy strokes on the pixel grid, at any size and weight."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from dwp.color import Ramp
from dwp.fields import noise
from dwp.image import Picture
from dwp.tone import colorize

Mask = NDArray[np.bool_]

# Every letter: its width for a height of 1, and its strokes. Places go from 0 to 1, from the upper left.
#   h y a b    a level stroke at y, from a to b
#   v x a b    an upright stroke at x, from a to b
#   u x a b    the same, but it leaves a gap above a dot at the bottom
#   s x y x y  a slanted stroke
#   t x a b l  a short end at x that grows from the stroke at a toward the one at b, over the share l of the gap
#   c x y      a corner cut off, there from outside; between top and bottom a notch where two bowls meet
#   e x y      a corner cut off below the stroke that ends a bowl at y
_LETTERS: dict[str, tuple[float, str]] = {
    "A": (0.85, "h0 0 1; v0 0 1; v1 0 1; h.58 0 1; c0 0; c1 0"),
    "B": (0.82, "v0 0 1; v1 0 1; h0 0 1; h.5 0 1; h1 0 1; c1 0; c1 1; c1 .5"),
    "C": (0.8, "h0 0 1; v0 0 1; h1 0 1; t1 0 1 .22; t1 1 0 .22; c0 0; c1 0; c0 1; c1 1"),
    "D": (0.85, "v0 0 1; h0 0 1; v1 0 1; h1 0 1; c1 0; c1 1"),
    "E": (0.75, "v0 0 1; h0 0 1; h.5 0 .85; h1 0 1"),
    "F": (0.72, "v0 0 1; h0 0 1; h.5 0 .85"),
    "G": (0.85, "h0 0 1; v0 0 1; h1 0 1; v1 .52 1; h.52 .6 1; t1 0 .52 .35; c0 0; c1 0; c0 1; c1 1"),
    "H": (0.85, "v0 0 1; v1 0 1; h.5 0 1"),
    "I": (0.0, "v0 0 1"),
    "J": (0.75, "v1 0 1; h1 0 1; v0 .7 1; c0 1; c1 1"),
    "K": (0.85, "v0 0 1; s1 0 .3 .5; s.3 .5 1 1; h.5 0 .3"),
    "L": (0.72, "v0 0 1; h1 0 1"),
    "M": (1.1, "v0 0 1; v1 0 1; s0 0 .5 .62; s1 0 .5 .62"),
    "N": (0.92, "v0 0 1; v1 0 1; s0 0 1 1"),
    "O": (0.88, "h0 0 1; v0 0 1; v1 0 1; h1 0 1; c0 0; c1 0; c0 1; c1 1"),
    "P": (0.8, "v0 0 1; h0 0 1; v1 0 .56; h.56 0 1; c1 0; e1 .56"),
    "Q": (0.92, "h0 0 1; v0 0 1; v1 0 1; h1 0 1; s.6 .66 1 1; c0 0; c1 0; c0 1"),
    "R": (0.85, "v0 0 1; h0 0 1; v1 0 .54; h.54 0 1; s.45 .54 1 1; c1 0; c1 .54"),
    "S": (
        0.8,
        "h0 0 1; v0 0 .5; h.5 0 1; v1 .5 1; h1 0 1; t1 0 .5 .35; t0 1 .5 .35; c0 0; c1 0; c0 1; c1 1; c0 .5; c1 .5",
    ),
    "T": (0.82, "h0 0 1; v.5 0 1"),
    "U": (0.85, "v0 0 1; v1 0 1; h1 0 1; c0 1; c1 1"),
    "V": (0.95, "s0 0 .5 1; s1 0 .5 1"),
    "W": (1.2, "v0 0 1; v1 0 1; s0 1 .5 .42; s1 1 .5 .42"),
    "X": (0.9, "s0 0 1 1; s1 0 0 1"),
    "Y": (0.9, "s0 0 .5 .55; s1 0 .5 .55; v.5 .5 1"),
    "Z": (0.82, "h0 0 1; h1 0 1; s1 0 0 1"),
    "0": (0.78, "h0 0 1; v0 0 1; v1 0 1; h1 0 1; c0 0; c1 0; c0 1; c1 1"),
    "1": (0.6, "v.5 0 1; h0 0 .5; h1 0 1"),
    "2": (0.78, "h0 0 1; v1 0 .5; h.5 0 1; v0 .5 1; h1 0 1; t0 0 .5 .35; c0 0; c1 0; c1 .5"),
    "3": (0.78, "h0 0 1; h.5 .3 1; h1 0 1; v1 0 1; c1 0; c1 1; c1 .5"),
    "4": (0.82, "v0 0 .6; h.6 0 1; v.8 0 1"),
    "5": (0.78, "h0 0 1; v0 0 .5; h.5 0 1; v1 .5 1; h1 0 1; c1 1; c1 .5"),
    "6": (0.8, "h0 0 1; v0 0 1; h1 0 1; v1 .5 1; h.5 0 1; c0 0; c0 1; c1 1; c1 .5"),
    "7": (0.76, "h0 0 1; s1 0 .35 1"),
    "8": (0.8, "h0 0 1; v0 0 1; v1 0 1; h1 0 1; h.5 0 1; c0 0; c1 0; c0 1; c1 1; c0 .5; c1 .5"),
    "9": (0.8, "h0 0 1; v1 0 1; h1 0 1; v0 0 .5; h.5 0 1; c0 0; c1 0; c1 1; c0 .5"),
    ".": (0.0, "v0 1 1"),
    ",": (0.34, "s1 .76 0 1"),
    ":": (0.0, "v0 .25 .25; v0 .85 .85"),
    "!": (0.0, "u0 0 .62; v0 1 1"),
    "?": (0.75, "h0 0 1; v1 0 .45; h.45 .5 1; u.5 .45 .6; v.5 1 1; t0 0 .45 .3; c0 0; c1 0; e1 .45"),
    "-": (0.55, "h.5 0 1"),
    "+": (0.7, "h.5 0 1; v.5 .25 .75"),
    "'": (0.0, "v0 0 .15"),
    "/": (0.7, "s1 0 0 1"),
}
_FINE = 4


def known() -> str:
    """All letters there are. Small ones become capitals."""
    return "".join(_LETTERS)


def _letter(letter: str, height: int, weight: int) -> Mask:
    share, strokes = _LETTERS[letter]
    width = max(round(height * share), weight)
    if "v.5" in strokes:
        width += (width - weight) % 2  # the stroke in the middle needs the same room at both sides
    fine = _FINE
    y, x = (np.mgrid[0 : height * fine, 0 : width * fine] + 0.5) / fine
    room = width - weight, height - weight
    filled = np.zeros(x.shape, bool)
    corners = []
    for stroke in strokes.split("; "):
        kind, *places = stroke[0], *(float(place) for place in stroke[1:].split())
        if kind == "h":
            at, start, end = places
            top, left, right = round(at * room[1]), round(start * room[0]), round(end * room[0]) + weight
            filled |= (y > top) & (y < top + weight) & (x > left) & (x < right)
        elif kind in "uv":
            at, start, end = places
            left, top, bottom = round(at * room[0]), round(start * room[1]), round(end * room[1]) + weight
            if kind == "u":
                bottom = min(bottom, room[1] - max(round(weight * 0.4), 1))
            filled |= (x > left) & (x < left + weight) & (y > top) & (y < bottom)
        elif kind == "t":
            at, start, end, share = places
            left, near, other = round(at * room[0]), round(start * room[1]), round(end * room[1])
            reach = weight + round(share * (abs(other - near) - weight))
            top = near if end > start else near + weight - reach
            filled |= (x > left) & (x < left + weight) & (y > top) & (y < top + reach)
        elif kind == "s":
            a, b, c, d = places
            if b > d:
                a, b, c, d = c, d, a, b
            start, end = a * room[0] + weight / 2, c * room[0] + weight / 2
            top, bottom = round(b * room[1]), round(d * room[1]) + weight
            middle = start + (end - start) * (y - top) / (bottom - top)
            # as thick as the other strokes, measured across the slant
            half = weight / 2 * np.hypot(1, (end - start) / (bottom - top))
            filled |= (np.abs(x - middle) < half) & (y > top) & (y < bottom)
        else:
            corners.append((kind, *places))
    for kind, at_x, at_y in corners:
        cut = max(weight * 0.5, 1.1)  # one pixel at least, or a small D is an O
        across = x if at_x == 0 else width - x
        if kind == "e":
            down = np.abs(y - (round(at_y * room[1]) + weight))
        elif at_y in (0, 1):
            down = y if at_y == 0 else height - y
        else:  # where two bowls meet at a side, a notch
            down = np.abs(y - (at_y * room[1] + weight / 2))
            cut *= 0.7 if weight > 2 else 0
        filled &= across + down > cut
    return filled.reshape(height, fine, width, fine).mean((1, 3)) >= 0.5


def write(text: str, height: int = 18, *, weight: int | None = None, spacing: int | None = None) -> Mask:
    """Text in block letters: where it is, as an array of true and false.

    ``height`` and ``weight``, how thick the strokes are, are in pixels. A weight is a quarter of the height unless
    given, ``spacing`` between the letters about half of the weight. From 7 pixels on every letter reads well.
    """
    text = text.upper()
    missing = {letter for letter in text if letter not in _LETTERS and letter != " "}
    if missing:
        raise ValueError(f"no letters {' '.join(sorted(missing))}; there are {known()}")
    if any(size != int(size) for size in (height, weight or 0, spacing or 0)):
        raise ValueError("height, weight and spacing are whole numbers of pixels")
    height = int(height)
    if height < 5:
        raise ValueError("letters need a height of 5 pixels or more")
    most = height * 3 // 11  # three strokes above each other, and enough between them to read
    weight = min(max(round(height / 4.2), 1), most) if weight is None else weight
    if not 1 <= weight <= most:
        raise ValueError(f"a weight for letters of {height} pixels lies between 1 and {most}, not {weight}")
    spacing = max(round(weight / 2), 1) if spacing is None else spacing
    weight, spacing = int(weight), int(spacing)
    if spacing < 0:
        raise ValueError("letters can't overlap: spacing is 0 or more")
    parts = []
    for letter in text:
        drawn = (
            np.zeros((height, max(2 * weight - spacing, 0)), bool)
            if letter == " "
            else _letter(letter, height, weight)
        )
        parts += [drawn, np.zeros((height, spacing), bool)]
    return np.concatenate(parts[:-1], 1) if parts else np.zeros((height, 0), bool)


def bevel(
    shape: Mask, ramp: Ramp, *, tone: float = 0.6, strength: float = 1, vary: float = 0.15, seed: int = 0
) -> Picture:
    """A flat shape as a chiselled block: a lit upper and left edge, a dark lower and right one, lighter at the top.

    ``tone`` is how light it is in the middle, ``strength`` how much its edges stand out, 0 for not at all, and ``vary``
    how uneven its surface is.
    """
    height, width = shape.shape
    padded = np.pad(shape, 1)
    up, down = shape & ~padded[:-2, 1:-1], shape & ~padded[2:, 1:-1]
    left, right = shape & ~padded[1:-1, :-2], shape & ~padded[1:-1, 2:]
    edge = 0.3 * up + 0.16 * (left & ~up) - 0.26 * down - 0.16 * (right & ~down)
    tones = tone + strength * edge + 0.12 - 0.24 * np.linspace(0, 1, height)[:, None]
    if vary > 0 and min(height, width) > 0:
        tones = tones + vary * 2 * (noise(width, height, 4.5, seed=seed, octaves=2, seamless=False) - 0.5)
    return colorize(tones, ramp, shape)
