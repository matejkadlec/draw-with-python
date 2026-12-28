"""Shapes drawn in tones: polygons, circles, lines and curves on a canvas several times finer than the picture.

Positions are in pixels of the finished picture and may have fractions; (0, 0) is the upper left corner and
(0.5, 0.5) the middle of the first pixel. A shape is a list of points, and ``smooth``, ``bezier`` and ``arc`` make
such lists, so they can be joined with ``+``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Point = tuple[float, float]
Points = Sequence[Point]


def smooth(points: Points, *, closed: bool = False, steps: int = 12) -> list[Point]:
    """A soft curve through all the points."""
    given = np.array(points, float)
    count = len(given)
    if closed:
        around = given[np.arange(-1, count + 2) % count]
    else:
        around = np.concatenate([[2 * given[0] - given[1]], given, [2 * given[-1] - given[-2]]])
    result: list[Point] = []
    for before, start, end, after in zip(around, around[1:], around[2:], around[3:], strict=False):
        for t in np.arange(steps) / steps:
            place = 0.5 * (
                2 * start
                + (end - before) * t
                + (2 * before - 5 * start + 4 * end - after) * t**2
                + (3 * start - before - 3 * end + after) * t**3
            )
            result.append((float(place[0]), float(place[1])))
    if not closed:
        result.append((float(given[-1][0]), float(given[-1][1])))
    return result


def bezier(start: Point, pull_start: Point, pull_end: Point, end: Point, *, steps: int = 16) -> list[Point]:
    """A Bezier curve: it leaves ``start`` toward ``pull_start`` and reaches ``end`` coming from ``pull_end``."""
    t = np.linspace(0, 1, steps + 1)[:, None]
    corners = np.array([start, pull_start, pull_end, end], float)
    places = (
        (1 - t) ** 3 * corners[0]
        + 3 * (1 - t) ** 2 * t * corners[1]
        + 3 * (1 - t) * t**2 * corners[2]
        + t**3 * corners[3]
    )
    return [(float(x), float(y)) for x, y in places]


def arc(
    x: float, y: float, radius: float, start: float = 0, end: float = 360, *, steps: int = 48
) -> list[Point]:
    """A part of a circle, in degrees: 0 is to the right, 90 is above."""
    angles = np.radians(np.linspace(start, end, steps + 1))
    return [(x + radius * math.cos(angle), y - radius * math.sin(angle)) for angle in angles]


@dataclass(frozen=True)
class Along:
    """A tone that changes along a line from ``start`` to ``end``, through ``tones`` evenly spread."""

    start: Point
    end: Point
    tones: Sequence[float]


@dataclass(frozen=True)
class Around:
    """A tone that changes from the middle at (x, y) outward to ``radius``, through ``tones`` evenly spread."""

    x: float
    y: float
    radius: float
    tones: Sequence[float]


Tone = float | Along | Around


class Canvas:
    """Holds what the shapes painted: a tone and whether anything is there, ``detail`` times finer than the picture."""

    def __init__(self, width: int, height: int, *, detail: int = 8) -> None:
        self.width, self.height, self.detail = width, height, detail
        self.tones = np.zeros((height * detail, width * detail))
        self.covered = np.zeros((height * detail, width * detail), bool)
        self._place = np.eye(3)

    @contextmanager
    def moved(
        self,
        x: float = 0,
        y: float = 0,
        turn: float = 0,
        size: float | tuple[float, float] = 1,
        about: Point = (0, 0),
    ) -> Iterator[Canvas]:
        """Draw moved by (x, y), turned by degrees counterclockwise and sized, both about the point ``about``.

        A size of (-1, 1) mirrors left and right.
        """
        across, down = size if isinstance(size, tuple) else (size, size)
        cosine, sine = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        back = np.array([[1, 0, -about[0]], [0, 1, -about[1]], [0, 0, 1.0]])
        change = np.array(
            [[cosine * across, sine * down, 0], [-sine * across, cosine * down, 0], [0, 0, 1.0]]
        )
        there = np.array([[1, 0, about[0] + x], [0, 1, about[1] + y], [0, 0, 1.0]])
        kept = self._place
        self._place = kept @ there @ change @ back
        try:
            yield self
        finally:
            self._place = kept

    def polygon(self, points: Points, tone: Tone, holes: Sequence[Points] = ()) -> None:
        """Fill the area inside the points."""
        mask = self._mask([points])
        if holes:
            mask &= ~self._mask(holes)
        self._paint(mask, tone)

    def circle(self, x: float, y: float, radius: float | tuple[float, float], tone: Tone) -> None:
        """Fill a circle, or an oval when ``radius`` is (across, down)."""
        across, down = radius if isinstance(radius, tuple) else (radius, radius)
        self.polygon([(x + a * across, y + b * down) for a, b in arc(0, 0, 1)], tone)

    def rectangle(self, x: float, y: float, width: float, height: float, tone: Tone) -> None:
        """Fill a rectangle with its upper left corner at (x, y)."""
        self.polygon([(x, y), (x + width, y), (x + width, y + height), (x, y + height)], tone)

    def line(self, points: Points, width: float | tuple[float, float], tone: Tone) -> None:
        """Draw a line with round ends through the points. A width of (first, last) makes it thinner or thicker."""
        first, last = width if isinstance(width, tuple) else (width, width)
        path = np.array(points, float)
        lengths = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
        radii = (first + (last - first) * lengths / max(lengths[-1], 1e-9)) / 2
        parts: list[Points] = [arc(x, y, r, steps=20) for (x, y), r in zip(path, radii, strict=True) if r > 0]
        for start, end, here, there in zip(path, path[1:], radii, radii[1:], strict=False):
            step = end - start
            length = float(np.hypot(*step))
            if length > 1e-9:
                side = np.array([-step[1], step[0]]) / length
                corners = [start + side * here, end + side * there, end - side * there, start - side * here]
                parts.append([(float(x), float(y)) for x, y in corners])
        self._paint(self._mask(parts), tone)

    def _mask(self, shapes: Sequence[Points]) -> NDArray[np.bool_]:
        """The fine pixels whose middle lies inside one of the shapes."""
        rows, columns = self.covered.shape
        mask = np.zeros((rows, columns), bool)
        middles = np.arange(rows) + 0.5
        for points in shapes:
            if len(points) < 3:
                continue
            places = np.array([(x, y, 1) for x, y in points], float) @ self._place[:2].T * self.detail
            start, end = places, np.roll(places, -1, 0)
            # where the shape's sides cross the middle of each row, and whether they lead down (1) or up (-1)
            down = (start[:, 1, None] <= middles) & (end[:, 1, None] > middles)
            up = (end[:, 1, None] <= middles) & (start[:, 1, None] > middles)
            side, row = np.nonzero(down | up)
            share = (middles[row] - start[side, 1]) / (end[side, 1] - start[side, 1])
            across = start[side, 0] + share * (end[side, 0] - start[side, 0])
            column = np.clip(np.ceil(np.round(across - 0.5, 6)), 0, columns).astype(int)
            turns = np.zeros((rows, columns + 1), np.int64)
            np.add.at(turns, (row, column), np.where(down[side, row], 1, -1))
            mask |= np.cumsum(turns, 1)[:, :-1] != 0
        return mask

    def _paint(self, mask: NDArray[np.bool_], tone: Tone) -> None:
        if isinstance(tone, (Along, Around)):
            rows, columns = np.nonzero(mask)
            here = np.stack([(columns + 0.5) / self.detail, (rows + 0.5) / self.detail, np.ones(len(rows))])
            x, y, _ = np.linalg.inv(self._place) @ here
            if isinstance(tone, Along):
                step = np.subtract(tone.end, tone.start)
                share = ((x - tone.start[0]) * step[0] + (y - tone.start[1]) * step[1]) / max(
                    step @ step, 1e-9
                )
            else:
                share = np.hypot(x - tone.x, y - tone.y) / tone.radius
            self.tones[rows, columns] = np.interp(share, np.linspace(0, 1, len(tone.tones)), tone.tones)
        else:
            self.tones[mask] = tone
        self.covered |= mask

    def average(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The tone of every pixel of the picture, and how much of the pixel is covered (0 to 1)."""
        blocks = (self.height, self.detail, self.width, self.detail)
        cover = self.covered.reshape(blocks).mean((1, 3))
        total = (self.tones * self.covered).reshape(blocks).mean((1, 3))
        return total / np.maximum(cover, 1e-9), cover
