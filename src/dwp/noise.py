"""Seeded noise. The same seed gives the same numbers on every machine: it is built on whole-number hashing."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

Field = NDArray[np.float64]
"""Numbers from 0 to 1, one per pixel: the shape is (height, width)."""


def chance(*places: ArrayLike, seed: int = 0) -> Field:
    """A number from 0 up to 1 for every place given by whole-number coordinates, without any pattern."""
    parts = np.broadcast_arrays(*[np.asarray(place).astype(np.int64) for place in places])
    mixed = np.full(parts[0].shape, (seed * 0x9E3779B1 + 0x7F4A7C15) & 0xFFFFFFFF, np.uint64)
    for part in parts:
        mixed = _stir(mixed ^ (part.astype(np.uint64) & 0xFFFFFFFF))
    return mixed.astype(np.float64) / 2**32


def _stir(value: NDArray[np.uint64]) -> NDArray[np.uint64]:
    value = ((value ^ (value >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    value = ((value ^ (value >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return (value ^ (value >> 16)) & 0xFFFFFFFF


def grain(width: int, height: int, seed: int = 0) -> Field:
    """An independent number for every pixel."""
    y, x = np.mgrid[0:height, 0:width]
    return chance(x, y, seed=seed)


def noise_at(points: ArrayLike, seed: int = 0, period: ArrayLike | None = None) -> Field:
    """Smooth noise at any points in 1, 2 or 3 dimensions (last axis), with one random value per whole number.

    ``period`` makes it repeat after so many whole numbers in each dimension; 0 means that it does not.
    """
    points = np.asarray(points, float)
    corner = np.floor(points).astype(np.int64)
    part = points - corner
    part = part * part * (3 - 2 * part)
    dimensions = points.shape[-1]
    wrap = np.zeros(dimensions, np.int64) if period is None else np.asarray(period, np.int64)
    total = np.zeros(points.shape[:-1])
    for index in range(2**dimensions):
        step = np.array([index >> i & 1 for i in range(dimensions)])
        place = corner + step
        place = np.where(wrap > 0, place % np.maximum(wrap, 1), place)
        weight = np.where(step == 1, part, 1 - part).prod(-1)
        total += weight * chance(*np.moveaxis(place, -1, 0), seed=seed)
    return total


def noise(
    width: int,
    height: int,
    size: float | tuple[float, float] = 4,
    seed: int = 0,
    octaves: int = 1,
    seamless: bool = True,
) -> Field:
    """Soft patches about ``size`` pixels large, or (width, height) for long ones.

    ``octaves`` adds finer and weaker noise on top. A seamless field joins itself on every side; for that the size is
    rounded so that whole patches fit.
    """
    across, down = size if isinstance(size, tuple) else (size, size)
    y, x = np.mgrid[0:height, 0:width] + 0.5
    total, strength, sum_of_strengths = np.zeros((height, width)), 1.0, 0.0
    for octave in range(octaves):
        cells = np.array([width / across, height / down]) * 2**octave
        if seamless:
            cells = np.maximum(np.round(cells), 1)
        points = np.stack([x / width * cells[0], y / height * cells[1]], -1)
        # a shift of half a cell keeps the lattice off the pixel grid's edges
        total += strength * noise_at(points + 0.5, seed + octave * 101, cells if seamless else None)
        sum_of_strengths += strength
        strength /= 2
    return total / sum_of_strengths


class Cells(NamedTuple):
    """Irregular cells, such as cobbles or scales."""

    index: NDArray[np.int64]
    """Which cell a pixel belongs to."""
    edge: NDArray[np.float64]
    """How far the pixel is from the border to the next cell, in pixels."""


def cells(
    width: int,
    height: int,
    size: float | tuple[float, float] = 6,
    seed: int = 0,
    jitter: float = 0.8,
    seamless: bool = True,
) -> Cells:
    """Split the area into irregular cells about ``size`` pixels large, or (width, height).

    ``jitter`` says how irregular: 0 is a regular grid, 1 is wild.
    """
    across, down = size if isinstance(size, tuple) else (size, size)
    columns, rows = max(1, round(width / across)), max(1, round(height / down))
    row, column = np.mgrid[0:rows, 0:columns]
    # every row starts elsewhere, so that no border runs along the edge of a tile
    slide = chance(row, 3, seed=seed) if seamless else 0.0
    drop = float(chance(0, 4, seed=seed)) if seamless else 0.0
    center_x = (column + 0.5 + slide + (chance(column, row, 1, seed=seed) - 0.5) * jitter) * width / columns
    center_y = (row + 0.5 + drop + (chance(column, row, 2, seed=seed) - 0.5) * jitter) * height / rows
    if seamless:
        center_x, center_y = center_x % width, center_y % height
    centers = np.stack([center_x.ravel(), center_y.ravel()], -1)
    index = np.arange(len(centers))
    if seamless:  # the same cells again on every side
        shifts = [(i * width, j * height) for j in (-1, 0, 1) for i in (-1, 0, 1)]
        centers = np.concatenate([centers + shift for shift in shifts])
        index = np.tile(index, 9)
    y, x = np.mgrid[0:height, 0:width] + 0.5
    pixels = np.stack([x, y], -1)
    distance = np.hypot(pixels[..., None, 0] - centers[:, 0], pixels[..., None, 1] - centers[:, 1])
    nearest = distance.argmin(-1)
    own = centers[nearest]
    # the border between two cells runs halfway between their centres
    apart = np.hypot(centers[:, 0] - own[..., None, 0], centers[:, 1] - own[..., None, 1])
    away = (distance**2 - distance.min(-1)[..., None] ** 2) / np.maximum(2 * apart, 1e-9)
    edge = np.where(apart > 1e-9, away, np.inf).min(-1)
    return Cells(index[nearest], edge)
