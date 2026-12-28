"""Fields of seeded noise. The same seed gives the same numbers on every machine: it is built on whole-number hashing."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

Field = NDArray[np.float64]
"""Numbers from 0 to 1, one per pixel: the shape is (height, width)."""


def chance(*places: ArrayLike, seed: int = 0) -> Field:
    """A number from 0 up to 1 for every place given by whole-number coordinates, without any pattern."""
    parts = np.broadcast_arrays(*[np.asarray(place).astype(np.int64) for place in places])
    mixed = np.full(parts[0].shape, (int(seed) * 0x9E3779B1 + 0x7F4A7C15) & 0xFFFFFFFF, np.uint64)
    for part in parts:
        mixed = _stir(mixed ^ (part.astype(np.uint64) & 0xFFFFFFFF))
    return mixed.astype(np.float64) / 2**32


def _stir(value: NDArray[np.uint64]) -> NDArray[np.uint64]:
    value = ((value ^ (value >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    value = ((value ^ (value >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return (value ^ (value >> 16)) & 0xFFFFFFFF


def grain(width: int, height: int, *, seed: int = 0) -> Field:
    """An independent number for every pixel."""
    y, x = np.mgrid[0:height, 0:width]
    return chance(x, y, seed=seed)


def noise_at(points: ArrayLike, *, seed: int = 0, period: ArrayLike | None = None) -> Field:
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
    *,
    seed: int = 0,
    octaves: int = 1,
    seamless: bool = True,
) -> Field:
    """Soft patches about ``size`` pixels large, or (width, height) for long ones.

    ``octaves`` adds finer and weaker noise on top. A seamless field joins itself on every side; for that the size is
    rounded so that whole patches fit, at least two of them.
    """
    across, down = size if isinstance(size, tuple) else (size, size)
    y, x = np.mgrid[0:height, 0:width] + 0.5
    total, strength, sum_of_strengths = np.zeros((height, width)), 1.0, 0.0
    for octave in range(octaves):
        cells = np.array([width / across, height / down]) * 2**octave
        if seamless:
            # one patch alone would be the same everywhere; a single row or column needs no more
            cells = np.maximum(np.round(cells), [min(width, 2), min(height, 2)])
        points = np.stack([x / width * cells[0], y / height * cells[1]], -1)
        # a shift of half a cell keeps the lattice off the pixel grid's edges
        total += strength * noise_at(
            points + 0.5, seed=seed + octave * 101, period=cells if seamless else None
        )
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
    *,
    seed: int = 0,
    jitter: float = 0.8,
    seamless: bool = True,
) -> Cells:
    """Split the area into irregular cells about ``size`` pixels large, or (width, height).

    ``jitter`` says how irregular: 0 is rows of equal cells, each row shifted sideways like bricks, 1 is wild.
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
    owner, edge = np.zeros((height, width), np.int64), np.zeros((height, width))
    for top in range(0, height, _BLOCK):
        for left in range(0, width, _BLOCK):
            block = slice(top, top + _BLOCK), slice(left, left + _BLOCK)
            y, x = np.mgrid[0:height, 0:width][:, *block] + 0.5
            nearest, border = _nearest_cells(np.stack([x, y], -1), centers, 2 * max(across, down))
            owner[block], edge[block] = index[nearest], border
    if len(centers) == 1:
        edge[:] = max(width, height)
    return Cells(owner, edge)


_BLOCK = 32
"""Cells are looked up in blocks this wide, each with the centres around it only. All at once takes gigabytes."""


def _nearest_cells(pixels: Field, centers: Field, reach: float) -> tuple[NDArray[np.intp], Field]:
    """For a block of pixels: which centre is closest, and how far the border of its cell is."""
    low, high = pixels.min((0, 1)), pixels.max((0, 1))
    outside = np.hypot(*np.maximum(np.maximum(low - centers, centers - high), 0).T)
    while True:
        around = np.flatnonzero(outside <= reach)
        if len(around) > 0:
            near = centers[around]
            distance = ((pixels[:, :, None] - near) ** 2).sum(-1)
            nearest, closest = distance.argmin(-1), distance.min(-1)
            # the border between two cells runs halfway between their centres
            apart = np.sqrt(((near - near[nearest][:, :, None]) ** 2).sum(-1))
            away = (distance - closest[..., None]) / np.maximum(2 * apart, 1e-9)
            edge = np.where(apart > 1e-9, away, np.inf).min(-1)
            # the border to a centre out of reach is at least this far, so nothing was missed
            if len(around) == len(centers) or (edge <= (reach - np.sqrt(closest)) / 2).all():
                return around[nearest], edge
        reach *= 1.6
