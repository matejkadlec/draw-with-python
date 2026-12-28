"""Small worlds of blocks, for pictures of landscapes: fill a grid, let trees grow, look at it with light and air.

The unit is one block: x to the right, y up, z toward a viewer who stands in front.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from dwp.color import Color, Ramp, ramp
from dwp.fields import chance, noise
from dwp.image import Picture, blank, paste, tile
from dwp.scene import Quads, Scene, join_quads

DAY = ramp("#4a90dc", "#8cc0f0", "#d4ecfa", steps=7)
"""A sky by day, from the top down to the horizon."""

_AHEAD = {
    "top": (0, 1, 0),
    "bottom": (0, -1, 0),
    "front": (0, 0, 1),
    "back": (0, 0, -1),
    "right": (1, 0, 0),
    "left": (-1, 0, 0),
}
_CORNERS = {  # clockwise from outside, from the upper left of the texture on
    "top": ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
    "bottom": ((0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)),
    "front": ((0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 1)),
    "back": ((1, 1, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0)),
    "right": ((1, 1, 1), (1, 1, 0), (1, 0, 0), (1, 0, 1)),
    "left": ((0, 1, 0), (0, 1, 1), (0, 0, 1), (0, 0, 0)),
}
_COLUMN = {"top": 0, "bottom": 2}
"""Where the tile of a face stands in the texture, 1 for the sides."""
_BRIGHT = {"top": 1.0, "bottom": 0.5, "front": 0.8, "back": 0.8, "right": 0.62, "left": 0.62}
"""The game shows the faces of a block by where they look."""
_OPEN = np.array([0.5, 0.68, 0.84, 1.0])
"""How bright a corner is, by how many of the three blocks around it are missing."""


class _Kind(NamedTuple):
    name: str
    top: Picture
    side: Picture
    bottom: Picture
    hides: bool
    """Whether nothing can be seen through it."""


class World:
    """A grid of blocks. ``blocks`` holds a number for every place, [x, y, z], 0 for air: change it as you like.

    ``number`` gives the number of a kind, so ``world.blocks[2:5, 0, :] = world.number("stone")`` lays a floor.
    """

    def __init__(self, width: int, height: int, depth: int) -> None:
        self.blocks = np.zeros((width, height, depth), np.int16)
        self._kinds: list[_Kind] = []
        self._plants: list[tuple[float, float, float, Picture]] = []
        self._parts: list[tuple[int, NDArray[np.float64], NDArray[np.float64]]] = []

    def kind(
        self, name: str, top: Picture, side: Picture | None = None, bottom: Picture | None = None
    ) -> int:
        """Make a kind of block known, by its tiles. Without a ``side`` all faces show ``top``."""
        if any(kind.name == name for kind in self._kinds):
            raise ValueError(f"there is a block {name!r} already")
        side = top if side is None else side
        bottom = top if bottom is None else bottom
        shapes = {picture.shape for kind in self._kinds for picture in kind[1:4]} | {
            p.shape for p in (top, side, bottom)
        }
        if any(shape[0] != shape[1] for shape in shapes):
            raise ValueError(f"the tiles of {name!r} are not square")
        if len(shapes) > 1:
            raise ValueError(
                f"all tiles of a world have one size, not {sorted(shape[:2] for shape in shapes)}"
            )
        hides = all((picture[..., 3] == 255).all() for picture in (top, side, bottom))
        self._kinds.append(_Kind(name, top, side, bottom, hides))
        return len(self._kinds)

    def number(self, name: str) -> int:
        """The number that stands for a kind in ``blocks``."""
        for index, kind in enumerate(self._kinds, 1):
            if kind.name == name:
                return index
        raise ValueError(f"no block {name!r}, only {', '.join(kind.name for kind in self._kinds) or 'air'}")

    def fill(self, name: str, start: Sequence[int], end: Sequence[int]) -> None:
        """Fill a box of places, from ``start`` up to and with ``end``, or empty it with the name "".

        What lies outside the grid is left out.
        """
        low = [max(min(a, b), 0) for a, b in zip(start, end, strict=True)]
        high = [max(max(a, b) + 1, 0) for a, b in zip(start, end, strict=True)]
        self.blocks[low[0] : high[0], low[1] : high[1], low[2] : high[2]] = self.number(name) if name else 0

    def ground(self, x: int, z: int) -> int:
        """The first free place above everything in a column, trees and water included."""
        width, _, depth = self.blocks.shape
        if not (0 <= x < width and 0 <= z < depth):
            raise ValueError(f"{x}, {z} lies outside the world, which is {width} wide and {depth} deep")
        filled = np.flatnonzero(self.blocks[x, :, z])
        return int(filled[-1]) + 1 if len(filled) else 0

    def land(self, heights: NDArray, top: str, below: str, deep: str, *, soil: int = 3) -> None:
        """Ground from a map of heights, [z, x] like a picture seen from above: one ``top``, ``soil`` blocks ``below`` it.

        A height is the place of the ``top`` block, 0 at the lowest. Under 0 the column stays empty.
        """
        width, height, depth = self.blocks.shape
        if not np.isfinite(heights).all():
            raise ValueError("heights has places without a finite number")
        level = np.maximum(np.asarray(heights, float), -1).round().T
        if level.shape != (width, depth):
            raise ValueError(f"heights is {level.shape[::-1]}, the world is {(depth, width)} from above")
        if level.size and level.max() >= height:
            raise ValueError(
                f"heights go up to {level.max():.0f}, but the highest place of the world is {height - 1}"
            )
        y = np.arange(height)[None, :, None]
        level = level[:, None, :]
        for name, where in (
            (deep, y < level - soil),
            (below, (y >= level - soil) & (y < level)),
            (top, y == level),
        ):
            self.blocks[np.broadcast_to(where, self.blocks.shape)] = self.number(name)

    def tree(self, x: int, z: int, trunk: str, crown: str, *, tall: int = 5, seed: int = 0) -> None:
        """A round tree on the ground of a column, ``tall`` blocks up to the middle of its crown."""
        foot = self.ground(x, z)
        self.fill(trunk, (x, foot, z), (x, foot + tall, z))
        reach = 2 + (tall > 6)
        around = np.mgrid[-reach : reach + 1, -reach : reach + 1, -reach : reach + 1].reshape(3, -1).T
        rough = chance(*around.T, x, z, seed=seed)
        away = np.linalg.norm(around * (1, 1.25, 1), axis=1)
        side = 2 * reach + 1
        filled = np.pad((away < reach + 0.75 * rough).reshape(side, side, side), 1)
        beside = sum(np.roll(filled, step, axis).astype(int) for axis in range(3) for step in (-1, 1))
        filled |= beside >= 4  # no dark holes in the crown
        for place in around[filled[1:-1, 1:-1, 1:-1].reshape(-1)] + (x, foot + tall, z):
            inside = ((place >= 0) & (place < self.blocks.shape)).all()
            if inside and self.blocks[tuple(place)] == 0:
                self.blocks[tuple(place)] = self.number(crown)

    def plant(self, picture: Picture, x: int, z: int) -> None:
        """A flower or grass: two crossed pictures on the ground of a column, their pixels as large as those of the tiles."""
        self._plants.append((x, self.ground(x, z), z, picture))

    def part(self, name: str, start: Sequence[float], size: Sequence[float]) -> None:
        """A box of a kind that is smaller than a block or lies between places: a slab, a post, a lamp.

        ``start`` is its corner with the smallest numbers, both in blocks. It shows that part of the tiles, and where it
        reaches into the next block, they start anew.
        """
        if min(size) <= 0:
            raise ValueError(f"a part needs a size over 0 in every direction, not {tuple(size)}")
        self._parts.append((self.number(name), np.array(start, float), np.array(size, float)))

    def texture(self) -> Picture:
        """The tiles of all blocks and the plants' pictures in one picture, for ``quads``."""
        rows = [np.concatenate(kind[1:4], 1) for kind in self._kinds]
        rows += [picture for picture, _ in self._plant_pictures().values()]
        if not rows:
            return blank(1, 1)
        wide = max(row.shape[1] for row in rows)
        return np.concatenate([paste(blank(wide, row.shape[0]), row) for row in rows])

    def _plant_pictures(self) -> dict[int, tuple[Picture, int]]:
        """Every picture of a plant once, and the row of the texture where it begins."""
        found: dict[int, tuple[Picture, int]] = {}
        top = len(self._kinds) * self._size()
        for *_, picture in self._plants:
            if id(picture) not in found:
                found[id(picture)] = picture, top
                top += picture.shape[0]
        return found

    def _size(self) -> int:
        return self._kinds[0].top.shape[0] if self._kinds else 16

    def quads(self) -> Quads:
        """Every face that can be seen, in the light: darker under a roof and in the corners between blocks."""
        solid = self._hides()
        sun = self._light(solid)
        parts = [self._faces(name, solid, sun) for name in _AHEAD]
        parts += [self._part_faces(*part, sun) for part in self._parts]
        pictures = self._plant_pictures()
        for x, y, z, picture in self._plants:
            top = pictures[id(picture)][1]
            tall, wide = picture.shape[:2]
            high = tall / self._size()
            reach = 0.4 * wide / self._size()
            uv = [[(0, top), (wide, top), (wide, top + tall), (0, top + tall)]] * 2
            low, end = 0.5 - reach, 0.5 + reach
            corners = [
                [(low, high, a), (end, high, b), (end, 0, b), (low, 0, a)]
                for a, b in ((low, end), (end, low))
            ]
            light = 0.95 * _seen(sun[x + 1, y + 1, z + 1])
            parts.append(Quads(np.array(corners) + np.array([x, y, z]), uv, np.full((2, 4), light)))
        return join_quads(parts)

    def _hides(self) -> NDArray[np.bool_]:
        """Where a block hides what is behind it, with a border of air around the grid."""
        table = np.array([False, *(kind.hides for kind in self._kinds)])
        wrong = np.argwhere((self.blocks < 0) | (self.blocks >= len(table)))
        if len(wrong):
            place = tuple(wrong[0].tolist())
            raise ValueError(f"the number {self.blocks[place]} at {place} stands for no kind of block")
        return np.pad(table[self.blocks], 1)

    def _light(self, solid: NDArray[np.bool_]) -> NDArray[np.float32]:
        """How much daylight reaches a place: all of it under the open sky, less with every step under a roof."""
        solid = solid.copy()
        solid[:, 0] = True  # no light from under the world
        above = np.cumsum(solid[:, ::-1], 1)[:, ::-1]
        light = (above == 0).astype(np.float32)
        for _ in range(9):
            spread = light.copy()
            for axis in range(3):
                for step in (-1, 1):
                    spread = np.maximum(spread, np.roll(light, step, axis) - 0.1)
            light = np.where(solid, 0, spread).astype(np.float32)
        return light

    def _part_faces(self, kind: int, start: NDArray, size: NDArray, sun: NDArray[np.float32]) -> Quads:
        """The faces of a part, cut at the borders of blocks: each piece shows its place on the tile, in the light there."""
        end = start + size
        first, last = np.floor(start + 1e-6).astype(int), np.ceil(end - 1e-6).astype(int)
        cells = np.stack(np.meshgrid(*map(np.arange, first, last), indexing="ij"), -1).reshape(-1, 3)
        found, uv, shade = [], [], []
        for name, ahead in _AHEAD.items():
            axis = int(np.flatnonzero(ahead)[0])
            outer = cells[cells[:, axis] == (last[axis] - 1 if ahead[axis] > 0 else first[axis])]
            corners = np.array(_CORNERS[name])
            low, high = np.maximum(outer, start), np.minimum(outer + 1, end)
            places = np.where(corners[None] == 1, high[:, None], low[:, None])
            within = places - outer[:, None]
            right, down = corners[1] - corners[0], corners[3] - corners[0]
            on_tile = np.stack([(within - corners[0]) @ right, (within - corners[0]) @ down], -1)
            found.append(places)
            uv.append((on_tile + np.array([_COLUMN.get(name, 1), kind - 1])) * self._size())
            there = np.clip(outer + 1, (0, 1, 0), np.array(sun.shape) - 1)
            light = _seen(np.where(outer[:, 1] < 0, 1, sun[tuple(there.T)]))  # under the world it is bright
            shade.append(np.repeat(_BRIGHT[name] * light[:, None], 4, 1))
        return Quads(np.concatenate(found), np.concatenate(uv), np.concatenate(shade))

    def _faces(self, name: str, solid: NDArray[np.bool_], sun: NDArray[np.float32]) -> Quads:
        ahead = np.array(_AHEAD[name])
        kinds = np.pad(self.blocks, 1)
        beside = np.roll(kinds, -ahead, (0, 1, 2))
        # two blocks of one see-through kind show no wall between them
        shown = (kinds > 0) & ~np.roll(solid, -ahead, (0, 1, 2)) & (beside != kinds)
        if name == "bottom":
            shown[:, 1] = False  # nobody sees the world from below
        places = np.argwhere(shown)
        if len(places) == 0:
            return Quads()
        out = places + ahead
        corners = np.array(_CORNERS[name])
        across = [axis for axis in range(3) if ahead[axis] == 0]
        open_ = np.zeros((len(places), 4), int)
        for index, corner in enumerate(corners):
            first, second = np.zeros(3, int), np.zeros(3, int)
            first[across[0]] = 2 * corner[across[0]] - 1
            second[across[1]] = 2 * corner[across[1]] - 1
            one, two, both = (solid[tuple((out + step).T)] for step in (first, second, first + second))
            open_[:, index] = np.where(one & two, 0, 3 - one.astype(int) - two - both)
        light = _seen(sun[tuple(out.T)])
        shade = _BRIGHT[name] * _OPEN[open_] * light[:, None]

        size = self._size()
        column = _COLUMN.get(name, 1) * size
        row = (kinds[tuple(places.T)] - 1)[:, None] * size
        uv = np.empty((len(places), 4, 2))
        uv[..., 0] = column + np.array([0, size, size, 0])
        uv[..., 1] = row + np.array([0, 0, size, size])
        found = (places - 1)[:, None] + corners[None]
        # a face is drawn as two triangles; cut it where its shade is even
        turn = shade[:, 0] + shade[:, 2] < shade[:, 1] + shade[:, 3]
        for array in (found, uv, shade):
            array[turn] = np.roll(array[turn], 1, 1)
        return Quads(found, uv, shade)


def _seen(light: NDArray | float) -> NDArray | float:
    """How bright a face is drawn: it never gets quite dark."""
    return 0.35 + 0.65 * light


def sky(
    width: int,
    height: int,
    colors: Ramp = DAY,
    *,
    clouds: float = 0.3,
    pixel: int | None = None,
    seed: int = 0,
) -> Picture:
    """A sky in even bands with square clouds, drawn in large pixels like the blocks below it.

    ``clouds`` is about the share they cover, ``pixel`` how large its pixels are, a 160th of the
    width unless given.
    """
    pixel = max(width // 160, 1) if pixel is None else pixel
    wide, tall = -(-width // pixel), -(-height // pixel)
    y, x = np.mgrid[0:tall, 0:wide]
    band = np.clip(y * len(colors) // max(round(tall * 0.75), 1), 0, len(colors) - 1)
    drawn = blank(wide, tall, "#ffffff")
    drawn[..., :3] = colors[band]
    if clouds > 0:
        step = 4, 2  # a cloud is built of pieces of this size
        shape = noise(
            wide // step[0] + 1, tall // step[1] + 1, (7, 2.2), seed=seed, octaves=2, seamless=False
        )
        shape = shape * (1 - 0.35 * np.linspace(0, 1, shape.shape[0]))[:, None]
        white = shape > np.quantile(shape, 1 - min(clouds, 1))
        where = white[y // step[1], x // step[0]]
        below = np.pad(where, ((0, 1), (0, 0)))[1:]
        light = np.where(where & ~below, 0.55, 0.8)[..., None]
        drawn[..., :3] = np.where(
            where[..., None], drawn[..., :3] * (1 - light) + 255 * light, drawn[..., :3]
        )
    return tile(drawn.repeat(pixel, 0).repeat(pixel, 1), width, height)


def view(
    world: World,
    width: int,
    height: int,
    *,
    target: Sequence[float],
    across: float = 30,
    distance: float = 45,
    turn: float = 30,
    tilt: float = 15,
    background: Picture | None = None,
    air: Color | None = None,
    clear: float = 1.0,
    detail: int = 2,
    also: Sequence[tuple[Quads, Picture]] = (),
) -> Picture:
    """A picture of the world, looking at ``target``, with ``across`` blocks from side to side there.

    ``background`` is what stands behind it, a ``sky`` of the picture's size. ``air`` is the colour far things take on;
    it begins at ``clear`` times the distance of the target. ``also`` adds more faces with their texture, in blocks, such
    as a mob, turned to look at the viewer: ``(model.quads().scaled(1 / 16).moved(4, 2, 9, turn=180), its_texture)``.
    """
    if background is not None and background.shape[:2] != (height, width):
        tall, wide = background.shape[:2]
        raise ValueError(f"the background is {wide} x {tall}, the picture {width} x {height}")
    scene = Scene(
        width,
        height,
        target=tuple(target),
        scale=width / across,
        turn=turn,
        tilt=tilt,
        distance=distance,
        detail=detail,
    )
    scene.add(world.quads(), world.texture())
    for quads, texture in also:
        scene.add(quads, texture)
    if air is not None:
        scene.fade(air, clear * distance, 3.2 * clear * distance, most=0.8)
    picture = scene.picture()
    return picture if background is None else paste(background, picture)
