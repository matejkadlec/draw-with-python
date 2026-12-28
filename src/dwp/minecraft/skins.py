"""Paints the texture of a mob on its model, face by face, in tones.

Painters work on places in space, so patches run on over the edges of a box and on to the next box. ``paint`` calls them,
darkens what lies close to other boxes or low on the mob, and gives the tones their colours.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dwp import ramps
from dwp.color import Color, Ramp, rgb
from dwp.fields import Field, chance, noise_at
from dwp.image import Picture, blank
from dwp.minecraft.mobs import Model, Side, unfold
from dwp.pixel import drop_specks
from dwp.tone import colorize

Mask = NDArray[np.bool_]


class Face:
    """One face of a box while it is painted. Its arrays have one entry per pixel of the texture, row by row.

    A box with a place for each face and ``uv_rotation`` or negative sizes is painted as its texture lies, so moss may
    hang sideways there.
    """

    def __init__(self, side: Side, *, seed: int = 0) -> None:
        low, high = side.uv.min(0), side.uv.max(0)
        self.left, self.top = (round(float(place)) for place in low)
        self.width, self.height = (round(float(size)) for size in high - low)
        self.name = side.name
        """front, back, left, right, top or bottom."""
        self.bone = side.bone.name
        self.box = side.box
        self.seed = seed
        self.y, self.x = np.mgrid[0 : self.height, 0 : self.width]
        """Row and column, from the upper left."""
        self.places = self._spread(side)
        """Where each pixel is on the resting mob: x to its right, y up, z to its back."""
        still = next(entry for entry in unfold(side.bone, side.box) if entry[0] == side.name)
        self.straight = self._spread(Side(side.bone, side.box, *still))
        """The same before the box was turned, for patterns that follow the box."""
        across = np.cross(side.corners[3] - side.corners[0], side.corners[1] - side.corners[0])
        self.normal = across / max(float(np.linalg.norm(across)), 1e-9)
        """Where the face looks."""
        self.upright = side.name not in ("top", "bottom")
        wide, _, deep = (int(size + 1e-6) for size in side.box.size)
        starts = {"left": wide, "back": wide + deep, "right": 2 * wide + deep}
        if side.box.mirror if side.box.mirror is not None else side.bone.mirror:
            starts["left"], starts["right"] = starts["right"], starts["left"]
        self.around = self.x + starts.get(side.name, 0)
        """How far round the box, from the front on, so that a pattern can go round its corners."""
        self.tones = np.full((self.height, self.width), 0.5)
        """From 0, dark, to 1, light. ``fill`` and ``cover`` set them; you may change them at any time."""
        self.glow = np.zeros((self.height, self.width))
        """How little the shade of the model touches a pixel: 1 for what gives light."""
        self._ramps: list[Ramp] = [ramps.STONE]
        self._material = np.zeros((self.height, self.width), int)
        self._solid = np.ones((self.height, self.width), bool)

    def _spread(self, side: Side) -> NDArray[np.float64]:
        """The place of every pixel's middle, from the corners of the face."""
        uv, corners = side.uv, side.corners
        # a face is flat, so a place changes evenly along both directions of the texture
        base = np.stack([uv[1] - uv[0], uv[3] - uv[0]], 1)
        pixels = np.stack([self.x + 0.5 + self.left, self.y + 0.5 + self.top], -1) - uv[0]
        shares = pixels @ np.linalg.inv(base).T
        return corners[0] + shares @ np.stack([corners[1] - corners[0], corners[3] - corners[0]])

    def noise(self, size: float, *, seed: int = 0) -> Field:
        """Soft patches about ``size`` pixels large, from 0 to 1, that go on over all boxes of the mob."""
        return noise_at(self.places / size, seed=self.seed * 1009 + seed)

    def fill(self, ramp: Ramp, tones: ArrayLike, *, glow: float = 0) -> None:
        """Paint the whole face."""
        self.cover(np.ones((self.height, self.width), bool), ramp, tones, glow=glow)

    def cover(self, where: Mask, ramp: Ramp, tones: ArrayLike, *, glow: float = 0) -> None:
        """Paint a part of the face with another material."""
        self._ramps.append(ramp)
        self._material[where] = len(self._ramps) - 1
        self.tones = np.where(where, tones, self.tones)
        self.glow = np.where(where, glow, self.glow)
        self._solid |= where

    def cut(self, where: Mask) -> None:
        """Make a part of the face see-through."""
        self._solid &= ~where

    def colors(self, shade: ArrayLike = 0) -> Picture:
        """The painted face as a picture, darker by ``shade`` where nothing glows."""
        tones = np.clip(self.tones - np.asarray(shade) * (1 - self.glow), 0, 1)
        picture = blank(self.width, self.height)
        for index, ramp in enumerate(self._ramps):
            here = self._material == index
            picture[here] = colorize(tones, ramp)[here]
        picture[~self._solid] = 0
        return picture


Painter = Callable[[Face], None]


def paint(model: Model, *, shade: float = 1, seed: int = 0) -> Picture:
    """The texture of a model whose boxes have a ``paint``: one painter, or several that work one after the other.

    Boxes without a place on the texture get one. ``shade`` is how strong the baked shade is, 0 leaves it out.
    """
    model.pack()
    width, height = model.texture
    for side in model.sides():
        if (side.uv.min(0) < 0).any() or (side.uv.max(0) > model.texture).any():
            raise ValueError(f"a box of {side.bone.name} reaches out of the texture; mobs.check names it")
    texture = blank(width, height)
    sides = list(model.sides())
    solids = [solid for solid in model.solids() if solid[3].min() > 0]
    top = max((side.corners[:, 1].max() for side in sides), default=1)
    for side in sides:
        if side.box.paint is None:
            continue
        face = Face(side, seed=seed)
        painters = side.box.paint if isinstance(side.box.paint, Sequence) else [side.box.paint]
        for painter in painters:
            painter(face)
        dark = np.zeros((face.height, face.width))
        if shade:
            low = 1 - np.clip(face.places[..., 1] / max(top, 1), 0, 1)
            dark = 0.32 * _closeness(face, solids) + 0.1 * low - 0.04 - 0.06 * face.normal[1]
        drawn = face.colors(shade * dark)
        texture[face.top : face.top + face.height, face.left : face.left + face.width] = drawn
    return texture


RAYS = 72
REACH = 9.0
"""How far away, in pixels, another box still darkens a place."""


def _closeness(face: Face, solids: list) -> Field:
    """How much of what a place could see is hidden by other boxes: 0 in the open, up to 1."""
    # directions spread evenly over a ball, those of them that leave the face
    index = np.arange(RAYS) + 0.5
    up = 1 - 2 * index / RAYS
    turn = np.pi * (1 + 5**0.5) * index
    level = np.sqrt(1 - up**2)
    rays = np.stack([np.cos(turn) * level, up, np.sin(turn) * level], -1)
    straight = rays @ face.normal
    rays, weight = rays[straight > 0.1], straight[straight > 0.1]
    places = (face.places + face.normal * 0.06).reshape(-1, 3)
    middle = places.mean(0)
    spread = np.linalg.norm(places - middle, axis=1).max()
    hidden = np.zeros((len(places), len(rays)))
    for box, center, directions, half in solids:
        if box is face.box or np.linalg.norm(center - middle) > spread + REACH + np.linalg.norm(half):
            continue
        start = (places - center) @ directions.T
        along = rays @ directions.T
        along = np.where(np.abs(along) < 1e-9, 1e-9, along)
        first, second = (-half - start[:, None]) / along, (half - start[:, None]) / along
        enters, leaves = np.minimum(first, second).max(-1), np.maximum(first, second).min(-1)
        hit = (leaves > np.maximum(enters, 0)) & (enters < REACH)
        hidden = np.maximum(hidden, hit * (1 - 0.6 * np.clip(enters, 0, REACH) / REACH))
    return ((hidden * weight).sum(1) / weight.sum()).reshape(face.height, face.width)


def _rim(face: Face, strength: float) -> Field:
    """A lit upper and left edge, a dark lower and right one."""
    tones = np.zeros((face.height, face.width))
    if face.width > 1:
        tones[:, 0] += 0.07
        tones[:, -1] -= 0.08
    if face.height > 1:
        tones[0] += 0.1
        tones[-1] -= 0.1
    return tones * strength


def smooth(ramp: Ramp, *, tone: float = 0.55, vary: float = 1, rim: float = 1, seed: int = 0) -> Painter:
    """Soft patches with a lit and a shaded edge: worked stone, cloth, leather, skin.

    ``tone`` is how light it is on average, ``vary`` how lively, ``rim`` how strong the edges are.
    """

    def painter(face: Face) -> None:
        patches = 0.2 * (face.noise(4.2, seed=seed + 1) - 0.5) + 0.12 * (face.noise(1.6, seed=seed + 2) - 0.5)
        face.fill(ramp, tone + vary * patches + _rim(face, rim))

    return painter


def bricks(
    ramp: Ramp, *, wide: int = 8, tall: int = 4, tone: float = 0.58, wear: float = 0.4, seed: int = 0
) -> Painter:
    """Bricks with their mortar, every second row shifted, going round the corners of a box.

    ``wide`` and ``tall`` hold one pixel of mortar. ``wear`` is how many corners are worn off, up to 1.
    """

    def painter(face: Face) -> None:
        up = face.straight[..., 1] if face.upright else face.straight[..., 2]
        line = np.floor(1e-6 - up).astype(int)  # half a pixel must not fall between two rows by chance
        row, down = line // tall, line % tall
        along = face.around + row % 2 * (wide // 2)
        brick, across = along // wide, along % wide
        joint = (down == tall - 1) | (across == wide - 1)
        tones = tone + 0.18 * (chance(brick, row, 1, seed=face.seed + seed) - 0.5)
        tones += 0.17 * (face.noise(2.3, seed=seed + 3) - 0.5)
        tones += (
            0.12 * (down == 0)
            - 0.09 * (down == tall - 2)
            + 0.05 * (across == 0)
            - 0.06 * (across == wide - 2)
        )
        corner = ((down == 0) | (down == tall - 2)) & ((across == 0) | (across == wide - 2))
        worn = corner & (chance(brick, row, across, down, seed=face.seed + seed + 5) < wear)
        mortar = tone - 0.27 + 0.1 * (face.noise(1.7, seed=seed + 7) - 0.5)
        face.fill(ramp, np.where(joint, mortar, np.where(worn, mortar + 0.1, tones)))

    return painter


def rubble(
    ramp: Ramp, *, size: float = 3.4, tone: float = 0.5, contrast: float = 0.36, seed: int = 0
) -> Painter:
    """Broken rock: flat pieces about ``size`` pixels large, each its own tone, with dark seams between them."""

    def painter(face: Face) -> None:
        places = face.places / size
        corner = np.floor(places).astype(int)
        nearest = np.full((face.height, face.width), np.inf)
        second, piece = nearest.copy(), np.zeros((face.height, face.width))
        for index in range(27):
            cell = corner + np.array([index % 3 - 1, index // 3 % 3 - 1, index // 9 - 1])
            keys = [cell[..., axis] for axis in range(3)]
            inside = np.stack([chance(*keys, axis, seed=face.seed + seed) for axis in range(3)], -1)
            away = np.linalg.norm((cell + inside - places) * size, axis=-1)
            closer = away < nearest
            second = np.where(closer, nearest, np.minimum(second, away))
            piece = np.where(closer, chance(*keys, 9, seed=face.seed + seed), piece)
            nearest = np.minimum(nearest, away)
        seam = 0.16 * (second - nearest < 0.45)
        face.fill(ramp, tone + contrast * (piece - 0.5) - seam + _rim(face, 0.7))

    return painter


def wood(ramp: Ramp, *, inside: Ramp | None = None, tone: float = 0.5, seed: int = 0) -> Painter:
    """Bark that runs along the longest side of a box, and at its two ends the cut with its rings.

    ``inside`` is the ramp of the cut, a lighter ``ramps.PALE_WOOD`` unless given.
    """

    def painter(face: Face) -> None:
        wide, tall, deep = face.box.size
        long = int(np.argmax([wide, tall, deep]) if len({wide, tall, deep}) > 1 else 1)
        if abs(np.abs(_box_normal(face))[long]) > 0.5 and min(face.width, face.height) > 2:
            middle = (face.width - 1) / 2, (face.height - 1) / 2
            across, down = np.abs(face.x - middle[0]), np.abs(face.y - middle[1])
            away = 0.6 * np.maximum(across, down) + 0.4 * np.hypot(across, down)
            away += 1.2 * (face.noise(4, seed=seed) - 0.5)
            rings = 0.56 + 0.2 * (np.floor(away) % 2 == 0) - 0.02 * away
            rings += 0.1 * (chance(face.x, face.y, seed=face.seed + seed) - 0.5)
            face.fill(inside if inside is not None else ramps.PALE_WOOD, rings)
            edge = (across > middle[0] - 1) | (down > middle[1] - 1)
            face.cover(edge, ramp, tone + 0.12 * (face.noise(1.5, seed=seed + 3) - 0.5))
            return
        stretch = np.ones(3)
        stretch[long] = 6
        bend = 0.9 * (noise_at(face.straight / 5, seed=face.seed + seed + 4) - 0.5)[..., None]
        ridges = noise_at((face.straight + bend) / (1.5 * stretch), seed=face.seed + seed)
        fine = noise_at(face.straight / (1.1 * np.where(stretch > 1, 3, 1)), seed=face.seed + seed + 1)
        groove = noise_at(face.straight / (1.7 * np.where(stretch > 1, 3.2, 1)), seed=face.seed + seed + 2)
        tones = tone + 0.5 * (ridges - 0.5) + 0.2 * (fine - 0.5) - 0.24 * (groove > 0.72)
        face.fill(ramp, tones + _rim(face, 0.6))

    return painter


def _box_normal(face: Face) -> NDArray[np.float64]:
    """Which way the face looks before the box was turned."""
    axis = {"left": 0, "right": 0, "top": 1, "bottom": 1}.get(face.name, 2)
    return np.eye(3)[axis]


def crystal(ramp: Ramp, *, tone: float = 0.5, glow: float = 0.7, seed: int = 0) -> Painter:
    """A cut crystal: a light facet, the body and a dark facet side by side, a pale tip and gleams across."""

    def painter(face: Face) -> None:
        across, down = (face.x + 0.5) / face.width, (face.y + 0.5) / face.height
        if face.upright:
            tones = np.select([across < 0.36, across < 0.7], [0.14, -0.02], -0.18) + tone
            tones += 0.22 * (0.5 - down) + 0.14 * ((face.x + face.y + seed * 3) % 7 == 0)
            tones[0] = np.maximum(tones[0], tone + 0.34 - 0.2 * across[0])
        else:
            tones = tone + 0.22 - 0.3 * (across + down) / 2
        tones += 0.08 * (chance(face.x, face.y, seed=face.seed + seed) - 0.5)
        face.fill(ramp, tones, glow=glow)

    return painter


def moss(amount: float = 0.3, *, ramp: Ramp = ramps.MOSS, hang: float = 4, seed: int = 0) -> Painter:
    """Moss over what is painted already, thicker on top, hanging down over upper edges.

    ``amount`` is about the share of an upright face it covers. ``hang`` is how far it hangs down, in pixels.
    """

    def painter(face: Face) -> None:
        patches = 0.72 * face.noise(4.2, seed=seed + 11) + 0.28 * face.noise(1.9, seed=seed + 12)
        # smooth noise keeps to the middle; this makes every value about equally common
        even = 1 / (1 + np.exp(-(patches - 0.5) / 0.075))
        where = even < amount + 0.35 * max(face.normal[1], 0)
        if face.upright and hang > 0:
            first = face.places[:1] * (1, 0, 1)
            length = noise_at(first / 2.6, seed=face.seed + seed + 13) * 1.5 - 0.35
            where |= face.y < np.round(length * hang * (0.5 + amount))
            loose = chance(
                *np.moveaxis(np.floor(face.places * 2).astype(int), -1, 0), seed=face.seed + seed + 14
            )
            for row in range(1, face.height):  # strands run on down
                where[row] |= where[row - 1] & (loose[row] > 0.84)
        drawn = drop_specks(np.where(where[..., None], 255, (0, 0, 0, 255)).astype(np.uint8), 5)
        where = drawn[..., 0] > 0
        if not where.any():
            return
        padded = np.pad(where, 1)
        above, below = padded[:-2, 1:-1], padded[2:, 1:-1]
        under = ~where & above
        face.tones = np.where(under, face.tones - 0.16, face.tones)
        tones = 0.5 + 0.4 * (face.noise(1.4, seed=seed + 15) - 0.5) + 0.14 * ~above - 0.2 * ~below
        tones += 0.12 * (chance(face.x, face.y, seed=face.seed + seed + 16) - 0.5)
        face.cover(where, ramp, tones)

    return painter


def crack(
    points: Sequence[tuple[float, float]],
    *,
    on: str = "front",
    inside: Ramp | None = None,
    glow: float = 0.8,
    seed: int = 0,
) -> Painter:
    """A crack along ``points``, in pixels from the upper left of the face ``on``, with a lit lower edge.

    With ``inside`` something shines out of it, in that ramp and with a dark rim.
    """

    def painter(face: Face) -> None:
        if face.name != on:
            return
        line = np.zeros((face.height, face.width), bool)
        for (x, y), (next_x, next_y) in itertools.pairwise(points):
            steps = int(max(abs(next_x - x), abs(next_y - y)) * 2) + 1
            for share in np.linspace(0, 1, steps):
                column, row = round(x + (next_x - x) * share), round(y + (next_y - y) * share)
                if 0 <= column < face.width and 0 <= row < face.height:
                    line[row, column] = True
        padded = np.pad(line, 1)
        beside = padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
        dark = line if inside is None else (line | beside)
        lip = np.pad(dark, ((1, 0), (0, 0)))[:-1] & ~dark
        grain = chance(face.x, face.y, seed=face.seed + seed)
        face.tones = np.where(lip, face.tones + 0.1, face.tones)
        face.tones = np.where(dark, 0.1 + 0.12 * grain, face.tones)
        if inside is not None:
            face.cover(line, inside, 0.45 + 0.4 * grain, glow=glow)

    return painter


def pixels(
    rows: Sequence[str] | str,
    colors: Mapping[str, Color | float],
    *,
    at: tuple[int, int] = (0, 0),
    on: str = "front",
    glow: str = "",
) -> Painter:
    """Single pixels on the face ``on``, as text rows from ``at`` on: eyes, a mouth, a pattern.

    A letter stands for a colour, or for a tone from 0 to 1 of what is there. A dot or a space leaves the pixel, letters
    in ``glow`` keep their colour in the shade.
    """
    lines = rows.strip("\n").split("\n") if isinstance(rows, str) else list(rows)
    unknown = {letter for line in lines for letter in line} - set(colors) - {".", " "}
    if unknown:
        raise ValueError(f"no colour for {', '.join(sorted(unknown))}")

    def painter(face: Face) -> None:
        if face.name != on:
            return
        letters = np.full((face.height, face.width), ".", "U1")
        for row, line in enumerate(lines, at[1]):
            for column, letter in enumerate(line, at[0]):
                if 0 <= row < face.height and 0 <= column < face.width:
                    letters[row, column] = letter
        for letter, color in colors.items():
            where = letters == letter
            if isinstance(color, int | float):
                face.tones = np.where(where, color, face.tones)
            else:
                shades = np.array(rgb(color)) * np.linspace(0.35, 1, 6)[:, None]
                face.cover(where, np.round(shades).astype(np.uint8), 0.99, glow=float(letter in glow))

    return painter
