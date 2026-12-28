"""Tiles for blocks and materials, 16 x 16 unless told otherwise. All of them join themselves on every side.

Every function draws one variant per ``seed``; try a few and pick with a sheet. The ``ramp`` changes the material: grey
bricks become sandstone with another ramp. Keep the contrast low: what looks lively on one tile is noise on a wall.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import numpy as np
from numpy.typing import NDArray

from dwp import ramps
from dwp.color import Color, Ramp, rgb
from dwp.fields import Field, cells, chance, noise
from dwp.image import Picture
from dwp.pixel import drop_specks
from dwp.scene import Quads, Scene
from dwp.tone import colorize, light, spread


def _even(tones: Field, amount: float = 0.7) -> Field:
    """Take out wide light and dark areas, which would show as a pattern on a wall."""
    size = tones.shape[0]
    spots = np.fft.fft2(tones)
    rows, columns = np.fft.fftfreq(size) * size, np.fft.fftfreq(tones.shape[1]) * tones.shape[1]
    wide = np.hypot(rows[:, None], columns[None]) < 1.6
    wide[0, 0] = False
    return np.fft.ifft2(np.where(wide, spots * (1 - amount), spots)).real


def _calm(tones: Field, ramp: Ramp, smallest: int = 2) -> Picture:
    """Colours for tones, without specks, joining across the edges."""
    return drop_specks(colorize(tones, ramp), smallest, seamless=True)


def _parts(size: int, count: int, what: str, least: int) -> int:
    """How large every part is when ``count`` of them share the size."""
    if count < 1 or size % count or size // count < least:
        fits = [
            str(number) for number in range(1, size + 1) if size % number == 0 and size // number >= least
        ]
        raise ValueError(f"{count} {what} don't fit into {size} pixels; {', '.join(fits) or 'no number'} do")
    return size // count


def _grid(size: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    y, x = np.mgrid[0:size, 0:size]
    return x, y


def stone(size: int = 16, *, seed: int = 0, ramp: Ramp = ramps.STONE) -> Picture:
    """Raw stone: soft layers lying flat, with a few short cracks between them."""
    layers = noise(size, size, (size / 2, size / 6), seed=seed, octaves=2)
    grit = noise(size, size, size / 8, seed=seed + 11)
    tones = _even(0.7 * spread(layers) + 0.3 * grit)
    relief = light(tones, angle=100, strength=0.9)
    return _calm(spread(tones + relief, 0.2, 0.86), ramp)


def cobble(size: int = 16, *, seed: int = 0, ramp: Ramp = ramps.STONE, across: int = 3) -> Picture:
    """Rounded stones laid close together, about ``across`` of them side by side."""
    stones = cells(size, size, (size / across, size / (across + 1)), seed=seed, jitter=0.7)
    swell = np.clip(stones.edge / (size / across * 0.45), 0, 1)
    heights = np.sqrt(1 - (1 - swell) ** 2)
    tones = 0.54 + 0.24 * (chance(stones.index, seed=seed + 1) - 0.5)
    tones += light(heights, strength=0.5) + 0.2 * (noise(size, size, size / 6, seed=seed + 2) - 0.5)
    tones = np.where(stones.edge < size / 32, 0.1, tones)
    return _calm(np.clip(tones, 0.02, 0.92), ramp, 3)


def bricks(
    size: int = 16,
    *,
    seed: int = 0,
    ramp: Ramp = ramps.CLAY,
    rows: int = 4,
    columns: int = 2,
    mortar: Color | None = None,
    wear: float = 0.5,
) -> Picture:
    """Bricks in ``rows``, every second row shifted by half a brick. An even number of
    rows goes on in the same way over many tiles.

    ``mortar`` is the colour of the joints; without it they take the ramp's darkest. ``wear`` chips corners and
    roughens the faces: 0 is new, 1 is a ruin.
    """
    x, y = _grid(size)
    tall, wide = _parts(size, rows, "rows", 2), _parts(size, columns, "columns", 4)
    row = y // tall
    shifted = (x + (row % 2) * (wide // 2)) % size
    column = shifted // wide
    in_x, in_y = shifted % wide, y % tall
    joint = (in_y == tall - 1) | (in_x == wide - 1)
    tones = 0.52 + 0.26 * (chance(column, row, seed=seed) - 0.5)
    tones += np.where(in_y == 0, 0.17, 0) + np.where(in_x == 0, 0.08, 0)
    tones -= np.where(in_y == tall - 2, 0.12, 0) + np.where(in_x == wide - 2, 0.07, 0)
    tones += (0.16 + 0.2 * wear) * (noise(size, size, size / 5, seed=seed + 3, octaves=2) - 0.5)
    corner = ((in_x == 0) | (in_x == wide - 2)) & ((in_y == 0) | (in_y == tall - 2))
    chipped = corner & (chance(x, y, seed=seed + 5) < 0.55 * wear)
    picture = _calm(np.clip(tones, 0.18, 0.98), ramp)
    dark = rgb(mortar) if mortar is not None else tuple(int(part) for part in ramp[0])
    picture[joint | chipped] = (*dark, 255)
    return picture


def planks(size: int = 16, *, seed: int = 0, ramp: Ramp = ramps.WOOD, boards: int = 4) -> Picture:
    """Boards lying flat with their grain, each ending somewhere else, with nails at the ends."""
    x, y = _grid(size)
    tall = _parts(size, boards, "boards", 2)
    board, in_y = y // tall, y % tall
    # the ends are spread over the width, in an order that changes with the seed
    order = np.argsort(chance(np.arange(boards), 1, seed=seed))
    start = (order * size / boards + 2 * chance(np.arange(boards), 3, seed=seed)).astype(int)[board]
    along = (x - start) % size
    grain = np.zeros((size, size))
    for index in range(boards):  # each board's grain comes from another part of the noise
        lines = noise(size, size, (size / 1.6, 1.6), seed=seed + 31 * index)
        grain = np.where(board == index, np.take_along_axis(lines, along, 1), grain)
    tones = 0.58 + 0.2 * (chance(board, 2, seed=seed) - 0.5) + 0.36 * (grain - 0.5)
    tones += np.where(in_y == 0, 0.1, 0) - np.where(in_y == tall - 1, 0.32, 0)
    tones = np.where((along == size - 1) & (in_y < tall - 1), 0.2, tones)
    nail = ((along == 1) | (along == size - 3)) & (in_y == (tall - 1) // 2)
    return colorize(np.clip(np.where(nail, 0.24, tones), 0.04, 0.96), ramp)


def dirt(size: int = 16, *, seed: int = 0, ramp: Ramp = ramps.DIRT, pebbles: float = 0.5) -> Picture:
    """Loose earth in clumps, with small pebbles; ``pebbles`` from 0 (none) to 1 (many)."""
    clumps = 0.65 * noise(size, size, size / 5, seed=seed, octaves=2) + 0.35 * noise(
        size, size, size / 8, seed=seed + 7
    )
    tones = _even(spread(clumps, 0.12, 0.8))
    tones += light(tones, strength=0.5)
    picture = _calm(np.clip(tones, 0.02, 0.85), ramp)
    x, y = _grid(size)
    spot = (x % 3 == 1) & (y % 3 == 1) & (chance(x // 3, y // 3, seed=seed + 9) < 0.28 * pebbles)
    picture[spot] = (*ramp[-1], 255)
    picture[np.roll(spot, 1, 0)] = (*ramp[0], 255)
    return picture


def grass(size: int = 16, *, seed: int = 0, ramp: Ramp = ramps.GRASS) -> Picture:
    """A meadow from above: short blades in tufts, light at their tips."""
    ground = _even(noise(size, size, size / 4, seed=seed, octaves=2))
    tones = 0.42 + 0.35 * (ground - 0.5)
    count = size * size // 9
    for blade in range(count):
        place = chance([blade] * 4, [0, 1, 2, 3], seed=seed + 13)
        left, top = int(place[0] * size), int(place[1] * size)
        bright = 0.12 + 0.2 * place[2]
        tones[top, left] += bright
        tones[(top + 1) % size, left] += bright * 0.4
        tones[(top + 2) % size, (left + (place[3] < 0.5)) % size] -= 0.12
    return colorize(np.clip(tones, 0.02, 0.98), ramp)


def grass_side(
    size: int = 16, *, seed: int = 0, ramp: Ramp = ramps.GRASS, below: Picture | None = None
) -> Picture:
    """The side of a grass block: turf that hangs over ``below``, which is dirt unless given."""
    picture = dirt(size, seed=seed) if below is None else below.copy()
    turf = grass(size, seed=seed + 1, ramp=ramp)
    _, y = _grid(size)
    hang = np.round(size * (0.16 + 0.2 * noise(size, 1, size / 6, seed=seed + 2, octaves=2)[0]))
    hang += (chance(np.arange(size), 5, seed=seed) < 0.3).astype(int)
    covered = y < hang[None]
    tip = covered & ~np.roll(covered, -1, 0) & (y > 0)
    below_turf = ~covered & np.roll(covered, 1, 0) & (y > 0)
    picture[covered] = turf[covered]
    picture[tip] = (*ramp[1], 255)
    picture[below_turf, :3] = (picture[below_turf, :3] * 0.62).astype(np.uint8)
    return picture


def leaves(size: int = 16, *, seed: int = 0, ramp: Ramp = ramps.LEAVES, gaps: float = 0.0) -> Picture:
    """Foliage: small leaves over dark depth. ``gaps`` makes the deepest places see-through, 0.15 is a good share."""
    leaf = cells(size, size, size / 6, seed=seed, jitter=1)
    depth = chance(leaf.index, seed=seed + 1)
    swell = np.clip(leaf.edge / 1.4, 0, 1)
    tones = 0.12 + 0.62 * depth + light(swell, strength=0.35) + 0.12 * (swell - 0.5)
    tones += 0.2 * (_even(noise(size, size, size / 3, seed=seed + 2)) - 0.5)
    picture = _calm(np.clip(tones, 0, 0.98), ramp)
    if gaps > 0:
        deepest = np.quantile(chance(np.unique(leaf.index), seed=seed + 1), min(gaps * 1.4, 1))
        hole = (depth < deepest) & (swell > 0.3)
        picture[hole] = 0
    return picture


def bark(size: int = 16, *, seed: int = 0, ramp: Ramp = ramps.WOOD) -> Picture:
    """The side of a log: ridges that run up and down."""
    x, y = _grid(size)
    bend = np.round(1.6 * (noise(size, size, (size, size / 2), seed=seed + 4) - 0.5)).astype(int)
    ridge = noise(size, size, (size / 6, size / 1.5), seed=seed, octaves=2)
    ridge = ridge[y, (x + bend) % size]
    tones = spread(ridge, 0.05, 0.8) + light(ridge, angle=180, strength=0.7)
    split = noise(size, size, (size / 5, size / 5), seed=seed + 8)
    tones = np.where(split > np.quantile(split, 0.94), 0.05, tones)
    return _calm(np.clip(tones, 0, 0.92), ramp)


def log_end(
    size: int = 16, *, seed: int = 0, ramp: Ramp = ramps.PALE_WOOD, bark_ramp: Ramp = ramps.WOOD
) -> Picture:
    """The cut end of a log: rings inside a border of bark."""
    x, y = _grid(size)
    middle = (size - 1) / 2
    away = np.maximum(np.abs(x - middle), np.abs(y - middle)) * 0.6 + np.hypot(x - middle, y - middle) * 0.4
    away += 1.2 * (noise(size, size, size / 3, seed=seed) - 0.5)
    ring = (np.floor(away * 16 / size) % 2 == 0).astype(float)
    tones = 0.5 + 0.22 * ring + 0.16 * (chance(x, y, seed=seed) - 0.5) - 0.02 * away
    picture = _calm(np.clip(tones, 0.1, 0.95), ramp)
    edge = (x == 0) | (y == 0) | (x == size - 1) | (y == size - 1)
    picture[edge] = bark(size, seed=seed, ramp=bark_ramp)[edge]
    return picture


def sand(size: int = 16, *, seed: int = 0, ramp: Ramp = ramps.SAND) -> Picture:
    """Fine sand with low ripples."""
    ripple = noise(size, size, (size / 2, size / 6), seed=seed, octaves=1)
    fine = noise(size, size, size / 8, seed=seed + 3)
    tones = 0.62 + 0.3 * (_even(ripple) - 0.5) + 0.16 * (fine - 0.5) + light(ripple, angle=110, strength=0.35)
    return _calm(np.clip(tones, 0.2, 0.98), ramp)


def metal(size: int = 16, *, seed: int = 0, ramp: Ramp = ramps.IRON, plates: int = 1) -> Picture:
    """A block of cast metal: ``plates`` x ``plates`` plates with a raised rim and rivets."""
    x, y = _grid(size)
    side = _parts(size, plates, "plates", 5)
    in_x, in_y = x % side, y % side
    from_edge = np.minimum(np.minimum(in_x, side - 1 - in_x), np.minimum(in_y, side - 1 - in_y))
    lit = in_x + in_y < side - 1
    sheen = 0.09 * np.sin((x + y) / size * 2 * np.pi * 2 + 1) + 0.1 * (
        noise(size, size, (size / 2, 2), seed=seed) - 0.5
    )
    tones = 0.6 + sheen
    tones = np.where(from_edge == 0, np.where(lit, 0.8, 0.12), tones)
    tones = np.where(from_edge == 2, np.where(lit, 0.32, 0.9), tones)
    if side >= 12:
        rivet = ((in_x == 4) | (in_x == side - 5)) & ((in_y == 4) | (in_y == side - 5))
        tones = np.where(rivet, 0.97, tones)
        tones = np.where(np.roll(rivet, (1, 1), (0, 1)), 0.2, tones)
    return colorize(np.clip(tones, 0.02, 0.98), ramp)


# ---- what goes over another tile


def _apart(count: int, width: int, height: int, seed: int) -> list[tuple[float, float]]:
    """Places that keep away from each other, across the tile's edges too."""
    size = np.array([width, height])
    places: list[tuple[float, float]] = []
    for index in range(count):
        tries = np.stack([chance(index, np.arange(24), side, seed=seed) for side in (1, 2)], -1) * size
        best = 0
        if places:
            away = np.abs(tries[:, None] - np.array(places)[None])
            away = np.minimum(away, size - away)
            best = int(np.hypot(away[..., 0], away[..., 1]).min(1).argmax())
        places.append((float(tries[best, 0]), float(tries[best, 1])))
    return places


def with_ore(
    tile: Picture, ore: Ramp, *, seed: int = 0, lumps: int = 5, edge: Color | None = None
) -> Picture:
    """Lumps of ``ore`` set into a tile, lit from the upper left, with a dark ``edge`` below and right of them."""
    height, width = tile.shape[:2]
    y, x = np.mgrid[0:height, 0:width]
    tones = np.full((height, width), -1.0)
    for index, (middle_x, middle_y) in enumerate(_apart(lumps, width, height, seed)):
        turn, large = chance(index, [5, 6], seed=seed)
        dx = (x + 0.5 - middle_x + width / 2) % width - width / 2
        dy = (y + 0.5 - middle_y + height / 2) % height - height / 2
        along = dx * np.cos(turn * np.pi) + dy * np.sin(turn * np.pi)
        away = dy * np.cos(turn * np.pi) - dx * np.sin(turn * np.pi)
        radius = min(width, height) / 16 * (1.6 + 1.0 * large)
        inside = np.abs(along) / (radius * 1.25) + np.abs(away) / (radius * 0.95) < 1.05
        tones = np.where(inside, 0.52 - (dx + dy) / radius * 0.3, tones)
    solid = tones > -1
    picture = tile.copy()
    shadow = np.roll(solid, (1, 1), (0, 1)) & ~solid
    if edge is None:
        picture[shadow, :3] = (picture[shadow, :3] * 0.6).astype(np.uint8)
    else:
        picture[shadow] = (*rgb(edge), 255)
    picture[solid] = colorize(np.clip(tones, 0, 0.99), ore)[solid]
    return picture


def with_moss(tile: Picture, *, seed: int = 0, amount: float = 0.35, ramp: Ramp = ramps.MOSS) -> Picture:
    """Moss in patches, sooner in the dark places. ``amount`` is the share of the tile it covers."""
    height, width = tile.shape[:2]
    size = min(width, height)
    dark = tile[..., :3].astype(float).sum(-1)
    field = noise(width, height, size / 4, seed=seed, octaves=2) + 0.22 * (dark < np.quantile(dark, 0.3))
    grown = field > np.quantile(field, 1 - amount) if amount < 1 else np.ones((height, width), bool)
    tones = 0.25 + 0.6 * noise(width, height, size / 6, seed=seed + 4, octaves=2) + light(field, strength=0.6)
    picture = tile.copy()
    picture[grown] = _calm(np.clip(tones, 0.1, 0.95), ramp)[grown]
    rim = np.roll(grown, 1, 0) & ~grown
    picture[rim, :3] = (picture[rim, :3] * 0.7).astype(np.uint8)
    return picture


def with_cracks(tile: Picture, *, seed: int = 0, count: int = 2, color: Color | None = None) -> Picture:
    """Cracks that wander over the tile, dark with a light lower edge."""
    height, width = tile.shape[:2]
    line = np.zeros((height, width), bool)
    for crack, (x, y) in enumerate(_apart(count, width, height, seed)):
        heading = float(chance(crack, 3, seed=seed)) * 2 * np.pi
        for step in range(int(min(width, height) * 0.62)):
            line[math.floor(y) % height, math.floor(x) % width] = True
            heading += (float(chance(crack, step, seed=seed + 2)) - 0.5) * 1.3
            next_x, next_y = x + math.cos(heading), y + math.sin(heading)
            if math.floor(next_x) != math.floor(x) and math.floor(next_y) != math.floor(y):
                line[math.floor(y) % height, math.floor(next_x) % width] = True  # no gaps at the corners
            x, y = next_x, next_y
    picture = tile.copy()
    lit = np.roll(line, 1, 0) & ~line
    picture[lit, :3] = np.minimum(255, picture[lit, :3] * 1.14).astype(np.uint8)
    if color is None:
        picture[line, :3] = (picture[line, :3] * 0.5).astype(np.uint8)
    else:
        picture[line] = (*rgb(color), 255)
    return picture


def as_block(
    top: Picture,
    side: Picture | None = None,
    front: Picture | None = None,
    *,
    size: int = 96,
    turn: float = 45,
) -> Picture:
    """The tiles on a block, seen from above at a corner: its front to the left, its side to the right.

    Without a ``side`` all faces show ``top``, without a ``front`` it shows ``side``. For looking at tiles, not a texture.
    """
    side = top if side is None else side
    front = side if front is None else front
    scene = Scene(size, size, scale=size / 1.62, turn=turn, tilt=30)
    a, b = -0.5, 0.5
    faces = (
        (top, 1.0, [(a, b, a), (b, b, a), (b, b, b), (a, b, b)]),
        (front, 0.8, [(a, b, b), (b, b, b), (b, a, b), (a, a, b)]),
        (side, 0.62, [(b, b, b), (b, b, a), (b, a, a), (b, a, b)]),
    )
    for picture, brightness, corners in faces:
        height, width = picture.shape[:2]
        uv = [[(0, 0), (width, 0), (width, height), (0, height)]]
        scene.add(Quads([corners], uv, np.full((1, 4), brightness)), picture)
    return scene.picture()


def variants(draw: Callable[..., Picture], seeds: Iterable[int], **options: object) -> list[Picture]:
    """The same tile with several seeds, to pick from on a sheet."""
    return [draw(seed=seed, **options) for seed in seeds]
