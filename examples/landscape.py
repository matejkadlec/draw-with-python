"""A valley with a lake on a clear day, and the Stumpkeeper on a hill above it.

Run it with ``uv run python examples/landscape.py``. It writes ``landscape.png`` beside this file.
"""

import importlib.util
from pathlib import Path

import numpy as np

import dwp
from dwp import ramps
from dwp.minecraft import skins, tiles, worlds

HERE = Path(__file__).parent
WATER = dwp.ramp("#1c4a78", "#2f70a8", "#5a9ccc", "#a8d8ee", steps=6)
GRASS = {"g": "#4f7a34", "G": "#77a448", "l": "#a6ca68"}
TUFT = """
................
......G.........
...l..G....l....
...G..g...G.....
..G...gG..G..l..
..g.G.gg.g..G...
...gG..g.gG.g...
"""
FLOWER = """
......ff........
.....fyyf.......
.....fyyf.......
......ff........
.......g........
....G..g..G.....
.....g.g.g......
"""


def water(size=16):
    waves = dwp.noise(size, size, (8, 2.5), seed=7, octaves=2)
    return dwp.drop_specks(dwp.colorize(dwp.spread(waves, 0.2, 0.7), WATER), 3, seamless=True)


def valley():
    world = worlds.World(120, 48, 110)
    grass, dirt = tiles.grass(seed=8), tiles.dirt(seed=8)
    world.kind("grass", grass, tiles.grass_side(seed=8), dirt)
    world.kind("dirt", dirt)
    world.kind("stone", tiles.stone(seed=3))
    world.kind("ore", tiles.with_ore(tiles.stone(seed=3), ramps.COPPER, seed=4))
    world.kind("sand", tiles.sand(seed=3))
    world.kind("water", water())
    world.kind("log", tiles.log_end(seed=8), tiles.bark(seed=3))
    world.kind("leaves", tiles.leaves(seed=3))

    z, x = np.mgrid[0:110, 0:120]
    hills = dwp.noise(120, 110, 26, seed=11, octaves=3, seamless=False)
    rough = dwp.noise(120, 110, 9, seed=3, octaves=2, seamless=False)
    away = np.clip((58 - z) / 50, 0, 1)
    lake = np.exp(-(((x - 70) / 19) ** 2) - ((z - 72) / 11) ** 2)
    peak = np.exp(-(((x - 36) / 17) ** 2) - ((z - 12) / 15) ** 2) + 0.7 * np.exp(
        -(((x - 88) / 13) ** 2) - ((z - 16) / 12) ** 2
    )
    heights = (
        8
        + 5 * (hills - 0.5)
        + 4 * (rough - 0.5) * (0.4 + away)
        + 7 * away * hills
        + 14 * peak * (0.5 + rough)
    )
    knoll = np.exp(-(((x - 58) / 7) ** 2) - ((z - 84) / 6) ** 2)  # close to the viewer
    heights = np.clip(heights - 9 * lake + 6.4 * knoll, 1, 46)
    world.land(heights, "grass", "dirt", "stone")

    level = 5
    tops = np.round(heights).astype(int).T
    for column in np.argwhere(tops <= level + 1):
        a, b = column
        world.fill("sand", (a, tops[a, b], b), (a, tops[a, b], b))
        if tops[a, b] < level:
            world.fill("water", (a, tops[a, b] + 1, b), (a, level, b))
    steep = np.argwhere(tops >= 19 + 5 * dwp.chance(np.arange(120)[:, None], np.arange(110)[None], seed=1))
    for a, b in steep:
        world.fill("stone", (a, tops[a, b] - 3, b), (a, tops[a, b], b))
    rock = (world.blocks == world.number("stone")) & (
        dwp.chance(*np.indices(world.blocks.shape), seed=2) > 0.985
    )
    world.blocks[rock] = world.number("ore")

    free = lambda a, b: world.blocks[a, world.ground(a, b) - 1, b] == world.number("grass")  # noqa: E731
    for index in range(90):
        a, b = (dwp.chance(index, np.arange(2), seed=6) * np.array([116, 88]) + 2).astype(int)
        if free(a, b) and world.ground(a, b) < 22 and not (34 < a < 70 and b > 58):
            world.tree(a, b, "log", "leaves", tall=4 + index % 3, seed=index)
    tuft, flower = dwp.sprite(TUFT, GRASS), dwp.sprite(FLOWER, {**GRASS, "f": "#f2f0ff", "y": "#f4b83c"})
    for a, b in np.argwhere(dwp.grain(110, 120, seed=9) > 0.82):
        if free(a, b) and b > 34:
            world.plant(flower if (a * 7 + b * 3) % 6 == 0 else tuft, a, b)
    return world


def stumpkeeper():
    spec = importlib.util.spec_from_file_location("mob", HERE / "mob.py")
    mob = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mob)
    model = mob.stumpkeeper()
    texture = skins.paint(model)
    quads = model.quads(mob.POSES["walks"]).lit(lambda normals: 0.75 + 0.25 * normals[:, 1])
    return quads.scaled(1 / 16), texture


def landscape(width=960, height=540):
    world = valley()
    quads, texture = stumpkeeper()
    place = 57, 85
    walker = quads.moved(turn=160).moved(place[0] + 0.5, world.ground(*place), place[1] + 0.5)
    return worlds.view(
        world,
        width,
        height,
        target=(61, 15.5, 62),
        across=43,
        distance=52,
        turn=8,
        tilt=9,
        background=worlds.sky(width, height, clouds=0.22, seed=5),
        air="#c4e0f6",
        clear=1.0,
        also=[(walker, texture)],
    )


if __name__ == "__main__":
    print(dwp.save(landscape(), HERE / "landscape.png"))
