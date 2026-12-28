"""Sixteen block tiles of 16 x 16 pixels, drawn with ``dwp.minecraft.tiles``.

Run it with ``uv run python examples/tiles.py``. It also writes ``out/tiles.png``, a review sheet with walls of them.
"""

from pathlib import Path

import numpy as np

import dwp
from dwp import ramps
from dwp.minecraft import tiles


def stone_bricks(seed):
    return tiles.bricks(seed=seed, ramp=ramps.STONE, rows=2, columns=1)


TILES = {
    "stone": tiles.stone(seed=3),
    "cobble": tiles.cobble(seed=3),
    "stone bricks": stone_bricks(8),
    "mossy bricks": tiles.with_moss(stone_bricks(3), seed=3),
    "cracked stone": tiles.with_cracks(tiles.stone(seed=3), seed=6),
    "sapphire ore": tiles.with_ore(tiles.stone(seed=8), ramps.SAPPHIRE, seed=4),
    "ruby ore": tiles.with_ore(tiles.stone(seed=5, ramp=ramps.SLATE), ramps.RUBY, seed=5),
    "iron block": tiles.metal(seed=3),
    "bricks": tiles.bricks(seed=3, mortar="#b8a898"),
    "planks": tiles.planks(seed=3),
    "bark": tiles.bark(seed=3),
    "log end": tiles.log_end(seed=8),
    "leaves": tiles.leaves(seed=3),
    "grass": tiles.grass(seed=8),
    "grass side": tiles.grass_side(seed=8),
    "sand": tiles.sand(seed=3),
}


def overview():
    pictures = list(TILES.values())
    return np.concatenate([np.concatenate(pictures[start : start + 8], 1) for start in (0, 8)], 0)


if __name__ == "__main__":
    print(dwp.save(overview(), Path(__file__).with_name("tiles.png")))
    dwp.sheet(list(TILES.values()), "out/tiles.png", list(TILES), columns=8)
