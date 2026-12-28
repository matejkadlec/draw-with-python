"""A title in block letters: DRAW in worked stone with gold round it, WITH PYTHON below in wood.

Run it with ``uv run python examples/title.py``. It writes ``title.png``, 1024 pixels wide, and ``title-small.png``, the
same 64 pixels wide, beside this file.
"""

from pathlib import Path

import numpy as np

import dwp
from dwp import letters, ramps
from dwp.minecraft import tiles

HERE = Path(__file__).parent


def front(shape, ramp, seed=0, tile=None):
    """A shape as a chiselled block; with a tile its pattern lies on the stone."""
    drawn = letters.bevel(shape, ramp, tone=0.55, vary=0.1, seed=seed)
    if tile is None:
        return drawn
    height, width = shape.shape
    pattern = dwp.tile(tile, width, height)[..., :3].astype(float)
    drawn[..., :3] = np.clip(drawn[..., :3] * (0.55 + 0.45 * pattern / pattern.mean()), 0, 255)
    return dwp.snap(drawn, ramp)


def title(width=1024):
    big = front(
        letters.write("DRAW", 34, weight=9, spacing=4),
        dwp.ramp("#2a1c10", "#8c5e20", "#e4b654", "#fff0c0", steps=8),
        3,
    )
    small = front(
        letters.write("WITH PYTHON", 13, weight=3, spacing=2), ramps.PALE_WOOD, 5, tiles.planks(seed=3)
    )
    scene = dwp.Scene(
        width, width * 7 // 16, target=(0, 23.5, 0), scale=width / 152, tilt=-13, distance=210, detail=3
    )
    for picture, depth, y, z in ((big, 16, 17, 0), (small, 7, 0, 4)):
        solid = dwp.extrude(picture, depth, back=0.5).lit(lambda n: 0.72 + 0.28 * n[:, 2] + 0.2 * n[:, 1])
        scene.add(solid.moved(-picture.shape[1] / 2, y, z), picture)
    drawn = scene.picture()
    for _ in range(max(width // 170, 1)):
        drawn = dwp.outline(drawn, "#140e12")
    return drawn


def small():
    """For 64 pixels it is drawn anew, flat and without the second line: scaled down it would only be a blur."""
    shape = letters.write("DRAW", 16, weight=4, spacing=1)
    drawn = letters.bevel(shape, dwp.ramp("#6a4418", "#e4b654", "#fff0c0", steps=5), vary=0)
    result = dwp.paste(dwp.blank(64, 20), drawn, (64 - drawn.shape[1]) // 2, 2)
    return dwp.outline(result, "#140e12")


if __name__ == "__main__":
    print(dwp.save(title(), HERE / "title.png"))
    print(dwp.save(small(), HERE / "title-small.png"))
