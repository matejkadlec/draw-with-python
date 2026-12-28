"""A mob of our own: the Stumpkeeper, an old tree stump that walks the woods at night with its lantern.

Run it with ``uv run python examples/mob.py``. It writes ``mob.png``, the texture ``stumpkeeper.png`` and the model
``stumpkeeper.geo.json`` beside this file, and ``out/mob.png``, a sheet with the mob from all sides.
"""

from pathlib import Path

import numpy as np

import dwp
from dwp import ramps
from dwp.minecraft import mobs, skins

HERE = Path(__file__).parent
CAP = dwp.ramp("#4a1420", "#a83a34", "#e07850", "#f8c08c", steps=6)
FLAME = dwp.ramp("#c86410", "#f8a830", "#ffe078", "#fffbe0", steps=5)
FACE = """
.nnn...nnn.
.ddd...ddd.
.dyd...dyd.
.ddd...ddd.
...........
.o.......o.
.kk.....kk.
..kkkkkkk..
"""


def leaf(face):
    """A flat leaf; what is outside its outline is cut away."""
    across, down = (face.x + 0.5) / face.width - 0.5, (face.y + 0.5) / face.height
    face.fill(ramps.LEAVES, 0.75 - 0.35 * down - 0.5 * np.abs(across) + 0.25 * (np.abs(across) < 0.1))
    face.cut(np.abs(across) > 0.52 * np.sin(np.pi * np.clip(down, 0.08, 1)) ** 0.7)


def lantern(face):
    """A metal frame round a flame."""
    face.fill(ramps.IRON, 0.35 + 0.2 * (face.y == 0))
    if face.upright:
        glass = (face.x > 0) & (face.x < face.width - 1) & (face.y > 0) & (face.y < face.height - 1)
        height = np.abs(face.x - (face.width - 1) / 2) * 0.16 + face.y / face.height * 0.25
        face.cover(glass, FLAME, 0.95 - height, glow=1)


def spots(face):
    """Pale spots on a mushroom's cap."""
    face.cover(dwp.chance(face.x, face.y, face.around, seed=5) > 0.86, ramps.BONE, 0.85)


def stumpkeeper():
    model = mobs.Model((64, 64), "geometry.stumpkeeper")
    bark = skins.wood(ramps.WOOD, seed=2)
    root = [skins.wood(ramps.WOOD, tone=0.44, seed=4), skins.moss(0.03, hang=2, seed=4)]
    mushroom = [skins.smooth(CAP, tone=0.6, rim=0.8), spots]
    stalk = skins.smooth(ramps.BONE, tone=0.6)

    body = model.bone("body", (0, 7, 0))
    colors = {"n": 0.14, "d": "#140c08", "y": "#ffd860", "o": 0.75, "k": "#1c100a"}
    face = skins.pixels(FACE, colors, at=(1, 4), glow="y")
    body.box((-6.5, 6, -5.5), (13, 14, 11), paint=[bark, skins.moss(0.08, hang=4, seed=21), face])
    body.box(
        (-1, 12.5, -7.5), (2, 2, 3), rotation=(-12, 0, 0), paint=skins.wood(ramps.WOOD, tone=0.62, seed=9)
    )
    body.box((-7.5, 16.4, 1), (3, 5, 5), rotation=(0, 0, 9), paint=[bark, skins.moss(0.3, seed=6)])

    # what grows on it
    body.box((3, 20, -3), (2, 3, 2), paint=stalk)
    body.box((1.5, 22.5, -4.5), (5, 2, 5), paint=mushroom)
    body.box((0.2, 20, 1.3), (1, 2, 1), paint=stalk)
    body.box((-0.8, 21.5, 0.3), (3, 1, 3), paint=mushroom)
    body.box((-3.5, 19.5, -1.5), (1, 5, 1), rotation=(0, 0, 8), paint=skins.wood(ramps.MOSS, seed=1))
    for tilt, turn in ((58, 10), (-46, -14)):
        body.box((-5, 24, -1), (4, 6, 0), rotation=(0, turn, tilt), pivot=(-3, 24.2, -1), paint=leaf)

    right = model.bone("right_arm", (-7, 15, 0), parent="body")
    right.box((-9.5, 6.5, -1.5), (3, 10, 3), rotation=(0, 0, 6), pivot=(-7.5, 15, 0), paint=root)
    right.box((-9.8, 5.4, -5), (3, 3, 6), rotation=(8, 0, 4), paint=root)
    right.box((-8.8, 4.6, -5), (1, 2, 1), paint=skins.smooth(ramps.IRON, tone=0.4))
    right.box((-10.3, 0.4, -6.5), (4, 5, 4), paint=lantern)
    left = model.bone("left_arm", (7, 15, 0), parent="body")
    left.box((6.5, 7, -1.5), (3, 9, 3), rotation=(0, 0, -8), pivot=(7.5, 15, 0), paint=root)
    left.box((8, 3.4, -1), (2, 5, 2), rotation=(-14, 0, 4), paint=root)
    left.box((9.6, 9, -0.5), (3, 1, 1), rotation=(0, 0, -35), paint=root)

    for name, side in (("right_leg", -1), ("left_leg", 1)):
        leg = model.bone(name, (3.5 * side, 7, 0), parent="body")
        leg.box((3.5 * side - 2, 1.5, -1.5), (4, 5, 4), paint=root)
        leg.box((3.5 * side - 2.5, 0, -4), (5, 2, 6), paint=root)
        leg.box((4.9 * side - 1, 0.2, 1.4), (2, 1, 3), rotation=(0, 24 * side, 0), paint=root)
    return model


POSES = {
    "walks": {
        "left_leg": (24, 0, 0),
        "right_leg": (-24, 0, 0),
        "left_arm": (-18, 0, 0),
        "right_arm": (12, 0, 0),
    },
    "looks closer": {
        "body": (10, 0, 0),
        "right_arm": (-70, 0, 0),
        "left_leg": (-10, 0, 0),
        "right_leg": (-10, 0, 0),
    },
}


def overview(model, texture):
    """The mob from the front, from behind and with its lantern raised."""
    views = [(28, None), (205, None), (34, POSES["looks closer"])]
    drawn = [dwp.trim(mobs.view(model, texture, turn=turn, scale=5, pose=pose)) for turn, pose in views]
    gap, height = 24, max(view.shape[0] for view in drawn)
    result = dwp.blank(sum(view.shape[1] + gap for view in drawn) - gap, height)
    left = 0
    for view in drawn:
        result = dwp.paste(result, view, left, height - view.shape[0])
        left += view.shape[1] + gap
    return result


if __name__ == "__main__":
    model = stumpkeeper()
    texture = skins.paint(model)
    print(dwp.save(texture, HERE / "stumpkeeper.png"))
    print(model.save(HERE / "stumpkeeper.geo.json"))
    print(dwp.save(overview(model, texture), HERE / "mob.png"))
    mobs.sheet(model, texture, "out/mob.png", poses=POSES)
    for problem in mobs.check(model, texture):
        print(problem)
