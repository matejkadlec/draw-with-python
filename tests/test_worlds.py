import numpy as np
import pytest

import dwp
from dwp.minecraft import tiles, worlds


def plain(color, size=16):
    return dwp.blank(size, size, color)


def small(width=5, height=5, depth=5):
    world = worlds.World(width, height, depth)
    world.kind("stone", plain("#808080"))
    world.kind("glass", dwp.sprite(["ww", "w."], {"w": "#ffffff"}).repeat(8, 0).repeat(8, 1))
    return world


def faces(world):
    """How many faces look each way."""
    normals = world.quads().normals.round().astype(int)
    return {name: int((normals == ahead).all(1).sum()) for name, ahead in worlds._AHEAD.items()}


def test_a_block_shows_all_faces_but_its_bottom_on_the_ground():
    world = small()
    world.fill("stone", (2, 2, 2), (2, 2, 2))
    assert faces(world) == dict.fromkeys(worlds._AHEAD, 1)
    world.fill("", (2, 2, 2), (2, 2, 2))
    assert len(world.quads()) == 0
    world.fill("stone", (2, 0, 2), (2, 0, 2))
    assert faces(world)["bottom"] == 0


def test_hidden_faces_are_left_out():
    world = small()
    world.fill("stone", (1, 1, 1), (3, 3, 3))
    assert faces(world) == dict.fromkeys(worlds._AHEAD, 9)


def test_blocks_with_holes_hide_nothing_but_their_own_kind():
    world = small()
    world.fill("glass", (1, 1, 1), (2, 1, 1))
    world.fill("stone", (1, 0, 1), (2, 0, 1))
    seen = faces(world)
    assert seen["left"] == seen["right"] == 2  # none between both glass blocks
    assert seen["top"] == 4  # stone under glass can be seen


def test_faces_look_outward():
    world = small()
    world.fill("stone", (2, 2, 2), (2, 2, 2))
    world.part("stone", (1, 1, 1), (0.5, 0.5, 0.5))
    quads = world.quads()
    middle = np.array([[2.5, 2.5, 2.5]] * 6 + [[1.25, 1.25, 1.25]] * 6)
    assert ((quads.corners.mean(1) - middle) * quads.normals).sum(1).min() > 0.2


def test_every_face_shows_its_own_tile():
    world = worlds.World(1, 1, 1)
    world.kind("other", plain("#123456"))
    world.kind("die", plain("#ff0000"), plain("#00ff00"), plain("#0000ff"))
    world.fill("die", (0, 0, 0), (0, 0, 0))
    world.part("die", (0, 0, 0), (1, 1, 1))
    texture, quads = world.texture(), world.quads()
    for normal, uv in zip(quads.normals.round(), quads.uv, strict=True):
        x, y = uv.mean(0).astype(int)
        expected = "#ff0000" if normal[1] > 0 else "#0000ff" if normal[1] < 0 else "#00ff00"
        assert dwp.to_hex(texture[y, x, :3]) == expected
        assert np.ptp(uv, 0).tolist() == [16, 16]


def test_corners_and_roofs_are_darker():
    world = small(7, 7, 7)
    world.fill("stone", (0, 0, 0), (6, 0, 6))
    open_ground = world.quads()
    assert np.allclose(open_ground.shade[open_ground.normals[:, 1] > 0.5], 1)
    world.fill("stone", (3, 1, 0), (3, 3, 6))
    with_wall = world.quads()
    ground = (with_wall.normals[:, 1] > 0.5) & (with_wall.corners[..., 1].max(1) == 1)
    beside = ground & (with_wall.corners[..., 0].max(1) == 3)
    assert with_wall.shade[beside].min() < 0.7
    assert with_wall.shade[ground & ~beside & (with_wall.corners[..., 0].max(1) < 3)].min() == pytest.approx(
        1
    )
    world.fill("stone", (0, 5, 0), (6, 5, 6))
    under = world.quads()
    middle = (under.normals[:, 1] > 0.5) & (under.corners.mean(1).round(2) == [1.5, 1, 3.5]).all(1)
    assert under.shade[middle].max() < 0.95


def test_land_follows_the_heights():
    world = worlds.World(6, 12, 4)
    for name, color in (("grass", "#00ff00"), ("dirt", "#804020"), ("stone", "#808080")):
        world.kind(name, plain(color))
    heights = np.arange(24).reshape(4, 6) % 9 + 1
    world.land(heights, "grass", "dirt", "stone", soil=2)
    for z in range(4):
        for x in range(6):
            level = heights[z, x]
            column = world.blocks[x, :, z]
            assert world.ground(x, z) == level + 1
            assert column[level] == world.number("grass")
            assert (column[max(level - 2, 0) : level] == world.number("dirt")).all()
            assert (column[: max(level - 2, 0)] == world.number("stone")).all()
    with pytest.raises(ValueError, match=r"heights is \(6, 4\)|heights is"):
        world.land(heights.T, "grass", "dirt", "stone")


def test_trees_stand_on_the_ground_and_stay_inside():
    world = worlds.World(9, 14, 9)
    for name in ("stone", "log", "leaves"):
        world.kind(name, plain("#808080"))
    world.fill("stone", (0, 0, 0), (8, 2, 8))
    world.tree(0, 4, "log", "leaves", seed=3)
    assert (world.blocks[0, 3:7, 4] == world.number("log")).all()
    assert (world.blocks == world.number("leaves")).sum() > 15
    assert (world.blocks[:, :3] == world.number("stone")).all()


def test_fill_takes_any_order_and_stays_inside():
    world = small()
    world.fill("stone", (3, 9, 1), (-4, 3, 1))
    assert (world.blocks > 0).sum() == 4 * 2


def test_mistakes_are_named():
    world = small()
    with pytest.raises(ValueError, match="no block 'dirt', only stone, glass"):
        world.fill("dirt", (0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError, match="already"):
        world.kind("stone", plain("#ffffff"))
    with pytest.raises(ValueError, match="one size"):
        world.kind("fine", plain("#ffffff", 32))
    with pytest.raises(ValueError, match="not square"):
        worlds.World(2, 2, 2).kind("board", dwp.blank(16, 8, "#ffffff"))
    empty = worlds.World(2, 2, 2)
    assert len(empty.quads()) == 0
    assert worlds.view(empty, 8, 8, target=(0, 0, 0)).shape == (8, 8, 4)


def test_plants_and_parts_show_their_picture():
    world = small()
    world.fill("stone", (0, 0, 0), (4, 0, 4))
    flower = dwp.sprite(["r.", ".r"], {"r": "#ff0000"}).repeat(8, 0).repeat(8, 1)
    world.plant(flower, 2, 2)
    drawn = worlds.view(world, 60, 60, target=(2.5, 1.5, 2.5), across=6, tilt=5)
    assert ((drawn[..., 0] > 200) & (drawn[..., 1] < 40)).sum() > 20
    world.plant(flower, 1, 1)
    assert world.texture().shape == (2 * 16 + 16, 48, 4)  # one picture for both flowers
    half = small()
    half.part("stone", (1, 0, 1), (1, 0.5, 1))
    corners = half.quads().corners
    assert corners.reshape(-1, 3).max(0).tolist() == [2, 0.5, 2]


def test_air_makes_far_things_pale():
    world = small(3, 3, 40)
    world.fill("stone", (0, 0, 0), (2, 0, 39))
    options = {"target": (1.5, 1, 30), "across": 8, "distance": 20, "turn": 0, "tilt": 10}
    clear, hazy = (
        worlds.view(world, 80, 60, air=air, **options)[..., :3].astype(int) for air in (None, "#ffffff")
    )
    column = 40
    drawn = np.flatnonzero(clear[:, column].any(-1))
    gain = hazy[drawn, column, 0] - clear[drawn, column, 0]
    assert gain[2] > 40
    assert gain[-1] == 0


def test_sky(picture):
    drawn = worlds.sky(200, 90, seed=3)
    assert drawn.shape == (90, 200, 4)
    assert (drawn[..., 3] == 255).all()
    plain_sky = worlds.sky(200, 90, clouds=0)
    assert len(np.unique(plain_sky.reshape(-1, 4), axis=0)) == len(worlds.DAY)
    picture(drawn, "sky")


def test_a_small_world(picture):
    world = worlds.World(12, 10, 12)
    world.kind("grass", tiles.grass(seed=8), tiles.grass_side(seed=8), tiles.dirt(seed=8))
    world.kind("dirt", tiles.dirt(seed=8))
    world.kind("stone", tiles.stone(seed=3))
    world.kind("log", tiles.log_end(seed=8), tiles.bark(seed=3))
    world.kind("leaves", tiles.leaves(seed=3, gaps=0.15))
    world.land(1 + 3 * dwp.noise(12, 12, 6, seed=5), "grass", "dirt", "stone")
    world.tree(7, 6, "log", "leaves", tall=3, seed=2)
    world.part("stone", (2, world.ground(2, 8), 8), (1, 0.5, 2))
    options = {"target": (6, 3.5, 6), "across": 18, "tilt": 25}
    drawn = worlds.view(world, 160, 120, background=worlds.sky(160, 120, seed=5), **options)
    picture(drawn, "small-world")
