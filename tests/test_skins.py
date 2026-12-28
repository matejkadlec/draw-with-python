import numpy as np
import pytest

import dwp
from dwp import ramps
from dwp.minecraft import mobs, skins

PAINTERS = {
    "smooth": skins.smooth(ramps.STONE),
    "bricks": skins.bricks(ramps.STONE),
    "rubble": skins.rubble(ramps.STONE),
    "wood": skins.wood(ramps.WOOD),
    "crystal": skins.crystal(ramps.SAPPHIRE),
    "moss": [skins.smooth(ramps.STONE), skins.moss(0.3)],
    "crack": [skins.smooth(ramps.STONE), skins.crack([(1, 1), (5, 4), (4, 9)], inside=ramps.FIRE)],
}


def block(paint, size=(8, 10, 6), **options):
    model = mobs.Model((64, 64))
    model.bone("body").box((-size[0] / 2, 0, -size[2] / 2), size, paint=paint, **options)
    return model


def faces(model, seed=0):
    return {side.name: skins.Face(side, seed=seed) for side in model.sides()}


def test_all_painters(picture):
    drawn = []
    for paint in PAINTERS.values():
        model = block(paint)
        texture = skins.paint(model, seed=3)
        assert mobs.check(model, texture) == []
        drawn.append(mobs.view(model, texture, turn=35, tilt=25, scale=5))
    picture(np.concatenate(drawn, 1), "painters")


@pytest.mark.parametrize("name", PAINTERS)
def test_painting_repeats_and_seeds_differ(name):
    first, again = (skins.paint(block(PAINTERS[name]), seed=1) for _ in range(2))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, skins.paint(block(PAINTERS[name]), seed=2))


@pytest.mark.parametrize("size", [(1, 1, 1), (2, 1, 5), (0, 4, 4), (12, 1, 12), (3, 20, 3)])
@pytest.mark.parametrize("name", PAINTERS)
def test_boxes_of_any_size(name, size):
    model = block(PAINTERS[name], size)
    texture = skins.paint(model)
    assert mobs.check(model, texture) == []


def test_places_fit_the_corners():
    model = mobs.Model()
    model.bone("head", (0, 8, 0), rotation=(10, 40, -5)).box(
        (-3, 8, -2), (6, 4, 5), uv=(4, 7), rotation=(0, 20, 9)
    )
    for side in model.sides():
        face = skins.Face(side)
        assert (face.width, face.height) == tuple(np.ptp(side.uv, 0))
        # the middle of all pixels is the middle of the face, and the corner pixels are half a pixel from its corners
        assert np.allclose(face.places.mean((0, 1)), side.corners.mean(0))
        ends = face.places[[0, 0, -1, -1], [0, -1, -1, 0]]
        nearest = np.linalg.norm(side.corners[:, None] - ends[None], axis=-1).min(1)
        assert np.allclose(nearest, 0.5**0.5)
        assert np.allclose(face.normal @ (side.corners[1] - side.corners[0]), 0)


def test_the_texture_shows_what_was_painted_where():
    """A painter that colours by place: what is seen from a side has to be the colour of that side."""

    def by_place(face):
        face.fill(ramps.FIRE, 0.1)
        face.cover(face.places[..., 0] > 0, dwp.ramp("#0000ff", "#0000ff", steps=2), 0.5)

    model = block(by_place)
    texture = skins.paint(model, shade=0)
    right, left = (mobs.view(model, texture, turn=turn, tilt=0) for turn in (270, 90))
    middle = right.shape[0] // 2, right.shape[1] // 2
    assert right[middle][2] > right[middle][0]
    assert left[middle][2] < left[middle][0]
    front = mobs.view(model, texture, turn=0, tilt=0)  # seen from the front, its right is on the left
    assert front[middle[0], middle[1] - 12][2] > 100
    assert front[middle[0], middle[1] + 12][2] < 100


def test_patterns_go_on_round_the_corners():
    found = faces(block(None))
    assert found["front"].around[0, -1] + 1 == found["left"].around[0, 0]
    assert found["left"].around[0, -1] + 1 == found["back"].around[0, 0]
    assert found["back"].around[0, -1] + 1 == found["right"].around[0, 0]
    front, left = found["front"], found["left"]
    steps = np.linalg.norm(front.places[:, -1] - left.places[:, 0], axis=-1)
    assert np.allclose(steps, 0.5**0.5)
    # so noise changes about as little across the corner as inside a face
    across = np.mean([np.abs(front.noise(5, seed=n)[:, -1] - left.noise(5, seed=n)[:, 0]) for n in range(40)])
    inside = np.mean([np.abs(np.diff(front.noise(5, seed=n), axis=1)) for n in range(40)])
    assert across < 1.2 * inside


def test_straight_places_ignore_the_turn_of_the_box():
    turned = faces(block(None, rotation=(20, 30, 40)))["front"]
    still = faces(block(None))["front"]
    assert np.allclose(turned.straight, still.places)
    assert not np.allclose(turned.places, still.places)


def test_shade_is_darker_in_corners_and_low_down():
    def plain(face):
        face.fill(dwp.ramp("#000000", "#ffffff", steps=64), 0.7)

    model = mobs.Model((128, 128))
    floor = model.bone("body").box((-12, 0, -12), (24, 2, 24), paint=plain)
    model.bones["body"].box((-3, 2, -3), (6, 14, 6), paint=plain)
    texture = skins.paint(model)
    left, top = floor.uv
    slab = texture[top : top + 24, left + 24 : left + 48, 0].astype(int)  # the top face
    assert slab[12, 8] < slab[12, 1] - 15  # beside the pillar, and far from it
    pillar = model.boxes[1]
    column = texture[pillar.uv[1] + 6 : pillar.uv[1] + 20, pillar.uv[0] + 8, 0].astype(int)
    assert column[-1] < column[0] - 20
    unshaded = skins.paint(model, shade=0)
    assert len(np.unique(unshaded[unshaded[..., 3] > 0][:, 0])) == 1


def test_what_glows_keeps_its_color():
    def lamp(face):
        face.fill(ramps.FIRE, 0.99, glow=1)

    model = block(lamp)
    model.bones["body"].box((-7, 0, -7), (14, 1, 14), paint=skins.smooth(ramps.STONE))
    texture = skins.paint(model)
    left, top = model.boxes[0].uv
    assert (texture[top + 6 : top + 16, left : left + 28, :3] == ramps.FIRE[-1]).all()


def test_moss_covers_about_its_share():
    def share(amount):
        greens = []
        for seed in range(12):
            model = block(
                [skins.smooth(ramps.STONE), skins.moss(amount, hang=0, ramp=ramps.GRASS)], (16, 16, 12)
            )
            texture = skins.paint(model, seed=seed)
            front = texture[model.boxes[0].uv[1] + 12 :, model.boxes[0].uv[0] + 12 :][:16, :16].astype(int)
            greens.append((front[..., 1] > front[..., 2] + 20).mean())
        return np.mean(greens)

    few, some, much = (share(amount) for amount in (0.05, 0.3, 0.7))
    assert few < 0.12
    assert some == pytest.approx(0.33, abs=0.12)
    assert much == pytest.approx(0.73, abs=0.12)


def test_pixels_lie_where_they_should():
    rows = """
r.
.b
"""
    model = block(
        [skins.smooth(ramps.STONE), skins.pixels(rows, {"r": "#ff0000", "b": 0.0}, at=(2, 3), glow="r")]
    )
    texture = skins.paint(model)
    left, top = model.boxes[0].uv
    front = texture[top + 6 :, left + 6 :]
    assert front[3, 2].tolist() == [255, 0, 0, 255]
    assert (texture[..., :3] == (255, 0, 0)).all(-1).sum() == 1
    assert (front[4, 3, :3] == ramps.STONE[0]).all()
    with pytest.raises(ValueError, match="no colour for x"):
        skins.pixels(["rx"], {"r": "#ff0000"})


def test_boxes_without_paint_stay_empty_and_places_are_kept():
    model = block(skins.smooth(ramps.STONE), uv=(10, 20))
    model.bones["body"].box((0, 10, 0), (2, 2, 2))
    texture = skins.paint(model)
    assert model.boxes[0].uv == (10, 20)
    assert model.boxes[1].uv is not None
    assert (texture[..., 3] > 0).sum() == 2 * (8 * 10 + 6 * 10 + 8 * 6)


def test_a_flat_box_can_have_an_outline():
    def leaf(face):
        face.fill(ramps.LEAVES, 0.5)
        face.cut(face.y > face.x)

    model = block(leaf, (6, 6, 0))
    texture = skins.paint(model)
    assert (texture[..., 3] > 0).sum() == 2 * 21
