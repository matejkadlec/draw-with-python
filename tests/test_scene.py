import numpy as np
import pytest

import dwp
from dwp import scene as scenes
from dwp.minecraft import tiles

RED, GREEN, BLUE, WHITE = (np.array(c, np.uint8) for c in ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255,) * 3))
WAYS = [False] if scenes._raster_fast is None else [False, True]


def flag():
    """Four colours: red upper left, green upper right, blue lower left, white lower right."""
    picture = dwp.blank(2, 2)
    picture[0, 0, :3], picture[0, 1, :3], picture[1, 0, :3], picture[1, 1, :3] = RED, GREEN, BLUE, WHITE
    picture[..., 3] = 255
    return picture


def upright(size=8, z=0.0, shade=None):
    """A square that faces the viewer."""
    half = size / 2
    corners = [[(-half, half, z), (half, half, z), (half, -half, z), (-half, -half, z)]]
    return dwp.Quads(corners, [[(0, 0), (2, 0), (2, 2), (0, 2)]], shade)


@pytest.fixture(params=WAYS, ids=lambda fast: "numba" if fast else "numpy")
def fast(request):
    return request.param


def test_the_texture_lies_the_right_way_round(fast):
    scene = dwp.Scene(8, 8, fast=fast)
    scene.add(upright(), flag())
    assert np.array_equal(scene.picture(), dwp.scale(flag(), 4))


def test_a_face_smaller_than_the_picture_leaves_it_see_through(fast):
    scene = dwp.Scene(16, 12, fast=fast)
    scene.add(upright(), flag())
    picture = scene.picture()
    assert np.array_equal(dwp.trim(picture), dwp.scale(flag(), 4))
    assert (picture[..., 3] > 0).sum() == 64


@pytest.mark.parametrize("order", [1, -1])
def test_the_nearer_face_hides_the_farther_one(fast, order):
    faces = [(upright(8, z=0), "#0000ff"), (upright(4, z=3), "#ff0000")][::order]
    for distance in (None, 40):
        scene = dwp.Scene(8, 8, distance=distance, fast=fast)
        for quads, color in faces:
            scene.add(quads, dwp.blank(2, 2, color))
        assert scene.picture()[4, 4].tolist() == [255, 0, 0, 255]
        assert scene.picture()[0, 0].tolist() == [0, 0, 255, 255]


def test_of_two_faces_in_one_place_the_first_stays(fast):
    scene = dwp.Scene(8, 8, turn=30, tilt=20, distance=30, fast=fast)
    scene.add(upright(), dwp.blank(2, 2, "#ff0000"))
    before = scene.picture()
    scene.add(upright(), dwp.blank(2, 2, "#0000ff"))
    assert np.array_equal(scene.picture(), before)


def test_holes_show_what_is_behind(fast):
    window = flag()
    window[0, 0, 3] = 0
    scene = dwp.Scene(8, 8, fast=fast)
    scene.add(upright(z=1), window)
    scene.add(upright(z=0), dwp.blank(2, 2, "#808080"))
    assert scene.picture()[1, 1].tolist() == [128, 128, 128, 255]
    assert scene.picture()[1, 6].tolist() == [0, 255, 0, 255]


def test_the_camera_walks_round():
    def color_seen(**camera):
        scene = dwp.Scene(9, 9, **camera)
        a, b = -4, 4
        sides = {
            "#ff0000": [(a, b, b), (b, b, b), (b, a, b), (a, a, b)],  # front
            "#00ff00": [(b, b, b), (b, b, a), (b, a, a), (b, a, b)],  # right
            "#0000ff": [(b, b, a), (a, b, a), (a, a, a), (b, a, a)],  # back
            "#ffffff": [(a, b, a), (b, b, a), (b, b, b), (a, b, b)],  # top
        }
        for color, corners in sides.items():
            scene.add(dwp.Quads([corners], [[(0, 0), (2, 0), (2, 2), (0, 2)]]), dwp.blank(2, 2, color))
        return dwp.to_hex(scene.picture()[4, 4, :3])

    assert color_seen() == "#ff0000"
    assert color_seen(turn=90) == "#00ff00"
    assert color_seen(turn=180, distance=50) == "#0000ff"
    assert color_seen(tilt=90) == "#ffffff"


def test_far_things_are_smaller_only_with_a_distance():
    def width_of(z, **camera):
        scene = dwp.Scene(40, 40, scale=2, **camera)
        scene.add(upright(8, z), flag())
        return dwp.trim(scene.picture()).shape[1]

    assert width_of(0) == width_of(-20) == 16
    assert width_of(0, distance=20) == 16
    assert width_of(-20, distance=20) == 8


def test_texture_is_not_bent_by_the_distance():
    """Half of the texture is half of the face in space, so its nearer half is wider on the picture."""
    floor = dwp.Quads([[(-4, 0, -8), (4, 0, -8), (4, 0, 8), (-4, 0, 8)]], [[(0, 0), (2, 0), (2, 2), (0, 2)]])
    scene = dwp.Scene(60, 60, scale=3, tilt=30, distance=16)
    scene.add(floor, flag())
    _, middle = scene.place(0, 0, 0)
    column = scene.picture()[:, 28]
    seen = np.flatnonzero(column[:, 3] == 255)
    assert column[int(middle) - 2, :3].tolist() == RED.tolist()
    assert column[int(middle) + 2, :3].tolist() == BLUE.tolist()
    assert seen[-1] - middle > 1.3 * (middle - seen[0])


def test_what_reaches_behind_the_camera_is_left_out(fast):
    scene = dwp.Scene(8, 8, distance=10, fast=fast)
    scene.add(upright(z=12), flag())
    scene.add(upright(z=9.9), flag())
    assert not scene.picture().any()


def test_shade_and_light():
    scene = dwp.Scene(8, 8)
    scene.add(upright(shade=[[1, 0, 0, 1]]), dwp.blank(2, 2, "#ffffff"))
    row = scene.picture()[4, :, 0].astype(int)
    assert row[0] > 235
    assert row[-1] < 20
    assert (np.diff(row) < 0).all()
    lit = upright().lit(lambda normals: 0.5 + 0.5 * normals[:, 2])
    assert np.allclose(lit.shade, 1)
    assert np.allclose(upright().moved(turn=180).lit(lambda normals: 0.5 + 0.5 * normals[:, 2]).shade, 0)


def test_moved():
    turned = upright().moved(1, 2, 3, turn=90)
    assert np.allclose(turned.normals, [[1, 0, 0]])
    assert np.allclose(turned.corners[0, 0], [1, 6, 7])


def test_faces_that_touch_leave_no_gap(fast):
    """A folded sheet of many faces, from an odd angle: every pixel inside is covered."""
    x = np.linspace(-6, 6, 14)
    z = np.sin(x)
    corners = [
        [(a, 5, c), (b, 5, d), (b, -5, d), (a, -5, c)]
        for a, b, c, d in zip(x[:-1], x[1:], z[:-1], z[1:], strict=True)
    ]
    sheet = dwp.Quads(corners, [[(0, 0), (2, 0), (2, 2), (0, 2)]] * 13)
    scene = dwp.Scene(64, 64, scale=4.3, turn=17, tilt=23, distance=60, fast=fast)
    scene.add(sheet, dwp.blank(2, 2, "#ff0000"))
    solid = scene.picture()[..., 3] == 255
    for row in solid[24:40]:  # away from the wavy upper and lower edge
        inside = np.flatnonzero(row)
        assert len(inside) > 40
        assert row[inside[0] : inside[-1]].all()


@pytest.mark.skipif(scenes._raster_fast is None, reason="numba is not installed")
@pytest.mark.parametrize("distance", [None, 900])
def test_both_renderers_draw_the_same(distance):
    random = np.random.default_rng(5)
    middle = random.uniform(-60, 60, (400, 1, 3))
    arms = random.uniform(-14, 14, (400, 2, 3))
    corners = np.concatenate([middle - arms[:, :1], middle + arms[:, 1:], middle + arms[:, :1]], 1)
    corners = np.concatenate([corners, middle - arms[:, 1:]], 1)
    quads = dwp.Quads(
        corners, [[(0, 0), (16, 0), (16, 16), (0, 16)]] * 400, random.uniform(0.3, 1.2, (400, 4))
    )
    pictures = []
    for fast in (False, True):
        scene = dwp.Scene(160, 120, turn=25, tilt=35, distance=distance, fast=fast)
        scene.add(quads, tiles.leaves(seed=2, gaps=0.2))
        pictures.append(scene.picture())
    assert dwp.changed(*pictures).mean() < 0.005


def test_a_batch_of_any_size_draws_the_same(monkeypatch):
    def draw():
        scene = dwp.Scene(40, 40, scale=4, turn=20, tilt=30, distance=50, fast=False)
        scene.add(dwp.join_quads([upright(8, z) for z in (-2, 0, 2)]), flag())
        return scene.picture()

    whole = draw()
    monkeypatch.setattr(scenes._raster, "AT_ONCE", 50)
    assert np.array_equal(draw(), whole)


def test_wrong_shapes_are_named():
    with pytest.raises(ValueError, match="n x 4 x 3"):
        dwp.Quads(np.zeros((2, 3, 3)), np.zeros((2, 4, 2)))
    with pytest.raises(ValueError, match="2 faces"):
        dwp.Quads(np.zeros((2, 4, 3)), np.zeros((1, 4, 2)))
    with pytest.raises(ValueError, match="distance"):
        dwp.Scene(4, 4, distance=0)
    empty = dwp.Scene(4, 4)
    empty.add(dwp.join_quads([]), flag())
    assert not empty.picture().any()


def test_asking_for_numba_without_it(monkeypatch):
    monkeypatch.setattr(scenes, "_raster_fast", None)
    assert dwp.Scene(4, 4)._draw is scenes._raster.draw
    with pytest.raises(ImportError, match="fast"):
        dwp.Scene(4, 4, fast=True)


def test_tiles_on_a_block(picture):
    grass = tiles.as_block(tiles.grass(seed=8), tiles.grass_side(seed=8))
    crate = tiles.as_block(tiles.log_end(seed=8), tiles.bark(seed=3), tiles.metal(seed=3), size=80)
    assert grass.shape == (96, 96, 4)
    assert crate.shape == (80, 80, 4)
    for drawn in (grass, crate):
        rows, columns = np.nonzero(drawn[..., 3])
        assert rows.min() >= 1
        assert columns.min() >= 1
        assert np.ptp(rows) > drawn.shape[0] * 0.9
    picture(np.concatenate([grass, dwp.paste(dwp.blank(96, 96), crate, 8, 8)], 1), "blocks")
