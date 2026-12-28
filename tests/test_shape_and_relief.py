import numpy as np
import pytest

import dwp
from dwp import Along, Around


def painted(draw, width=16, height=16):
    canvas = dwp.Canvas(width, height)
    draw(canvas)
    return canvas.average()


def test_rectangle_covers_exactly_its_pixels():
    tones, cover = painted(lambda c: c.rectangle(2, 3, 5, 4, 0.6))
    assert cover[3:7, 2:7] == pytest.approx(1)
    assert cover.sum() == pytest.approx(20)
    assert tones[4, 4] == pytest.approx(0.6)


def test_circle_has_its_area():
    _, cover = painted(lambda c: c.circle(8, 8, 6, 1))
    assert cover.sum() == pytest.approx(np.pi * 36, rel=0.02)


def test_holes_stay_open():
    _, cover = painted(lambda c: c.polygon(dwp.arc(8, 8, 6), 1, holes=[dwp.arc(8, 8, 3)]))
    assert cover[8, 8] == 0
    assert cover[8, 3] == pytest.approx(1)


def test_later_shapes_lie_on_top():
    def draw(c):
        c.rectangle(0, 0, 16, 16, 0.2)
        c.rectangle(0, 0, 8, 16, 0.9)

    tones, _ = painted(draw)
    assert (tones[0, 0], tones[0, 15]) == pytest.approx((0.9, 0.2))


def test_tones_along_and_around():
    tones, _ = painted(lambda c: c.rectangle(0, 0, 16, 16, Along((0, 0), (16, 0), [0, 1, 0])))
    assert tones[5, 7:9] == pytest.approx([0.94, 0.94], abs=0.01)
    assert tones[5, 0] == pytest.approx(tones[5, 15], abs=1e-6)
    tones, _ = painted(lambda c: c.rectangle(0, 0, 16, 16, Around(8, 8, 8, [1, 0])))
    assert tones[8, 8] > 0.85
    assert tones[0, 0] == 0


def test_line_gets_thinner():
    _, cover = painted(lambda c: c.line([(2, 8), (14, 8)], (6, 1), 1))
    assert cover[:, 3].sum() == pytest.approx(5.5, abs=0.3)
    assert cover[:, 12].sum() == pytest.approx(1.6, abs=0.3)


def test_moved_places_turns_and_mirrors():
    def corner(c):
        c.rectangle(0, 0, 2, 2, 1)

    def draw(c):
        with c.moved(4, 6):
            corner(c)

    assert painted(draw)[1][6:8, 4:6].sum() == pytest.approx(4)

    def turned(c):
        with c.moved(turn=90, about=(8, 8)):
            corner(c)

    assert painted(turned)[1][14:16, 0:2].sum() == pytest.approx(
        4
    )  # counterclockwise: upper left to lower left

    def mirrored(c):
        with c.moved(size=(-1, 1), about=(8, 8)):
            c.rectangle(0, 0, 2, 2, Along((0, 0), (2, 0), [0, 1]))

    tones, cover = painted(mirrored)
    assert cover[0:2, 14:16].sum() == pytest.approx(4)
    assert tones[0, 14] > tones[0, 15]


def test_moves_end_with_their_block():
    canvas = dwp.Canvas(4, 4)
    with pytest.raises(RuntimeError), canvas.moved(2, 2):
        raise RuntimeError
    canvas.rectangle(0, 0, 1, 1, 1)
    assert canvas.average()[1][0, 0] == 1


def test_smooth_goes_through_its_points():
    points = [(0, 0), (5, 3), (9, 0)]
    curve = np.array(dwp.smooth(points))
    for point in points:
        assert np.hypot(*(curve - point).T).min() < 1e-9
    assert len(dwp.smooth(points, closed=True)) == 36


def test_bezier_and_arc_start_and_end_where_they_should():
    curve = dwp.bezier((1, 2), (3, 0), (5, 0), (7, 2))
    assert curve[0] == (1, 2)
    assert curve[-1] == pytest.approx((7, 2))
    assert dwp.arc(0, 0, 2, 0, 90)[-1] == pytest.approx((0, -2))


def test_relief_uses_only_its_ramp_and_edge():
    drawn = dwp.relief(16, 16, lambda c: c.circle(8, 8, 5, 0.5), dwp.ramps.GOLD, "#102030", swell=4)
    solid = drawn[drawn[..., 3] > 0][:, :3]
    allowed = {tuple(color) for color in dwp.ramps.GOLD.tolist()} | {(16, 32, 48)}
    assert {tuple(color) for color in solid.tolist()} <= allowed
    assert set(np.unique(drawn[..., 3])) == {0, 255}
    brightness = drawn[..., :3].sum(-1).astype(int)
    assert brightness[5, 5] > brightness[10, 10]
