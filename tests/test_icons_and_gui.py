import numpy as np
import pytest

import dwp
from dwp import ramps
from dwp.minecraft import gui, icons


def brightness(picture):
    return dwp.to_oklab(picture[..., :3])[..., 0]


@pytest.mark.parametrize("size", [16, 18, 22, 32])
def test_ground_is_bright_behind_the_subject(size):
    drawn = icons.ground(size, ramps.FIRE, rays=6, seed=1)
    assert dwp.check(drawn, size, palette=ramps.FIRE) == []
    light = brightness(drawn)
    middle = light[size // 2 - 2 : size // 2 + 2, size // 2 - 2 : size // 2 + 2].mean()
    assert middle > np.mean([light[0, 0], light[0, -1], light[-1, 0], light[-1, -1]]) + 0.1


def test_frame_adds_a_line_and_keeps_the_icon():
    icon = icons.ground(22, ramps.ICE)
    drawn = icons.framed(icon)
    assert drawn.shape == (24, 24, 4)
    assert np.array_equal(drawn[1:-1, 1:-1], icon)
    assert brightness(drawn)[0, 5] > brightness(drawn)[-1, 5]
    cut = icons.framed(icon, cut_corners=True)
    assert cut[0, 0, 3] == 0
    assert np.array_equal(cut[8:16, 8:16], drawn[8:16, 8:16])


def test_frame_leaves_a_see_through_icon_open():
    ball = dwp.relief(16, 16, lambda c: c.circle(8, 8, 5, 0.5), ramps.GOLD)
    for cut in (False, True):
        drawn = icons.framed(ball, cut_corners=cut)
        assert (drawn[..., 3] == 0).sum() > 100
        assert np.array_equal(drawn[5:13, 5:13], ball[4:12, 4:12])


@pytest.mark.parametrize("rays", [2, 3, 6, 10])
def test_no_pixel_lies_on_the_edge_of_a_ray(rays):
    # the edge has to be clear, or the smallest difference between two systems would turn pixels
    drawn = icons.ground(22, ramps.FIRE, rays=rays, clouds=0)
    moved = icons.ground(22, ramps.FIRE, rays=rays, clouds=0, middle=(11 + 1e-9, 11 - 1e-9))
    assert dwp.changed(drawn, moved).mean() < 0.005


def test_item_in_its_slot():
    item = dwp.blank(16, 16, "#ff0000")
    drawn = icons.in_slot(item, count=64)
    assert drawn.shape == (18, 18, 4)
    assert drawn[2, 2].tolist() == [255, 0, 0, 255]
    assert (drawn == (255, 255, 255, 255)).all(-1).any()
    with pytest.raises(ValueError, match="only digits"):
        icons.number("1a")


def test_stretch_keeps_corners():
    small = gui.ornate_frame(40, 40)
    large = gui.stretch(small, 100, 70, 14)
    assert large.shape == (70, 100, 4)
    for rows in (slice(0, 14), slice(-14, None)):
        for columns in (slice(0, 14), slice(-14, None)):
            assert np.array_equal(large[rows, columns], small[rows, columns])
    with pytest.raises(ValueError, match="too small"):
        gui.stretch(small, 20, 70, 14)


def test_window_is_closed_and_a_frame_is_open():
    assert dwp.check(gui.window(96, 64)) == []
    assert (gui.window(96, 64)[6:-6, 6:-6, 3] == 255).all()
    assert (gui.ornate_frame(96, 64)[12:-12, 12:-12, 3] == 0).all()


def test_parchment_is_darker_at_its_border():
    light = brightness(gui.parchment(80, 60, seed=2))
    assert light[20:40, 20:60].mean() > light[0].mean() + 0.05


def test_torn_parchment_loses_its_edge_only():
    torn = gui.parchment(80, 60, seed=2, torn=4)
    assert (torn[0, :, 3] == 0).mean() > 0.5
    assert (torn[6:-6, 6:-6, 3] == 255).all()


def test_active_tab_is_lighter_and_open_on_top():
    active, other = gui.tab(30, 18, active=True), gui.tab(30, 18, active=False)
    assert brightness(active)[8, 15] > brightness(other)[8, 15]
    assert brightness(active)[0, 15] > 0.5 > brightness(other)[0, 15]


def test_slot_is_sunken():
    light = brightness(gui.slot())
    assert light[0, 8] < light[-1, 8]
    assert light[1, 1] < light[12, 12]
