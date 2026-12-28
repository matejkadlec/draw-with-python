import numpy as np
import pytest

import dwp
from dwp import fields


def test_chance_is_the_same_everywhere():
    # written down once: these numbers may not change, or every seeded picture would
    assert np.round(dwp.chance([0, 1, -7], seed=1), 6).tolist() == [0.940445, 0.741321, 0.75394]


def test_chance_is_even():
    values = dwp.grain(128, 128, seed=5)
    assert values.min() >= 0
    assert values.max() < 1
    assert np.histogram(values, 8, (0, 1))[0] / values.size == pytest.approx([1 / 8] * 8, abs=0.01)


def column_steps(field):
    """The average step from every column to the next; the last one goes across the seam."""
    return np.abs(np.roll(field, -1, 1) - field).mean(0)


@pytest.mark.parametrize("size", [3, 4, 5.3, (8, 2)])
def test_seamless_noise_joins_itself(size):
    fields = [dwp.noise(16, 16, size, seed=seed, octaves=2) for seed in range(60)]
    for turned in (fields, [field.T for field in fields]):
        average = np.mean([column_steps(field) for field in turned], 0)
        assert average[-1] <= average[:-1].max() * 1.15


def test_noise_is_never_one_plain_value():
    for size in (11, 16, 40):
        assert np.ptp(dwp.noise(16, 16, size, seed=1)) > 0.05


def test_noise_repeats_after_its_period():
    points = np.stack(np.mgrid[0:3:0.3, 0:4:0.3], -1)
    assert dwp.noise_at(points + np.array([3, 4]), seed=7, period=(3, 4)) == pytest.approx(
        dwp.noise_at(points, seed=7, period=(3, 4))
    )


def test_seeds_differ_and_repeat():
    assert np.array_equal(dwp.noise(16, 16, seed=1), dwp.noise(16, 16, seed=1))
    assert not np.array_equal(dwp.noise(16, 16, seed=1), dwp.noise(16, 16, seed=2))


def test_cells_cover_everything():
    found = dwp.cells(32, 32, 8, seed=1)
    assert set(np.unique(found.index)) == set(range(16))
    assert found.edge.min() >= 0
    average = column_steps(found.edge)
    assert average[-1] <= average[:-1].max() * 1.15


def test_colorize_uses_the_whole_ramp():
    ramp = dwp.ramp("#000000", "#808080", "#ffffff")
    drawn = dwp.colorize(
        np.array([[-1.0, 0.0, 0.5, 1.0, 2.0]]), ramp, where=np.array([[1, 1, 1, 1, 0]], bool)
    )
    assert drawn[0, :, 0].tolist() == [0, 0, 128, 255, 255]
    assert drawn[0, :, 3].tolist() == [255, 255, 255, 255, 0]


def test_light_comes_from_the_upper_left():
    y, x = np.mgrid[0:9, 0:9]
    hill = np.clip(1 - np.hypot(x - 4, y - 4) / 4, 0, 1)
    shade = dwp.light(hill)
    assert shade[2, 2] > 0 > shade[6, 6]
    assert shade[4, 4] == pytest.approx(0, abs=1e-9)
    assert dwp.light(hill, angle=0)[4, 6] > 0


def test_hollows_are_deep_places():
    ground = np.ones((7, 7))
    ground[3, 3] = 0
    deep = dwp.hollows(ground)
    assert deep.argmax() == 3 * 7 + 3
    assert deep[0, 0] == 0


def test_spread():
    assert dwp.spread(np.array([[2.0, 3.0, 4.0]]), 0.1, 0.9)[0].tolist() == pytest.approx([0.1, 0.5, 0.9])
    assert dwp.spread(np.ones((2, 2))).tolist() == [[0.5, 0.5]] * 2


def test_reference_pictures(picture):
    stones = dwp.cells(48, 48, 12, seed=4)
    heights = np.clip(stones.edge / 4, 0, 1)
    tones = 0.45 + 0.25 * (dwp.chance(stones.index, seed=2) - 0.5) + dwp.light(heights, strength=0.8)
    tones += 0.18 * (dwp.noise(48, 48, 4, seed=7, octaves=2) - 0.5) - 0.7 * dwp.hollows(heights)
    picture(dwp.colorize(tones, dwp.ramps.STONE), "core-cobbles")
    bands = np.tile(np.linspace(0, 1, 64), (8, 1))
    rows = [
        dwp.colorize(bands, getattr(dwp.ramps, name)) for name in ("STEEL", "GOLD", "FIRE", "ICE", "GRASS")
    ]
    rows.append(dwp.colorize(bands, dwp.ramps.ICE, dither=1))
    picture(np.concatenate(rows), "core-ramps")


@pytest.mark.parametrize("size", [(3, 9), 2.5, 12])
@pytest.mark.parametrize("seamless", [True, False])
def test_cells_miss_no_center(size, seamless, monkeypatch):
    """Looking only at the centres around a block gives the same as looking at all of them."""
    quick = dwp.cells(40, 36, size, seed=3, jitter=1, seamless=seamless)
    everything = fields._nearest_cells
    monkeypatch.setattr(
        fields, "_nearest_cells", lambda pixels, centers, reach: everything(pixels, centers, 1e9)
    )
    slow = dwp.cells(40, 36, size, seed=3, jitter=1, seamless=seamless)
    assert np.array_equal(quick.index, slow.index)
    assert np.allclose(quick.edge, slow.edge)
