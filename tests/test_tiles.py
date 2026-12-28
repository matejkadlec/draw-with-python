import numpy as np
import pytest

import dwp
from dwp import ramps
from dwp.minecraft import tiles

DRAWN = {
    "stone": tiles.stone,
    "cobble": tiles.cobble,
    "bricks": tiles.bricks,
    "planks": tiles.planks,
    "dirt": tiles.dirt,
    "grass": tiles.grass,
    "leaves": tiles.leaves,
    "bark": tiles.bark,
    "log_end": tiles.log_end,
    "sand": tiles.sand,
    "metal": tiles.metal,
    "ore": lambda **options: tiles.with_ore(tiles.stone(**options), ramps.RUBY, options["seed"]),
    "moss": lambda **options: tiles.with_moss(tiles.stone(**options), options["seed"]),
    "cracks": lambda **options: tiles.with_cracks(tiles.stone(**options), options["seed"]),
}


@pytest.mark.parametrize("size", [16, 32])
@pytest.mark.parametrize("name", DRAWN)
def test_tiles_join_themselves(name, size):
    for seed in range(6):
        assert dwp.check(DRAWN[name](size=size, seed=seed), size, tile=True) == [], f"seed {seed}"


@pytest.mark.parametrize("name", DRAWN)
def test_seeds_give_variants_that_repeat(name):
    first, again, other = (DRAWN[name](size=16, seed=seed) for seed in (1, 1, 2))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize("name", ["stone", "cobble", "bricks", "planks", "leaves", "bark", "sand", "metal"])
def test_tiles_stay_in_their_ramp(name):
    drawn = DRAWN[name](size=16, seed=4, ramp=ramps.GOLD)
    assert dwp.check(drawn, 16, ramps.GOLD) == []


def test_grass_side_hangs_over_what_is_below():
    side = tiles.grass_side(seed=2, below=dwp.blank(16, 16, "#804020"))
    green = side[..., 1].astype(int) > side[..., 0]
    assert green[0].all()
    assert not green[8:].any()


def test_leaves_can_have_gaps():
    drawn = tiles.leaves(seed=1, gaps=0.2)
    assert 0.02 < (drawn[..., 3] == 0).mean() < 0.35


def test_moss_covers_its_share():
    plain = tiles.stone(seed=1)
    green = lambda picture: (picture[..., 1].astype(int) > picture[..., 2] + 20).mean()  # noqa: E731
    assert green(plain) == 0
    assert green(tiles.with_moss(plain, amount=0.3)) == pytest.approx(0.3, abs=0.03)


def test_variants():
    assert len(tiles.variants(tiles.stone, range(3), ramp=ramps.SLATE)) == 3
