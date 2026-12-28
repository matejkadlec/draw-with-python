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
    "ore": lambda size, seed: tiles.with_ore(tiles.stone(size, seed=seed), ramps.RUBY, seed=seed),
    "moss": lambda size, seed: tiles.with_moss(tiles.stone(size, seed=seed), seed=seed),
    "cracks": lambda size, seed: tiles.with_cracks(tiles.stone(size, seed=seed), seed=seed),
}


def edge_strength(draw, size, seeds):
    """The average step across the edge, compared with the strongest average step inside, over many seeds.

    One tile says little: where a step is strong is chance. Over many, a seam stands out.
    """
    worst = 0
    pictures = [draw(size=size, seed=seed)[..., :3].astype(float) for seed in range(seeds)]
    for turn in ((0, 1, 2), (1, 0, 2)):
        steps = np.mean(
            [np.abs(np.roll(p.transpose(turn), -1, 1) - p.transpose(turn)).max(-1).mean(0) for p in pictures],
            0,
        )
        worst = max(worst, steps[-1] / steps[:-1].max())
    return worst


@pytest.mark.parametrize(
    "name", sorted(DRAWN.keys() - {"metal", "log_end"})
)  # these two have a border on purpose
def test_tiles_join_themselves(name):
    assert edge_strength(DRAWN[name], 16, 150) < 1.12


def test_the_test_above_would_see_a_seam():
    def broken(size, seed):
        return tiles.stone(size * 2, seed=seed)[:size, :size]

    assert edge_strength(broken, 16, 150) > 1.12


@pytest.mark.parametrize("name", DRAWN)
def test_seeds_give_variants_that_repeat(name):
    first, again, other = (DRAWN[name](size=16, seed=seed) for seed in (1, 1, 2))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize("name", DRAWN)
@pytest.mark.parametrize("size", [8, 32, 64])
def test_other_sizes(name, size):
    assert dwp.check(DRAWN[name](size=size, seed=np.int32(-3)), size) == []


@pytest.mark.parametrize(
    "name", ["stone", "cobble", "bricks", "planks", "leaves", "bark", "sand", "metal", "log_end"]
)
def test_tiles_stay_in_their_ramp(name):
    options = {"bark_ramp": ramps.GOLD} if name == "log_end" else {}
    assert dwp.check(DRAWN[name](16, seed=4, ramp=ramps.GOLD, **options), 16, palette=ramps.GOLD) == []


@pytest.mark.parametrize(
    ("draw", "options"),
    [
        (tiles.bricks, {"rows": 3}),
        (tiles.bricks, {"columns": 3}),
        (tiles.bricks, {"rows": 17}),
        (tiles.bricks, {"size": 18}),
        (tiles.planks, {"boards": 3}),
        (tiles.planks, {"boards": 0}),
        (tiles.metal, {"plates": 3}),
    ],
)
def test_parts_that_do_not_fit_are_refused(draw, options):
    with pytest.raises(ValueError, match=r"don't fit into \d+ pixels; [\d, ]+ do"):
        draw(**options)


def test_too_small_for_any_plate():
    with pytest.raises(ValueError, match="no number do"):
        tiles.metal(size=4)


@pytest.mark.parametrize("draw", [tiles.stone, tiles.cobble, tiles.leaves])
def test_no_specks_are_left(draw):
    for seed in range(20):
        drawn = draw(seed=seed)
        assert np.array_equal(dwp.drop_specks(drawn, seamless=True), drawn)


@pytest.mark.parametrize("boards", [1, 2, 4, 8])
def test_planks_with_other_numbers_of_boards(boards):
    assert dwp.check(tiles.planks(seed=2, boards=boards), 16) == []


def test_what_goes_over_a_tile_takes_any_shape():
    tall = dwp.tile(tiles.stone(seed=1), 16, 32)
    for drawn in (tiles.with_ore(tall, ramps.RUBY), tiles.with_moss(tall), tiles.with_cracks(tall)):
        assert drawn.shape == tall.shape
        assert not np.array_equal(drawn, tall)


def test_none_of_it_leaves_the_tile_as_it_was():
    stone = tiles.stone(seed=1)
    for drawn in (
        tiles.with_ore(stone, ramps.RUBY, lumps=0),
        tiles.with_moss(stone, amount=0),
        tiles.with_cracks(stone, count=0),
    ):
        assert np.array_equal(drawn, stone)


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
    assert green(tiles.with_moss(plain, amount=1)) == 1


def test_variants():
    assert len(tiles.variants(tiles.stone, range(3), ramp=ramps.SLATE)) == 3
