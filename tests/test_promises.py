"""Promises that hold for the whole library."""

import inspect

import numpy as np
import pytest

import dwp
from dwp import letters, ramps
from dwp.minecraft import gui, icons, mobs, skins, tiles, worlds

STONE = tiles.stone(seed=1)
BALL = dwp.relief(16, 16, lambda c: c.circle(8, 8, 5, 0.5), ramps.GOLD, "#1c1420", swell=4)
FIELD = dwp.noise(16, 16, seed=1)

CALLS = {
    "paste": lambda: dwp.paste(STONE, BALL),
    "tile": lambda: dwp.tile(STONE, 20, 20),
    "crop": lambda: dwp.crop(BALL, 2, 2, 5, 5),
    "trim": lambda: dwp.trim(BALL),
    "scale": lambda: dwp.scale(BALL, 2),
    "shrink": lambda: dwp.shrink(BALL, 8, 8),
    "snap": lambda: dwp.snap(BALL, ramps.STONE),
    "reduce_colors": lambda: dwp.reduce_colors(BALL, 2),
    "outline": lambda: dwp.outline(BALL, "#ff0000"),
    "drop_specks": lambda: dwp.drop_specks(STONE, 9),
    "bevel": lambda: letters.bevel(BALL[..., 3] > 0, ramps.GOLD),
    "extrude": lambda: dwp.extrude(BALL, 3),
    "recolor": lambda: dwp.recolor(BALL, ramps.GOLD, ramps.STEEL),
    "flip": lambda: dwp.flip(BALL),
    "mirror": lambda: dwp.mirror(BALL),
    "light": lambda: dwp.light(FIELD),
    "hollows": lambda: dwp.hollows(FIELD),
    "spread": lambda: dwp.spread(FIELD),
    "colorize": lambda: dwp.colorize(FIELD, ramps.STONE, dither=1),
    "check": lambda: dwp.check(BALL, 16, palette=ramps.GOLD, tile=True),
    "before_after": lambda: dwp.before_after(STONE, BALL),
    "with_ore": lambda: tiles.with_ore(STONE, ramps.RUBY),
    "with_moss": lambda: tiles.with_moss(STONE),
    "with_cracks": lambda: tiles.with_cracks(STONE),
    "grass_side": lambda: tiles.grass_side(below=STONE),
    "framed": lambda: icons.framed(BALL, cut_corners=True),
    "in_slot": lambda: icons.in_slot(BALL, count=3),
    "stretch": lambda: gui.stretch(BALL, 30, 30, 4),
}


@pytest.mark.parametrize("name", CALLS)
def test_input_stays_as_it_was(name):
    given = (STONE, BALL, FIELD, *(ramp for key, ramp in vars(ramps).items() if key.isupper()))
    before = [array.copy() for array in given]
    result = CALLS[name]()
    if isinstance(result, np.ndarray):
        result[...] = 0  # nor is the result a view of the input
    assert all(np.array_equal(old, now) for old, now in zip(before, given, strict=True))


def public_functions():
    for module in (dwp, letters, tiles, icons, gui, mobs, skins, worlds):
        for name, thing in vars(module).items():
            if inspect.isfunction(thing) and not name.startswith("_") and thing.__module__.startswith("dwp"):
                yield f"{module.__name__}.{name}", thing


@pytest.mark.parametrize(("name", "function"), list(public_functions()))
def test_seeds_and_switches_are_given_by_name(name, function):
    for parameter in inspect.signature(function).parameters.values():
        if parameter.name in {"seed", "steps", "detail"} or isinstance(parameter.default, bool):
            assert parameter.kind is parameter.KEYWORD_ONLY, parameter.name


@pytest.mark.parametrize(("name", "function"), list(public_functions()))
def test_public_functions_explain_themselves(name, function):
    assert inspect.getdoc(function)


def test_the_package_names_only_what_it_means_to():
    assert set(dwp.__all__) <= set(vars(dwp))
    functions = {name for name, thing in vars(dwp).items() if inspect.isfunction(thing) and name[0] != "_"}
    assert functions <= set(dwp.__all__)


@pytest.mark.parametrize("size", [(1, 1), (1, 9), (9, 1), (2, 3), (40, 7)])
def test_odd_sizes(size):
    width, height = size
    assert dwp.noise(width, height, 3, seed=1, octaves=2).shape == (height, width)
    assert dwp.cells(width, height, 4, seed=1).edge.shape == (height, width)
    drawn = dwp.colorize(dwp.grain(width, height), ramps.STONE)
    for seamless in (True, False):
        assert dwp.drop_specks(drawn, 3, seamless=seamless).shape == drawn.shape
    assert isinstance(dwp.check(drawn, tile=True), list)
    assert dwp.sheet(drawn).ndim == 3
    assert dwp.outline(drawn, "#000000", inside=True).shape == drawn.shape


def test_empty_pictures():
    empty = dwp.blank(8, 8)
    for drawn in (dwp.reduce_colors(empty, 4), dwp.drop_specks(empty), dwp.outline(empty, "#ff0000")):
        assert not drawn.any()
    assert dwp.check(empty, tile=True) == ["it is empty"]
