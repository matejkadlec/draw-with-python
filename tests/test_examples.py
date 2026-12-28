"""The examples draw the pictures that lie next to them, on every system."""

import importlib.util
from pathlib import Path

import numpy as np

import dwp

EXAMPLES = Path(__file__).parents[1] / "examples"


def example(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def matches(drawn, name):
    kept = dwp.load(EXAMPLES / f"{name}.png")
    assert dwp.same(kept, drawn, share=0.01), (
        f"{dwp.changed(kept, drawn).mean():.2%} of {name} differs: draw it again"
    )


def test_icons():
    matches(np.concatenate([draw() for draw in example("icons").ICONS.values()], 1), "icons")


def test_tiles():
    matches(example("tiles").overview(), "tiles")


def test_gui():
    module = example("gui")
    matches(module.spellbar(), "spells")
    matches(module.window(), "window")
