"""The examples draw the pictures that lie next to them, on every system."""

import importlib.util
import json
from pathlib import Path

import numpy as np

import dwp
from dwp.minecraft import mobs, skins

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


def test_title():
    matches(example("title").title(), "title")
    matches(example("title").small(), "title-small")


def test_landscape():
    matches(example("landscape").landscape(), "landscape")


def test_mob():
    module = example("mob")
    model = module.stumpkeeper()
    texture = skins.paint(model)
    matches(texture, "stumpkeeper")
    matches(module.overview(model, texture), "mob")
    kept = mobs.load_model(EXAMPLES / "stumpkeeper.geo.json")
    assert kept.to_json() == json.loads(json.dumps(model.to_json()))
    assert mobs.check(model, texture) == []
