import re
from pathlib import Path

import pytest

from dwp import guide
from dwp.__main__ import main


def test_every_topic_can_be_read(capsys):
    assert guide.topics()[0] == "start"
    assert {"icons", "tiles", "gui", "shapes", "mobs", "worlds", "letters"} <= set(guide.topics())
    for topic in guide.topics():
        assert main(["guide", topic]) == 0
        assert capsys.readouterr().out.startswith("# ")


def test_unknown_topic_names_the_known_ones(capsys):
    assert main(["guide", "nothing"]) == 2
    assert "icons" in capsys.readouterr().err


def test_the_start_names_every_topic():
    named = set(re.findall(r"`dwp guide (\w+)`", guide.read()))
    assert named == set(guide.topics()) - {"start"}


@pytest.mark.parametrize("topic", guide.topics())
def test_names_in_the_guide_exist(topic):
    import dwp
    from dwp.minecraft import gui, icons, mobs, skins, tiles, worlds

    places = {
        "dwp": dwp,
        "ramps": dwp.ramps,
        "gui": gui,
        "icons": icons,
        "tiles": tiles,
        "mobs": mobs,
        "skins": skins,
        "worlds": worlds,
        "letters": dwp.letters,
    }
    for place, name in re.findall(
        r"\b(dwp|ramps|gui|icons|tiles|mobs|skins|worlds|letters)\.(\w+)", guide.read(topic)
    ):
        if (place, name) not in {("icons", "py"), ("gui", "py"), ("dwp", "minecraft"), ("mobs", "md")}:
            assert hasattr(places[place], name), f"{place}.{name}"


def documents():
    yield from ((topic, guide.read(topic)) for topic in guide.topics())
    yield "README", (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(("name", "text"), [pytest.param(*pair, id=pair[0]) for pair in documents()])
def test_examples_run(name, text, tmp_path, monkeypatch):
    """The examples of one document run one after the other, as someone who copies them would do it."""
    monkeypatch.chdir(tmp_path)
    examples = re.findall(r"```python\n(.*?)```", text, re.S)
    assert examples
    known = {}
    for example in examples:
        exec(compile(example, name, "exec"), known)
    if name != "shapes":
        assert list(tmp_path.rglob("*.png"))


def test_the_guide_names_every_ready_ramp():
    from dwp import ramps

    ready = {name for name in vars(ramps) if name.isupper()}
    assert ready == set(re.findall(r"`([A-Z_]+)`", guide.read("tiles")))


def test_the_readme_works_outside_the_repository():
    """PyPI shows it too, where a link into the repository leads nowhere."""
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", readme)
    assert links
    assert [link for link in links if not link.startswith("https://")] == []
