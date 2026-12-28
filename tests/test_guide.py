import re

import pytest

from dwp import guide
from dwp.__main__ import main


def test_every_topic_can_be_read(capsys):
    assert guide.topics()[0] == "start"
    assert {"icons", "tiles", "gui", "shapes"} <= set(guide.topics())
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
    from dwp.minecraft import gui, icons, tiles

    places = {"dwp": dwp, "ramps": dwp.ramps, "gui": gui, "icons": icons, "tiles": tiles}
    for place, name in re.findall(r"\b(dwp|ramps|gui|icons|tiles)\.(\w+)", guide.read(topic)):
        if (place, name) not in {("icons", "py"), ("gui", "py"), ("dwp", "minecraft")}:
            assert hasattr(places[place], name), f"{place}.{name}"


def test_the_first_example_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = re.search(r"```python\n(.*?)```", guide.read(), re.S).group(1)
    exec(compile(code, "guide", "exec"), {})
    assert (tmp_path / "blade.png").exists()
    assert (tmp_path / "out" / "sheet.png").exists()
