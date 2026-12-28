import numpy as np
import pytest

import dwp
from dwp.__main__ import main


@pytest.fixture
def stone():
    return dwp.colorize(dwp.noise(16, 16, 4, seed=1, octaves=2), dwp.ramps.STONE)


@pytest.fixture
def ball():
    return dwp.relief(16, 16, lambda c: c.circle(8, 8, 5, 0.5), dwp.ramps.GOLD, "#1c1420", swell=4)


def holds(sheet, picture, factor):
    """Whether the sheet shows the picture enlarged by the factor somewhere."""
    wanted = dwp.scale(picture, factor)
    solid = wanted[..., 3] > 0
    height, width = solid.shape
    colors, places, counts = np.unique(wanted[solid], axis=0, return_index=True, return_counts=True)
    rare = max(range(len(colors)), key=lambda i: int(colors[i, :3].max()) - int(counts[i]))
    y, x = np.argwhere(solid)[places[rare]]
    for top, left in np.argwhere((sheet[..., :3] == wanted[y, x, :3]).all(-1)):
        if top < y or left < x:
            continue
        part = sheet[top - y : top - y + height, left - x : left - x + width]
        if part.shape == wanted.shape and (part[solid] == wanted[solid]).all():
            return True
    return False


def test_sheet_shows_the_picture_large_and_at_its_size(ball, tmp_path):
    drawn = dwp.sheet([ball], tmp_path / "sheet.png", ["ball"])
    assert all(holds(drawn, ball, factor) for factor in (15, 1, 2))
    assert np.array_equal(dwp.load(tmp_path / "sheet.png"), drawn)


def test_sheet_shows_a_tile_as_a_wall(stone):
    assert holds(dwp.sheet([stone]), dwp.tile(stone, 48, 32), 3)
    assert not holds(dwp.sheet([stone], tiled=False), dwp.tile(stone, 48, 32), 3)


def test_sheet_takes_many_and_large_pictures(stone):
    assert dwp.sheet([stone] * 7, columns=3).shape[0] > dwp.sheet([stone] * 3, columns=3).shape[0] * 2
    assert dwp.sheet([dwp.blank(700, 300, "#336699")]).shape[1] >= 700


def test_before_after_marks_the_change(ball):
    after = ball.copy()
    after[8, 8] = (0, 255, 0, 255)
    drawn = dwp.before_after(ball, after)
    assert (drawn == (255, 0, 90, 255)).all(-1).any()


def test_check_finds_nothing_in_good_pictures(stone, ball):
    assert dwp.check(stone, 16, palette=dwp.ramps.STONE, most_colors=6, tile=True) == []
    assert dwp.check(ball, (16, 16), most_colors=8) == []


def test_check_names_every_problem(ball):
    bad = dwp.paste(dwp.blank(8, 4, "#000000"), dwp.blank(1, 1, "#ff0000"), 0, 0)
    bad[3, 3, 3] = 100
    found = "; ".join(dwp.check(bad, 16, palette=dwp.ramps.STONE, most_colors=1, tile=True))
    for part in (
        "8x4, not 16x16",
        "1 pixels are half",
        "2 colours are not",
        "#000000",
        "more than 1",
        "pure black",
    ):
        assert part in found
    assert dwp.check(dwp.blank(4, 4)) == ["it is empty"]
    assert "see-through pixels, this one has" in dwp.check(ball, tile=True)[0]


def test_check_finds_a_seam():
    slope = np.tile(np.linspace(0, 1, 16), (16, 1))
    assert "may not join" in dwp.check(dwp.colorize(slope, dwp.ramps.STONE), tile=True)[0]


def test_check_finds_a_seam_between_colors_of_one_brightness():
    drawn = dwp.blank(16, 16, "#a00000")
    for x in range(16):
        drawn[:, x, 0], drawn[:, x, 2] = 160 - x * 10, x * 10
    assert "may not join" in dwp.check(drawn, tile=True)[0]


def test_sheet_says_what_does_not_fit(stone):
    with pytest.raises(ValueError, match="names has 1 entries for 2 pictures"):
        dwp.sheet([stone, stone], names=["one"])
    with pytest.raises(ValueError, match="at least one picture"):
        dwp.sheet([])
    assert np.array_equal(dwp.sheet(stone, names="a"), dwp.sheet([stone], names=["a"]))


def test_labels_leave_accents_out():
    assert np.array_equal(dwp.label("Kámen č. 1"), dwp.label("Kamen c. 1"))


def test_commands_know_patterns(stone, tmp_path, capsys):
    dwp.save(stone, tmp_path / "a.png")
    dwp.save(stone, tmp_path / "b.png")
    assert main(["check", str(tmp_path / "*.png")]) == 0
    assert capsys.readouterr().out.count("fine") == 2
    (tmp_path / "in").mkdir()
    assert main(["check", str(tmp_path / "*")]) == 0
    assert main(["check", str(tmp_path.parent / "*" / "a.png")]) == 0
    assert "a.png: fine" in capsys.readouterr().out
    assert main(["check", str(tmp_path / "a.png"), str(tmp_path / "x*.png")]) == 2
    assert "no pictures in" in capsys.readouterr().err


def test_commands(stone, ball, tmp_path, capsys):
    folder = tmp_path / "pictures"
    dwp.save(stone, folder / "stone.png")
    dwp.save(ball, folder / "ball.png")
    out = tmp_path / "out" / "sheet.png"
    assert main(["sheet", str(folder), "-o", str(out)]) == 0
    assert out.exists()
    assert (
        main(["sheet", str(folder / "ball.png"), "--before", str(folder / "stone.png"), "-o", str(out)]) == 0
    )
    assert main(["check", str(folder), "--size", "16"]) == 0
    assert capsys.readouterr().out.count("fine") == 2
    assert main(["check", str(folder), "--size", "32x16"]) == 1
    assert "not 32x16" in capsys.readouterr().out
    assert main(["check", str(tmp_path / "missing.png")]) == 2
    assert "missing.png" in capsys.readouterr().err
