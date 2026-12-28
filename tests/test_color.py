import numpy as np
import pytest

import dwp


def test_reading_colors():
    assert dwp.rgb("#8dcfec") == (141, 207, 236) == dwp.rgb((141, 207, 236))
    assert dwp.to_hex((141, 207, 236)) == "#8dcfec"
    with pytest.raises(ValueError, match="not a colour"):
        dwp.rgb("#fff")
    with pytest.raises(ValueError, match="from 0 to 255"):
        dwp.rgb((300, -4, 0))
    with pytest.raises(ValueError, match="is not a colour like"):
        dwp.rgb("#zz1122")


def test_oklab_there_and_back():
    y, x = np.mgrid[0:16, 0:16]
    colors = np.stack([x * 17, y * 17, (x * y) % 256], -1).astype(np.uint8)
    assert np.array_equal(dwp.from_oklab(dwp.to_oklab(colors)), colors)
    assert dwp.to_oklab((255, 255, 255)) == pytest.approx([1, 0, 0], abs=1e-3)


def test_ramp_keeps_its_ends_and_gets_lighter():
    assert dwp.ramp("#000000", "#808080").tolist() == [[0, 0, 0], [128, 128, 128]]
    steel = dwp.ramp("#16181e", "#fafcff", steps=7)
    assert dwp.to_hex(steel[0]) == "#16181e"
    assert dwp.to_hex(steel[-1]) == "#fafcff"
    assert (np.diff(dwp.to_oklab(steel)[:, 0]) > 0).all()


def hues(ramp):
    lab = dwp.to_oklab(ramp)
    return np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))


def test_hue_shift_turns_shadows_and_lights_apart():
    # soft colours: a strong one would leave what a screen can show and be clipped
    turned = hues(dwp.ramp("#584040", "#d0a8a8", steps=5, hue_shift=20))
    plain = hues(dwp.ramp("#584040", "#d0a8a8", steps=5))
    assert (turned - plain).tolist() == pytest.approx([20, 10, 0, -10, -20], abs=2)


@pytest.mark.parametrize("name", [name for name in vars(dwp.ramps) if name.isupper()])
def test_every_ready_ramp_goes_from_dark_to_light(name):
    colors = getattr(dwp.ramps, name)
    assert 5 <= len(colors) <= 8
    assert (np.diff(dwp.to_oklab(colors)[:, 0]) > 0.02).all()


def test_palette_file(tmp_path):
    path = tmp_path / "small.gpl"
    path.write_text(
        "GIMP Palette\nName: Small\n#\n  0   0   0\tNight\n255 128   0\tEmber glow\n", encoding="utf-8"
    )
    palette = dwp.read_palette(path)
    assert palette.names == ("Night", "Ember glow")
    assert palette.colors.tolist() == [[0, 0, 0], [255, 128, 0]]
    path.write_text("nothing", encoding="utf-8")
    with pytest.raises(ValueError, match="not a GIMP palette"):
        dwp.read_palette(path)


def test_palette_files_of_other_programs(tmp_path):
    path = tmp_path / "other.gpl"
    path.write_text("GIMP Palette\nChannels: RGBA\n#\n255 128 0 255\tEmber\n", encoding="utf-8-sig")
    palette = dwp.read_palette(path)
    assert palette.names == ("Ember",)
    assert palette.colors.tolist() == [[255, 128, 0]]
    path.write_text("GIMP Palette\n300 0 0 Too much\n", encoding="utf-8")
    with pytest.raises(ValueError, match="from 0 to 255"):
        dwp.read_palette(path)


def test_not_a_palette(tmp_path):
    path = tmp_path / "none.gpl"
    path.write_text("nothing", encoding="utf-8")
    with pytest.raises(ValueError, match="not a GIMP palette"):
        dwp.read_palette(path)


def test_snap_takes_the_closest_color_and_keeps_alpha():
    drawn = dwp.blank(2, 1, "#f07818")
    drawn[0, 1] = (10, 10, 20, 0)
    snapped = dwp.snap(drawn, dwp.ramp("#000000", "#ff8000"))
    assert snapped.tolist() == [[[255, 128, 0, 255], [0, 0, 0, 0]]]


def test_find_palette_finds_the_colors():
    drawn = dwp.paste(dwp.blank(8, 8, "#203040"), dwp.blank(3, 3, "#e0a040"), 2, 2)
    assert [dwp.to_hex(color) for color in dwp.find_palette(drawn, 4)] == ["#203040", "#e0a040"]
    smooth = dwp.colorize(np.tile(np.linspace(0, 1, 64), (64, 1)), dwp.ramp("#102030", "#ffe0a0", steps=64))
    few = dwp.reduce_colors(smooth, 6)
    assert len(np.unique(few[..., :3].reshape(-1, 3), axis=0)) == 6
