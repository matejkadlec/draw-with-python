import numpy as np
import pytest

import dwp


def test_blank_is_see_through_or_filled():
    assert dwp.blank(3, 2).shape == (2, 3, 4)
    assert not dwp.blank(3, 2).any()
    assert dwp.blank(1, 1, "#ff8000")[0, 0].tolist() == [255, 128, 0, 255]


def test_paste_leaves_its_input_alone_and_cuts_what_sticks_out():
    base = dwp.blank(4, 4, "#000000")
    result = dwp.paste(base, dwp.blank(3, 3, "#ffffff"), 2, -1)
    assert not base[..., :3].any()
    assert (result[..., 0] > 0).tolist() == [[False, False, True, True]] * 2 + [[False] * 4] * 2


def test_paste_outside_changes_nothing():
    base = dwp.blank(4, 4, "#336699")
    assert np.array_equal(dwp.paste(base, dwp.blank(2, 2, "#ffffff"), 9, 9), base)


def test_paste_mixes_half_see_through_pixels():
    glass = dwp.blank(1, 1, "#ffffff")
    glass[..., 3] = 128
    assert dwp.paste(dwp.blank(1, 1, "#000000"), glass)[0, 0].tolist() == [128, 128, 128, 255]
    assert dwp.paste(dwp.blank(1, 1), glass)[0, 0].tolist() == [255, 255, 255, 128]


def test_tile_repeats_and_shifts():
    row = np.zeros((1, 3, 4), np.uint8)
    row[0, :, 0] = [1, 2, 3]
    assert dwp.tile(row, 7, 2)[..., 0].tolist() == [[1, 2, 3, 1, 2, 3, 1]] * 2
    assert dwp.tile(row, 3, 1, x=1)[..., 0].tolist() == [[3, 1, 2]]


def test_crop_and_trim():
    dot = dwp.paste(dwp.blank(5, 5), dwp.blank(2, 1, "#ff0000"), 1, 3)
    assert dwp.trim(dot).shape == (1, 2, 4)
    assert dwp.crop(dot, -1, 3, 3, 1)[0, :, 3].tolist() == [0, 0, 255]
    assert dwp.trim(dwp.blank(2, 2)).shape == (2, 2, 4)


def test_scale_and_shrink_undo_each_other():
    small = dwp.paste(dwp.blank(4, 3), dwp.blank(2, 2, "#8dcfec"), 1, 1)
    assert np.array_equal(dwp.shrink(dwp.scale(small, 5), 4, 3), small)


def test_shrink_does_not_darken_edges():
    half = dwp.paste(dwp.blank(2, 2), dwp.blank(1, 2, "#ff0000"))
    assert dwp.shrink(half, 1, 1)[0, 0].tolist() == [255, 0, 0, 128]


def test_save_makes_the_folder(tmp_path):
    drawn = dwp.blank(2, 2, "#123456")
    path = dwp.save(drawn, tmp_path / "new" / "folder" / "a.png")
    assert np.array_equal(dwp.load(path), drawn)


def test_same_and_changed():
    one = dwp.blank(10, 10, "#808080")
    two = one.copy()
    two[0, 0] = (255, 0, 0, 255)
    assert dwp.changed(one, two).sum() == 1
    assert not dwp.same(one, two)
    assert dwp.same(one, two, share=0.01)
    with pytest.raises(ValueError, match="sizes differ"):
        dwp.changed(one, dwp.blank(3, 3))
