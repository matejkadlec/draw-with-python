import numpy as np
import pytest

import dwp


def test_sprite_from_text():
    drawn = dwp.sprite(
        """
        .rr
        r
        """,
        {"r": "#ff0000"},
    )
    assert drawn[..., 3].tolist() == [[0, 255, 255], [255, 0, 0]]
    with pytest.raises(ValueError, match="row 1 uses 'x'"):
        dwp.sprite(["x"], {"r": "#ff0000"})


def test_sprite_keeps_leading_spaces():
    drawn = dwp.sprite(
        """
          r
         rrr

          r
        """,
        {"r": "#ff0000"},
    )
    assert (drawn[..., 3] > 0).astype(int).tolist() == [[0, 1, 0], [1, 1, 1], [0, 0, 0], [0, 1, 0]]
    with pytest.raises(ValueError, match="at least one row"):
        dwp.sprite("  ", {})


def test_outline_outside_and_inside():
    block = dwp.paste(dwp.blank(7, 7), dwp.blank(3, 3, "#ffffff"), 2, 2)
    around = dwp.outline(block, "#000000")
    assert (around[..., 3] > 0).sum() == 9 + 12
    assert (dwp.outline(block, "#000000", corners=True)[..., 3] > 0).sum() == 25
    soft = block.copy()
    soft[block[..., 3] > 0] = (255, 255, 255, 51)
    ghost = dwp.outline(soft, "#000000")
    assert np.array_equal(ghost[2:5, 2:5], soft[2:5, 2:5])  # what is meant to be see-through stays so
    behind = dwp.outline(soft, "#000000", behind=True)
    assert (behind[2:5, 2:5] == (51, 51, 51, 255)).all()
    assert np.array_equal(behind[..., 3] > 0, ghost[..., 3] > 0)
    assert (dwp.outline(soft, "#ff0000", inside=True)[2, 2:5] == (255, 0, 0, 255)).all()
    within = dwp.outline(block, "#000000", inside=True)
    assert np.array_equal(within[..., 3], block[..., 3])
    assert (within[2:5, 2:5, 0] == 0).sum() == 8


def test_depth_inside():
    mask = np.zeros((9, 9), bool)
    mask[2:7, 2:7] = True
    depth = dwp.depth_inside(mask)
    assert depth[4, 4] == 3
    assert depth[2, 4] == 1
    assert depth[0, 0] == 0


def test_flip_and_mirror():
    half = dwp.sprite(["ab"], {"a": "#010000", "b": "#020000"})
    assert dwp.flip(half)[0, :, 0].tolist() == [2, 1]
    assert dwp.mirror(half)[0, :, 0].tolist() == [1, 2, 2, 1]
    assert dwp.mirror(half, share_middle=True)[0, :, 0].tolist() == [1, 2, 1]


def test_recolor_by_place_in_the_ramp():
    before, after = dwp.ramp("#000000", "#808080", "#ffffff"), dwp.ramp("#200000", "#ff0000")
    drawn = np.concatenate([dwp.blank(1, 1, color) for color in ("#000000", "#ffffff", "#123456")], 1)
    assert [dwp.to_hex(color) for color in dwp.recolor(drawn, before, after)[0, :, :3]] == [
        "#200000",
        "#ff0000",
        "#123456",
    ]


def test_drop_specks_across_the_edge():
    drawn = dwp.blank(5, 5, "#404040")
    drawn[2, 0, :3] = drawn[2, 4, :3] = 200
    assert dwp.drop_specks(drawn)[2, 0, 0] == 0x40
    assert np.array_equal(dwp.drop_specks(drawn, seamless=True), drawn)
    assert (dwp.drop_specks(drawn, 3, seamless=True) == drawn[0, 0]).all()


def test_drop_specks_keeps_alpha():
    drawn = dwp.blank(3, 1, "#ffffff")
    drawn[0, 1] = (10, 10, 10, 255)
    drawn[0, [0, 2], 3] = 90
    assert dwp.drop_specks(drawn, 1)[0, :, 3].tolist() == [90, 255, 90]
    assert dwp.drop_specks(drawn)[0].tolist() == [[10, 10, 10, 90], [10, 10, 10, 255], [10, 10, 10, 90]]


def test_drop_specks():
    drawn = dwp.blank(6, 6, "#404040")
    drawn[1, 1, :3] = 80
    drawn[4, 3:5, :3] = 200
    calm = dwp.drop_specks(drawn)
    assert calm[1, 1, 0] == 0x40
    assert calm[4, 3, 0] == 200
    assert dwp.drop_specks(drawn, smallest=3)[4, 3, 0] == 0x40
