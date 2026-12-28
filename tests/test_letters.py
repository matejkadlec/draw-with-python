import itertools

import numpy as np
import pytest

import dwp
from dwp import letters, ramps

ALL = [letter for letter in letters.known() if letter != "'"]


@pytest.mark.parametrize(
    ("height", "weight"), [(5, 1), (7, 1), (8, 2), (9, 2), (11, 3), (12, 3), (15, 4), (18, 4), (34, 9)]
)
def test_every_letter_differs_from_every_other(height, weight):
    drawn = {letter: letters.write(letter, height, weight=weight) for letter in ALL}
    for one, two in itertools.combinations(ALL, 2):
        a, b = drawn[one], drawn[two]
        wide = max(a.shape[1], b.shape[1])
        a, b = (np.pad(m, ((0, 0), (0, wide - m.shape[1]))) for m in (a, b))
        if {one, two} not in ({"0", "O"}, {"5", "S"}, {"2", "Z"}):
            assert (a != b).any(), f"{one} and {two} look the same"


@pytest.mark.parametrize("letter", letters.known())
def test_letters_fill_their_place(letter):
    drawn = letters.write(letter, 18, weight=4)
    assert drawn.shape[0] == 18
    assert drawn.any(0)[[0, -1]].all()  # nothing empty at either side
    if letter.isalnum():
        assert drawn[0].any()
        assert drawn[-1].any()


def test_strokes_are_as_thick_as_asked_for():
    for weight in (1, 2, 3, 5):
        drawn = letters.write("H", 20, weight=weight)
        assert drawn[1].sum() == 2 * weight
        assert letters.write("I", 20, weight=weight).sum() == 20 * weight


def test_openings_stay_open():
    """A O and R keep the hole that makes them, also when they are heavy."""
    for height, weight in ((7, 1), (9, 2), (18, 4), (30, 8)):
        for letter in "ABDOPQR0689":
            shape = letters.write(letter, height, weight=weight)
            picture = np.pad(dwp.colorize(np.ones(shape.shape), ramps.GOLD, ~shape), ((1, 1), (1, 1), (0, 0)))
            picture[0], picture[-1], picture[:, 0], picture[:, -1] = (picture.max((0, 1)),) * 4
            assert len(np.unique(dwp.pixel._patches(picture, False)[picture[..., 3] > 0])) > 1, (
                letter,
                height,
            )


def test_no_size_or_spacing_fails():
    assert np.array_equal(
        letters.write("A B", 36 / 2, weight=4.0, spacing=2.0), letters.write("A B", 18, weight=4, spacing=2)
    )
    for height in range(5, 80):
        assert letters.write("A B!", height).shape[0] == height
        assert letters.write(" A B ", height, spacing=3 * height).any()


@pytest.mark.parametrize("height", range(5, 45))
def test_every_weight_can_be_read(height):
    """The dot stands apart from the stroke above it, bowls are smooth, a G is open, and an O has one hole."""
    for weight in range(1, height * 3 // 11 + 1):
        for letter in "!?":
            shape = letters.write(letter, height, weight=weight)
            assert (~shape.any(1)).any(), (letter, weight)
        for letter, holes in {
            "O": 1,
            "Q": 1,
            "D": 1,
            "P": 1,
            "A": 1,
            "R": 1,
            "B": 2,
            "8": 2,
            "G": 0,
            "C": 0,
        }.items():
            assert closed(letters.write(letter, height, weight=weight)) == holes, (letter, weight)
        for letter in "T+Y1AVWMHO":
            shape = letters.write(letter, height, weight=weight)
            stem = shape[height // 2 if letter != "Y" else -1]
            if letter != "1":
                assert np.array_equal(stem, stem[::-1]), (letter, weight)


def closed(shape):
    """How many separate places the strokes close in."""
    left = np.pad(~shape, 1, constant_values=True)
    count = -1  # what lies around the letter is no hole
    while left.any():
        reached = np.zeros_like(left)
        reached[tuple(np.argwhere(left)[0])] = True
        while True:
            wider = reached.copy()
            for axis in (0, 1):
                for step in (-1, 1):
                    wider |= np.roll(reached, step, axis)
            wider &= left
            if np.array_equal(wider, reached):
                break
            reached = wider
        left &= ~reached
        count += 1
    return count


@pytest.mark.parametrize(("height", "weight"), [(7, 1), (13, 3), (18, 4)])
def test_shapes_stay_as_they_are(picture, height, weight):
    """Exact to the pixel, since a stroke more or less makes another letter."""
    lines = ("ABCDEFGHIJKLM", "NOPQRSTUVWXYZ", "0123456789", ".,:!?-+'/")
    rows = [letters.write(text, height, weight=weight) for text in lines]
    drawn = np.zeros((4 * (height + 2), max(row.shape[1] for row in rows)), bool)
    for index, row in enumerate(rows):
        drawn[index * (height + 2) :][:height, : row.shape[1]] = row
    picture(dwp.colorize(drawn * 1.0, dwp.ramp("#ffffff", "#000000", steps=2)), f"letters-{height}", share=0)


def test_words():
    one = letters.write("AB", 10, weight=2, spacing=3)
    a, b = letters.write("A", 10, weight=2), letters.write("b", 10, weight=2)
    assert np.array_equal(one, np.concatenate([a, np.zeros((10, 3), bool), b], 1))
    assert letters.write("A B", 10).shape[1] > letters.write("AB", 10).shape[1]
    assert letters.write("", 10).shape == (10, 0)


def test_mistakes_are_named():
    with pytest.raises(ValueError, match="no letters # Ř"):
        letters.write("ŘEKA #1")
    with pytest.raises(ValueError, match="lies between 1 and 4, not 5"):
        letters.write("A", 18, weight=5)
    with pytest.raises(ValueError, match="spacing is 0 or more"):
        letters.write("AB", 18, spacing=-1)
    for sizes in ({"weight": 2.5}, {"height": 7.5}, {"spacing": 0.5}):
        with pytest.raises(ValueError, match="whole numbers"):
            letters.write("A B", **sizes)
    with pytest.raises(ValueError, match="5 pixels or more"):
        letters.write("A", 4)


def test_bevel_is_lit_from_above():
    shape = np.zeros((12, 12), bool)
    shape[2:10, 2:10] = True
    drawn = letters.bevel(shape, dwp.ramp("#000000", "#ffffff", steps=64), vary=0)[..., 0].astype(int)
    assert drawn[2, 5] > drawn[5, 5] > drawn[9, 5]
    assert drawn[5, 2] > drawn[5, 5] > drawn[5, 9]
    assert (letters.bevel(shape, ramps.GOLD)[..., 3] > 0).sum() == 64


def test_alphabet(picture):
    rows = [
        letters.bevel(letters.write(text, 18), ramps.GOLD)
        for text in ("ABCDEFGHIJKLM", "NOPQRSTUVWXYZ", "0123456789.,:!?-+'/")
    ]
    drawn = dwp.blank(max(row.shape[1] for row in rows), 60)
    for index, row in enumerate(rows):
        drawn = dwp.paste(drawn, row, 0, 20 * index)
    picture(drawn, "alphabet")


def test_strength_of_the_edges():
    shape = np.ones((12, 12), bool)
    ramp = dwp.ramp("#000000", "#ffffff", steps=64)
    contrast = [
        np.ptp(letters.bevel(shape, ramp, strength=strength, vary=0)[..., 0].astype(int))
        for strength in (0, 1, 2)
    ]
    assert contrast[0] < contrast[1] < contrast[2]


def test_extrude_takes_pictures_with_some_depth():
    with pytest.raises(ValueError, match="takes a picture"):
        dwp.extrude(letters.write("A"), 3)
    for depth in (0, -2):
        with pytest.raises(ValueError, match="over 0"):
            dwp.extrude(dwp.blank(2, 2, "#ff0000"), depth)
    faint = dwp.blank(2, 1, "#ff0000")
    faint[0, 0, 3] = 25  # under a tenth is a hole, as in a Scene, and more is solid
    faint[0, 1, 3] = 26
    assert len(dwp.extrude(faint, 1)) == 2 + 4


def test_extrude():
    shape = dwp.sprite(["rr.", ".g."], {"r": "#ff0000", "g": "#00ff00"})
    solid = dwp.extrude(shape, 5)
    assert len(solid) == 2 + 8  # front, back and the edges of three pixels
    low, high = solid.corners.reshape(-1, 3).min(0), solid.corners.reshape(-1, 3).max(0)
    assert low.tolist() == [0, 0, -5]
    assert high.tolist() == [3, 2, 0]
    # walls look away from the pixel they belong to
    walls = dwp.Quads(solid.corners[2:], solid.uv[2:])
    pixel = walls.uv.mean(1)
    middle = np.stack([pixel[:, 0], 2 - pixel[:, 1], np.full(8, -2.5)], -1)
    assert np.allclose(((walls.corners.mean(1) - middle) * walls.normals).sum(1), 0.5)
    assert solid.normals[0].tolist() == [0, 0, 1]
    assert solid.normals[1].tolist() == [0, 0, -1]


def test_a_solid_picture_from_all_sides():
    shape = dwp.sprite(["rrr", "r..", "rrr"], {"r": "#ff0000"})
    solid = dwp.extrude(shape, 3, back=1).moved(-1.5, -1.5, 1.5)

    def seen(turn, tilt=0):
        scene = dwp.Scene(30, 30, scale=6, turn=turn, tilt=tilt)
        scene.add(solid, shape)
        return scene.picture()

    front, back = seen(0), seen(180)
    assert np.array_equal(front, back[:, ::-1])
    assert not front[15, 18, 3]  # through the gap
    left, right = seen(270), seen(90)
    assert (left[6:24, 6:24, 3] == 255).all()  # closed at the left, open at the right but with a wall behind
    assert (right[6:24, 6:24, 3] == 255).all()
    assert (seen(0, tilt=90)[6:24, 6:24, 3] == 255).all()
