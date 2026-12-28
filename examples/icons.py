"""Seven item icons of 24 x 24 pixels: one relief per material, pasted over each other.

Run it with ``uv run python examples/icons.py``.
"""

from pathlib import Path

import numpy as np

import dwp
from dwp import Along, Around, ramps

SIZE = 24
EDGE = "#17111a"


def part(draw, ramp, edge=EDGE, swell=0.0):
    return dwp.relief(SIZE, SIZE, draw, ramp, edge, swell=swell)


def stack(*parts):
    icon = dwp.blank(SIZE, SIZE)
    for picture in parts:
        icon = dwp.paste(icon, picture)
    return icon


def flask():
    def glass(c):
        c.circle(12, 15, 6.9, Around(9.5, 12, 11, [0.95, 0.75, 0.55, 0.4]))
        c.rectangle(9.6, 3.6, 4.8, 7, Along((9.6, 0), (14.4, 0), [0.9, 0.55]))
        c.rectangle(8.2, 3, 7.6, 2, Along((8, 0), (16, 0), [1, 0.6]))

    def potion(c):
        c.polygon(
            [p for p in dwp.arc(12, 15, 5.6) if p[1] > 13.2], Along((8, 12), (15, 21), [0.85, 0.55, 0.2])
        )
        c.circle(9.6, 17, 0.8, 1)
        c.circle(13.6, 18.4, 0.6, 0.9)

    def cork(c):
        c.rectangle(10, 1, 4, 2.6, Along((10, 0), (14, 0), [0.9, 0.4]))

    return stack(part(cork, ramps.PALE_WOOD), part(glass, ramps.ICE), part(potion, ramps.NATURE, None))


def lantern():
    def light(c):
        c.rectangle(6, 7, 12, 13, Around(12, 14, 7.5, [0.5, 0.36, 0.2, 0.05]))

    def flame(c):
        drop = dwp.smooth([(12, 8.6), (14.6, 13.4), (13.6, 17), (10.4, 17), (9.4, 13.4)], closed=True)
        c.polygon(drop, Along((12, 9), (12, 17), [0.55, 0.8, 1, 0.9]))

    def frame(c):
        c.polygon(dwp.arc(12, 4.4, 3, 0, 180), 0.7, holes=[dwp.arc(12, 4.4, 1.5, 0, 180)])
        c.polygon([(8.4, 4), (15.6, 4), (19, 7.4), (5, 7.4)], Along((6, 0), (18, 0), [0.9, 0.6, 0.3]))
        c.rectangle(5, 19, 14, 3, Along((5, 0), (19, 0), [0.85, 0.55, 0.25]))
        c.rectangle(5.4, 7.4, 1.8, 12, 0.7)
        c.rectangle(16.8, 7.4, 1.8, 12, 0.25)

    whole = stack(
        part(light, ramps.FIRE, None), part(flame, ramps.FIRE, None), part(frame, ramps.BRONZE, None)
    )
    return dwp.outline(whole, EDGE)


def key():
    def shape(c):
        with c.moved(turn=45, about=(12, 12)):
            ring = dwp.arc(5.6, 12, 4.3)
            c.polygon(ring, Along((3, 8), (8, 16), [1, 0.7, 0.4, 0.25]), holes=[dwp.arc(5.6, 12, 1.9)])
            c.rectangle(9.4, 11, 12, 2.1, Along((0, 11), (0, 13), [0.95, 0.45]))
            c.rectangle(16.2, 13, 1.7, 2.8, 0.55)
            c.rectangle(19.4, 13, 1.8, 3.6, 0.5)

    return stack(part(shape, ramps.GOLD))


def mushroom():
    def stem(c, x=12.0, y=0.0, size=1.0):
        with c.moved(x - 12, y, size=size, about=(12, 21.5)):
            sides = dwp.smooth([(10, 12), (10.4, 17), (9, 21.5)]) + dwp.smooth(
                [(15, 21.5), (13.6, 17), (14, 12)]
            )
            c.polygon(sides, Along((9, 0), (15, 0), [0.95, 0.7, 0.35]))

    def cap(c, x=12.0, y=0.0, size=1.0):
        with c.moved(x - 12, y, size=size, about=(12, 21.5)):
            bell = dwp.smooth([(3.6, 14), (6.2, 8.4), (10.6, 2.2), (14.6, 5), (18.4, 9.6), (20.6, 14.2)])
            c.polygon([*bell, (15, 13), (12, 14.4), (8, 13)], Around(9, 5, 14, [1, 0.8, 0.55, 0.35, 0.15]))

    def glow(c):
        for x, y, size in ((9.2, 7, 1), (14, 9.6, 1.2), (8, 11, 0.9), (4.4, 17.6, 0.7)):
            c.circle(x, y, size, 0.95)

    small = stack(
        part(lambda c: stem(c, 5, 0, 0.42), ramps.BONE), part(lambda c: cap(c, 5, 0, 0.42), ramps.ARCANE)
    )
    large = stack(part(lambda c: stem(c, 13), ramps.BONE), part(lambda c: cap(c, 13), ramps.ARCANE))
    return stack(large, small, part(glow, ramps.ICE, None))


def ring():
    def band(c):
        c.polygon(
            dwp.arc(12, 15.4, 6.6),
            Along((7, 9), (17, 21), [1, 0.75, 0.4, 0.3, 0.55]),
            holes=[dwp.arc(12, 15.4, 4.2)],
        )

    def stone(c):
        top, left, right, low = (12, 1.8), (7.2, 5), (16.8, 5), (12, 11)
        c.polygon([top, left, (12, 5.6)], 0.95)
        c.polygon([top, right, (12, 5.6)], 0.62)
        c.polygon([left, (12, 5.6), low], 0.5)
        c.polygon([right, (12, 5.6), low], 0.22)

    return stack(part(band, ramps.GOLD), part(stone, ramps.SAPPHIRE))


def axe():
    def handle(c):
        c.line(
            dwp.smooth([(4.6, 21.4), (9.6, 15.6), (17.6, 3.2)]),
            (2.6, 2),
            Along((9, 9), (14, 13), [0.95, 0.6, 0.25]),
        )

    def wrap(c):
        for x, y in ((5.8, 20), (7.4, 18.2)):
            c.line([(x - 1.3, y - 1.1), (x + 1.3, y + 1.1)], 1, 0.5)

    def head(c):
        back = [(17.4, 7.6), (14.6, 5.4)]
        top = dwp.bezier((14.6, 5.4), (12, 5), (9.6, 3.6), (8, 1.4), steps=8)
        cutting = dwp.smooth([(8, 1.4), (4.2, 6), (4.4, 11.6), (8.6, 16)])
        beard = dwp.bezier((8.6, 16), (9.4, 12.6), (11.4, 10.6), (15.2, 10.8), steps=8)
        c.polygon(back + top + cutting + beard, Along((6, 6.4), (15.6, 9), [0.66, 0.5, 0.4, 0.3]))
        c.line(cutting, 2.2, Along((0, 2), (0, 16), [1, 0.95, 0.8]))

    return stack(part(handle, ramps.WOOD), part(wrap, ramps.LEATHER, None), part(head, ramps.STEEL))


def leaf():
    def blade(c):
        upper = dwp.bezier((4.4, 19.6), (1.6, 9), (9, 2.6), (21, 2.6))
        lower = dwp.bezier((21, 2.6), (21.4, 14.4), (14.6, 21.6), (4.4, 19.6))
        c.polygon(upper + lower, Along((7, 6), (17, 17), [0.95, 0.75, 0.62]))
        c.polygon([(4.4, 19.6), (21, 2.6), *lower], Along((12, 11), (17, 17), [0.45, 0.3, 0.15]))
        for t, size in ((0.3, 3.6), (0.48, 4.6), (0.66, 4)):
            x, y = 4.4 + 16.6 * t, 19.6 - 17 * t
            c.line([(x, y), (x - size * 0.2, y - size)], (0.9, 0.3), 0.4)
            c.line([(x, y), (x + size, y + size * 0.25)], (0.9, 0.3), 0.05)

    def stalk(c):
        c.line([(2.4, 21.8), (4.8, 19.2), (18.6, 5)], (1.7, 0.5), 0.75)

    return stack(part(blade, ramps.LEAVES), part(stalk, ramps.MOSS, None))


ICONS = {draw.__name__: draw for draw in (flask, lantern, key, mushroom, ring, axe, leaf)}


if __name__ == "__main__":
    row = np.concatenate([draw() for draw in ICONS.values()], 1)
    print(dwp.save(row, Path(__file__).with_name("icons.png")))
