"""Spell icons on painted grounds, and a window of parchment with a frame, slots and tabs.

Run it with ``uv run python examples/gui.py``.
"""

from pathlib import Path

import dwp
from dwp import Along, Around, ramps
from dwp.minecraft import gui, icons

SIZE = 22
EDGE = "#140e12"


def _put(icon, draw, ramp, edge=EDGE, swell=0.0):
    size = icon.shape[0]
    return dwp.paste(icon, dwp.relief(size, size, draw, ramp, edge, swell=swell))


def ember_spear():
    icon = icons.ground(
        SIZE, dwp.ramp("#1c0806", "#4c1408", "#94340c", steps=6), middle=(14, 8), rays=7, seed=2
    )

    def tail(c):
        c.polygon(
            dwp.smooth([(2, 20.5), (5, 13), (11, 8), (14, 11), (9, 16.5)], closed=True),
            Along((3, 20), (13, 8), [0.1, 0.5, 0.75]),
        )
        c.polygon(
            dwp.smooth([(4, 18.6), (8, 13), (13, 9), (10, 14.4)], closed=True),
            Along((4, 19), (13, 8), [0.5, 0.95]),
        )

    def head(c):
        c.polygon(
            [(20.4, 1.6), (17.6, 10.6), (13.6, 8.4), (11.4, 4.4)], Along((13, 4), (18, 9), [1, 0.75, 0.35])
        )

    return _put(_put(icon, tail, ramps.FIRE), head, ramps.FIRE)


def frost_ring():
    icon = icons.ground(SIZE, dwp.ramp("#081428", "#143a5c", "#2c6c94", steps=6), rays=0, seed=5)

    def shards(c):
        for index in range(8):
            with c.moved(turn=index * 45 + 10, about=(11, 11)):
                far = 1.4 if index % 2 else 3
                c.polygon([(11, far), (13, 6.4), (11, 8), (9.2, 6.2)], Along((9, 0), (13, 0), [1, 0.7, 0.3]))

    def heart(c):
        c.circle(11, 11, 2, Around(10.2, 10.2, 3, [1, 0.6]))

    return _put(_put(icon, shards, ramps.ICE), heart, ramps.ICE, None)


def stone_skin():
    icon = icons.ground(SIZE, dwp.ramp("#120e14", "#34283c", "#5c4a64", steps=6), middle=(11, 9), seed=8)

    def shield(c):
        outline = [
            (11, 2),
            (18, 4.2),
            *dwp.bezier((18, 4.2), (18.4, 13), (15, 17.4), (11, 20)),
            *dwp.bezier((11, 20), (7, 17.4), (3.6, 13), (4, 4.2)),
        ]
        c.polygon(outline, Along((5, 4), (17, 17), [0.95, 0.65, 0.4, 0.2]))
        c.polygon([(11, 5), (14.4, 9.6), (11, 15.6), (7.6, 9.6)], Along((8, 7), (14, 13), [0.3, 0.15]))

    def rune(c):
        c.polygon([(11, 6.4), (13.2, 9.6), (11, 13.8), (8.8, 9.6)], Along((9, 7), (13, 12), [1, 0.7, 0.45]))

    return _put(_put(icon, shield, ramps.STONE), rune, ramps.TOPAZ, None)


def thorn_whip():
    icon = icons.ground(SIZE, dwp.ramp("#08140a", "#163a1c", "#2e6428", steps=6), middle=(8, 13), seed=1)
    vine = dwp.smooth(
        [(2, 18), (6, 19), (9, 14), (6.4, 8.6), (10.6, 4.4), (15.6, 7), (14.6, 12.4), (19.6, 14.4)]
    )

    def stem(c):
        c.line(vine, (3.4, 1), Along((3, 4), (17, 17), [0.95, 0.6, 0.35]))

    def thorns(c):
        for x, y, turn in (
            (4.6, 16.6, 10),
            (9.6, 16.4, -60),
            (5.2, 9.6, 75),
            (9.2, 3.2, 20),
            (16.8, 5.6, -40),
            (16, 11.2, -10),
        ):
            with c.moved(x, y, turn):
                c.polygon([(-1.1, 0.8), (1.1, 0.8), (0, -2.4)], 0.85)

    return _put(_put(icon, thorns, ramps.BONE), stem, ramps.NATURE)


SPELLS = {draw.__name__: draw for draw in (ember_spear, frost_ring, stone_skin, thorn_whip)}


def spellbar():
    bar = dwp.blank(28 * len(SPELLS) + 4, 32)
    for index, draw in enumerate(SPELLS.values()):
        icon = icons.framed(draw(), ramps.IRON, cut_corners=index == 2)
        bar = dwp.paste(bar, icon, 4 + index * 28, 4)
        if index:
            bar = dwp.paste(bar, icons.number(str(index + 1)), 4 + index * 28 + 18, 21)
    return bar


def window():
    width, height = 176, 120
    drawn = dwp.blank(width, height + 20)
    for index in range(3):
        # the active tab is laid over the window's edge below
        if index != 0:
            drawn = dwp.paste(drawn, gui.tab(30, 18, active=False), 14 + index * 32, height - 2)
    drawn = dwp.paste(drawn, gui.window(width, height, seed=4, gem=ramps.RUBY))
    drawn = dwp.paste(drawn, gui.tab(30, 24, active=True), 14, height - 5)
    drawn = dwp.paste(drawn, gui.divider(120), 28, 42)
    for index, draw in enumerate(SPELLS.values()):
        drawn = dwp.paste(drawn, icons.framed(draw(), ramps.BRONZE), 27 + index * 33, 14)
    for row in range(2):
        for column in range(7):
            drawn = dwp.paste(drawn, gui.slot(), 25 + column * 18, 56 + row * 18)
    return drawn


if __name__ == "__main__":
    here = Path(__file__).parent
    print(dwp.save(spellbar(), here / "spells.png"))
    print(dwp.save(window(), here / "window.png"))
