"""The pictures of the README: the samples of this folder, enlarged.

Run it after the other scripts, with ``uv run python examples/readme.py``.
"""

from pathlib import Path

import dwp

HERE = Path(__file__).parent
SHOWN = HERE.parent / "docs" / "images"


def on_ground(picture, border, color):
    height, width = picture.shape[:2]
    return dwp.paste(dwp.blank(width + 2 * border, height + 2 * border, color), picture, border, border)


if __name__ == "__main__":
    icons = dwp.scale(dwp.load(HERE / "icons.png"), 5)
    print(dwp.save(on_ground(icons, 20, "#2c2f3a"), SHOWN / "icons.png"))
    print(dwp.save(dwp.load(HERE / "title.png"), SHOWN / "title.png"))
    print(dwp.save(dwp.load(HERE / "landscape.png"), SHOWN / "landscape.png"))
    mob = dwp.scale(dwp.load(HERE / "mob.png"), 2)
    print(dwp.save(on_ground(mob, 24, "#2c2f3a"), SHOWN / "mob.png"))
    for name, times in (("tiles", 6), ("window", 4)):
        print(dwp.save(dwp.scale(dwp.load(HERE / f"{name}.png"), times), SHOWN / f"{name}.png"))
