[![PyPI version](https://img.shields.io/pypi/v/draw-with-python?label=PyPI)](https://pypi.org/project/draw-with-python/)
[![Python versions](https://img.shields.io/pypi/pyversions/draw-with-python?label=Python)](https://pypi.org/project/draw-with-python/)
[![Runs on Linux and Windows](https://img.shields.io/badge/runs_on-Linux_%7C_Windows-blue)](https://github.com/matejkadlec/draw-with-python/blob/master/.github/workflows/ci.yml)
[![Tests](https://img.shields.io/github/actions/workflow/status/matejkadlec/draw-with-python/ci.yml?branch=master&label=tests)](https://github.com/matejkadlec/draw-with-python/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/matejkadlec/draw-with-python?label=license)](https://github.com/matejkadlec/draw-with-python/blob/master/LICENSE)

![Draw with Python](https://raw.githubusercontent.com/matejkadlec/draw-with-python/master/docs/images/title.png)

Draw pixel art in code. Made for Claude and other coding agents, and usable by people. It is general, but leans toward
Minecraft textures.

```bash
pip install draw-with-python
```

The package is on PyPI: <https://pypi.org/project/draw-with-python/>

![A landscape of blocks](https://raw.githubusercontent.com/matejkadlec/draw-with-python/master/docs/images/landscape.png)

![Item icons](https://raw.githubusercontent.com/matejkadlec/draw-with-python/master/docs/images/icons.png)

![Block tiles](https://raw.githubusercontent.com/matejkadlec/draw-with-python/master/docs/images/tiles.png)

![A mob, model and texture](https://raw.githubusercontent.com/matejkadlec/draw-with-python/master/docs/images/mob.png)

![A window with spell icons](https://raw.githubusercontent.com/matejkadlec/draw-with-python/master/docs/images/window.png)

Every picture here comes from a script in [`examples/`](https://github.com/matejkadlec/draw-with-python/tree/master/examples), drawn by Claude with this library. No image generator,
no traced art.

## Install

Python 3.12 or newer, on Linux or Windows. It needs only numpy and Pillow.

```bash
pip install draw-with-python
uv add --dev draw-with-python   # in a uv project
```

With numba, large scenes such as landscapes are drawn several times faster: `pip install "draw-with-python[fast]"`.

## Use

```python
import dwp
from dwp import Around, ramps
from dwp.minecraft import tiles


def berry(c):
    c.circle(8, 9, 5, Around(6, 7, 8, [1, 0.7, 0.4, 0.15]))


picture = dwp.relief(16, 16, berry, ramps.RUBY, edge="#1c0a12")
wall = tiles.with_moss(tiles.bricks(seed=4, ramp=ramps.STONE), seed=4)

dwp.save(picture, "berry.png")
dwp.sheet([picture, wall], "sheet.png", ["berry", "mossy wall"])   # large and at real size, to look at
print(dwp.check(wall, size=16, tile=True))                          # what is wrong with it, if anything
```

The guide comes with the package:

```bash
dwp guide            # how to work, and what makes a picture good
dwp guide icons      # or tiles, mobs, worlds, gui, letters, shapes
dwp sheet *.png      # a review sheet of finished pictures
dwp check *.png --size 16 --palette my.gpl
dwp mob mob.geo.json mob.png   # a Minecraft mob from all sides, with what is wrong with it
```

**With Claude:** copy [`skills/draw-with-python`](https://github.com/matejkadlec/draw-with-python/blob/master/skills/draw-with-python/SKILL.md) into your project's `.claude/skills/`,
or tell it to install the library and read `python -m dwp guide`.

## More

What it can do is in the guide, why it is built this way in
[the design](https://github.com/matejkadlec/draw-with-python/blob/master/docs/design.md), wishes and bugs are in the
[issues](https://github.com/matejkadlec/draw-with-python/issues).

## License

[MIT](https://github.com/matejkadlec/draw-with-python/blob/master/LICENSE) for the code and the sample pictures. "Minecraft" is a trademark of Mojang; this project is not connected
with Mojang or Microsoft and holds none of their files.
