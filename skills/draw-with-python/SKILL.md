---
name: draw-with-python
description: Draw pixel art in code with the draw-with-python library (block textures, item and spell icons, mob models with their textures, block landscapes, titles, GUI parts, sprites). Use when a picture, texture or icon should be made or changed without an image generator.
---

# Draw with draw-with-python

1. Make sure the library is there: `python -m dwp --version`. If it is not, install it into the project's environment:
   - with uv: `uv add --dev "draw-with-python @ git+https://github.com/matejkadlec/draw-with-python@v0.1.0"`
   - with pip: `pip install "git+https://github.com/matejkadlec/draw-with-python@v0.1.0"`
2. Read the guide that ships with it, since it fits the installed version: `python -m dwp guide`, then the topic of your
   picture: `python -m dwp guide icons` (or `tiles`, `mobs`, `worlds`, `gui`, `letters`, `shapes`).
3. Draw, make a review sheet, **open the sheet and look at it**, improve, and only then show the picture.

A project's own rules (palette, sizes, where files go) come first.
