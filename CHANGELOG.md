# Changelog

## 0.2.1 (2026-12-31)

The library is unchanged. The README, which is also the page on PyPI, has badges in place of its heading, and the
install command and the link to PyPI stand at the top.

## 0.2.0 (2026-12-28)

The first version on PyPI: things in space, from mobs to landscapes and titles.

- `Scene`, `Quads` and `join_quads`: textured faces in space, seen by a camera, with a depth buffer. In plain numpy, and
  several times faster with numba (`pip install "draw-with-python[fast]"`), with the same picture
- `dwp.minecraft.mobs`: models of boxes on bones, read and written as Bedrock geometry (GeckoLib, Blockbench), with a
  place on the texture for every box, poses, views from all sides and checks. `dwp mob` shows a finished one
- `dwp.minecraft.skins`: painters for mobs that work on the model, over the edges of its boxes: `smooth`, `bricks`,
  `rubble`, `wood`, `crystal`, over them `moss`, `crack` and `pixels`, with baked shade. The guide has a topic `mobs`
- `dwp.minecraft.worlds`: landscapes of blocks with trees, plants, light, dark corners, sky and air; a guide topic
- `dwp.letters`: our own block letters at any height and weight, and `extrude`, which makes a letter or any other
  picture solid; a guide topic
- `tiles.as_block`: tiles shown on a block
- `outline(..., behind=True)` lays its colour under half see-through pixels too, for the soft edges of a `Scene`

## 0.1.0 (2026-12-28)

The first version: 2D drawing and Minecraft textures.

- Pictures as numpy arrays: paste, tile, crop, scale, shrink, save, load
- Colours: ramps with a hue shift, ready ramps by material, GIMP palettes, snapping and reducing colours
- Seeded noise and irregular cells that join themselves on every side, light and hollows from a height map
- Shapes, reliefs, outlines, sprites from text
- `dwp.minecraft`: block tiles, icons, GUI parts
- `dwp sheet`, `dwp check` and `dwp guide`, and a skill for Claude
