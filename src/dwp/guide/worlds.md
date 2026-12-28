# Landscapes of blocks

A world is a grid of blocks with your tiles on them. The library leaves out what can't be seen, adds the light and the
dark corners, and draws it from where you stand. Good for backgrounds, banners, and for tiles that belong together.

```python
import dwp
from dwp.minecraft import tiles, worlds

world = worlds.World(48, 24, 48)                                 # wide, high, deep, in blocks
world.kind("grass", tiles.grass(seed=8), tiles.grass_side(seed=8), tiles.dirt(seed=8))   # top, sides, bottom
for name, tile in {"dirt": tiles.dirt(seed=8), "stone": tiles.stone(seed=3), "leaves": tiles.leaves(seed=3)}.items():
    world.kind(name, tile)
world.kind("log", tiles.log_end(seed=8), tiles.bark(seed=3))

heights = 4 + 9 * dwp.noise(48, 48, 18, seed=5, octaves=2)       # the ground as a map seen from above
world.land(heights, "grass", "dirt", "stone")
world.tree(20, 26, "log", "leaves", seed=2)
world.fill("stone", (30, 0, 20), (33, 14, 22))                   # a box of blocks, both ends included

sky = worlds.sky(640, 360, seed=5)
picture = worlds.view(world, 640, 360, target=(24, 9, 24), across=34, turn=25, background=sky, air="#c4e0f6")
dwp.save(picture, "valley.png")
```

- **Places** are x to the right, y up, z toward someone in front. `world.ground(x, z)` is the first free place above a
  column, trees included. Before you plant something, look at what is there:
  `world.blocks[x, world.ground(x, z) - 1, z] == world.number("grass")`.
- **Heights** go from 0 to the world's height minus 1, and trees need some room above them. `tall` is a tree's height up
  to the middle of its crown.
- **`world.blocks`** is a plain array of numbers, 0 for air, so numpy builds the rest:
  `world.blocks[10, 3:8, 10:20] = world.number("stone")`.
- **Smaller things:** `world.part("stone", (5, 6, 5), (1, 0.5, 1))` is a slab, `world.plant(picture, x, z)` a flower or
  grass from a see-through picture.
- **See-through means holes.** `tiles.leaves(gaps=0.15)` lets the light shine through a crown. Half see-through pixels are
  drawn solid, so water is a full block.
- **The camera** looks at `target` with `across` blocks from side to side there. `tilt=15` stands on a hill, `tilt=35`
  looks down like a map. A larger `distance` flattens the picture.
- **Mobs and models** join with `also=[(quads, texture)]`, in blocks. `turn=180` makes a mob look at the viewer:

  ```text
  quads = model.quads().lit(lambda normals: 0.75 + 0.25 * normals[:, 1])
  quads = quads.scaled(1 / 16).moved(x + 0.5, world.ground(x, z), z + 0.5, turn=180)
  ```

What makes a good one:

- **Three depths.** Something close and dark at a side, the place itself in the middle, pale hills behind. `air` makes the
  far ones pale.
- **A quarter to a third of sky,** and one thing that stands out against it.
- **Few kinds of blocks,** in large areas. Break up long straight edges with a second noise.
- **Look at the walls.** A tile with one bright spot shows it a hundred times here.

`examples/landscape.py` in the repository draws a whole valley: https://github.com/matejkadlec/draw-with-python/tree/master/examples
