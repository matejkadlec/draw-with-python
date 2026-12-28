# Tiles for blocks and materials

A tile is judged as a wall, not alone. `dwp.sheet` shows both.

```python
import dwp
from dwp import ramps
from dwp.minecraft import tiles

wall = tiles.bricks(seed=4, ramp=ramps.STONE, rows=2, columns=1)
mossy = tiles.with_moss(wall, seed=4, amount=0.3)
ore = tiles.with_ore(tiles.stone(seed=8), ramps.RUBY, seed=8)

choice = tiles.variants(tiles.stone, range(8))               # pick a seed from a sheet
dwp.sheet(choice, "out/stone.png", [f"seed {i}" for i in range(8)], columns=8)
dwp.sheet([wall, mossy, ore], "out/walls.png")
```

Ready ones: `stone`, `cobble`, `bricks`, `planks`, `dirt`, `grass`, `grass_side`, `leaves`, `bark`, `log_end`, `sand`,
`metal`. Over another tile: `with_ore`, `with_moss`, `with_cracks`. Another `ramp` makes another material.
Rows, columns, boards and plates have to share the size evenly, such as 2 or 4 in 16 pixels.

A tile that ends up on a block can be looked at as one:
`dwp.sheet([tiles.as_block(top, side)], "out/block.png")`, with a third tile for its front.

Ready ramps: `STEEL`, `IRON`, `GOLD`, `COPPER`, `BRONZE`, `STONE`, `SLATE`, `SAND`, `DIRT`, `CLAY`, `GRASS`, `MOSS`,
`LEAVES`, `WOOD`, `PALE_WOOD`, `LEATHER`, `BONE`, `HIDE`, `PARCHMENT`, `RED_CLOTH`, `BLUE_CLOTH`, `WHITE_CLOTH`,
`FIRE`, `ICE`, `ARCANE`, `NATURE`, `SHADOW`, `BLOOD`, `RUBY`, `SAPPHIRE`, `EMERALD`, `TOPAZ`, `AMETHYST`. Your own:
`dwp.ramp(dark, middle, light, steps=6)`.

**Your own tile** is a tone map and a ramp:

```python
import dwp
from dwp import ramps

size = 16
patches = dwp.noise(size, size, size=5, seed=2, octaves=2)   # joins itself on every side
scales = dwp.cells(size, size, size=4, seed=2)                # .index: which cell, .edge: pixels to its border
tones = 0.5 + 0.4 * (patches - 0.5) + dwp.light(scales.edge / 3, strength=0.5)
tile = dwp.drop_specks(dwp.colorize(tones, ramps.SLATE), seamless=True)
dwp.sheet(tile, "out/scales.png", "scales")
```

What to look for:

- **A pattern on the wall.** One bright or dark spot repeats every 16 pixels and the eye finds it. Lower the contrast or
  take another seed.
- **Stripes at the edges.** Everything here joins by itself; your own shifts have to wrap: `np.roll`, or places modulo
  the size. `dwp.check(tile, tile=True)` names hard edges only. Soft ones pass it, and a joint between bricks may
  get named, so the wall on the sheet decides.
- **Too lively.** A block that fills whole walls stays calm, a rare one may shine.
