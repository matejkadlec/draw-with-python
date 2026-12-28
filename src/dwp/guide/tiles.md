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
```

Ready ones: `stone`, `cobble`, `bricks`, `planks`, `dirt`, `grass`, `grass_side`, `leaves`, `bark`, `log_end`, `sand`,
`metal`. Over another tile: `with_ore`, `with_moss`, `with_cracks`. Another `ramp` makes another material.

**Your own tile** is a tone map and a ramp:

```python
size = 16
patches = dwp.noise(size, size, size=5, seed=2, octaves=2)   # joins itself on every side
scales = dwp.cells(size, size, size=4, seed=2)                # .index: which cell, .edge: pixels to its border
tones = 0.5 + 0.4 * (patches - 0.5) + dwp.light(scales.edge / 3, strength=0.5)
tile = dwp.drop_specks(dwp.colorize(tones, ramps.SLATE))
```

What to look for:

- **A pattern on the wall.** One bright or dark spot repeats every 16 pixels and the eye finds it. Lower the contrast or
  take another seed.
- **Stripes at the edges.** `dwp.check(tile, tile=True)` finds most edges that don't join, and now and
  then takes a joint between bricks for one, so look at the wall. Everything here joins by itself; your own shifts
  have to wrap: `np.roll`, or places modulo the size.
- **Too lively.** A block that fills whole walls stays calm, a rare one may shine.
