# Icons for items, spells and effects

**Items** are see-through, 16 x 16 in the game. Draw them at that size, not larger and then scaled down.

```python
import dwp
from dwp import Along, Around, ramps
from dwp.minecraft import icons

gem = dwp.relief(16, 16, lambda c: c.polygon([(8, 2), (13, 7), (8, 14), (3, 7)], Around(6, 5, 9, [1, 0.6, 0.2])),
                 ramps.RUBY, edge="#1c0a12")
dwp.sheet([gem, icons.in_slot(gem, count=16)], "out/gem.png")   # judge it where it will be seen
```

An `edge` or an outline takes one more pixel around the shape, so leave that pixel free at the border.

**Spells and effects** fill their slot: a painted ground, then reliefs over it.

```python
import dwp
from dwp import Along, ramps
from dwp.minecraft import icons


def spear(c):
    c.line([(5, 18), (15, 6)], 2.4, Along((5, 18), (15, 6), [0.4, 0.8]))
    c.polygon([(18.5, 2.5), (17.5, 9), (12, 4)], Along((13, 3), (18, 8), [1, 0.6]))


icon = icons.ground(22, dwp.ramp("#1c0806", "#4c1408", "#94340c", steps=6), rays=7, seed=2)
icon = dwp.paste(icon, dwp.relief(22, 22, spear, ramps.FIRE, edge="#140e12"))
icon = icons.framed(icon, ramps.BRONZE)                         # a line around it; the picture grows by 2 pixels
dwp.sheet([icon], "out/spear.png", ["fire spear"], tiled=False)
```

- The ground is darker and duller than the subject, in a related colour. Its light sits behind the subject:
  `middle=(14, 8)`.
- One subject, large. A spell is told by its shape and its colour, not by details.
- Icons that stand next to each other need different outlines and colours. Look at the whole row at real size:
  `dwp.sheet(all_of_them, "out/row.png", tiled=False)`. Without `tiled=False` a sheet takes a picture with no
  see-through pixels for a tile and shows it as a wall.
- `cut_corners=True` sets one kind apart, such as passive spells.
- Variants of one item (materials, ranks) are recoloured, not drawn again: `dwp.recolor(icon, ramps.STEEL, ramps.GOLD)`.

`examples/icons.py` and `examples/gui.py` in the repository draw a flask, a lantern, a key, an axe and four spells this
way: https://github.com/matejkadlec/draw-with-python/tree/master/examples
