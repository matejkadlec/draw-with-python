# Icons for items, spells and effects

**Items** are see-through, 16 x 16 in the game. Draw them at that size, not larger and then scaled down.

```python
from dwp.minecraft import icons

dwp.sheet([icons.in_slot(item, count="16")], "out/slot.png")   # judge it where it will be seen
```

**Spells and effects** fill their slot: a painted ground, then reliefs over it.

```python
icon = icons.ground(22, dwp.ramp("#1c0806", "#4c1408", "#94340c", steps=6), rays=7, seed=2)
icon = dwp.paste(icon, dwp.relief(22, 22, spear, ramps.FIRE, edge="#140e12"))
icon = icons.framed(icon, ramps.BRONZE)                        # a line around it; the picture grows by 2 pixels
```

- The ground is darker and duller than the subject, in a related colour. Its light sits behind the subject:
  `middle=(14, 8)`.
- One subject, large. A spell is told by its shape and its colour, not by details.
- Icons that stand next to each other need different outlines and colours. Look at the whole row at real size:
  `dwp.sheet(all_of_them, "out/row.png")`.
- `cut_corners=True` sets one kind apart, such as passive spells.
- Variants of one item (materials, ranks) are recoloured, not drawn again: `dwp.recolor(icon, ramps.STEEL, ramps.GOLD)`.

`examples/icons.py` and `examples/gui.py` in the repository draw a flask, a lantern, a key, an axe and four spells this
way: https://github.com/matejkadlec/draw-with-python/tree/master/examples
