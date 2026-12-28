# Letters for titles and logos

Our own block letters, A to Z, 0 to 9 and `. , : ! ? - + ' /`, at any height and weight. Flat ones are for signs and
buttons, solid ones for a title.

```python
import dwp
from dwp import letters, ramps

shape = letters.write("ORCHARD", 18, weight=4)                       # where the letters are, true or false
front = letters.bevel(shape, ramps.COPPER, seed=2)                   # lit upper edges, dark lower ones
dwp.save(dwp.outline(dwp.paste(dwp.blank(front.shape[1] + 2, 20), front, 1, 1), "#1c0a08"), "sign.png")

width = 640                                                          # and now as a solid thing in space
scene = dwp.Scene(width, 200, target=(0, 9, 0), scale=5.4, tilt=-12, distance=130)
solid = dwp.extrude(front, 8).lit(lambda normals: 0.75 + 0.25 * normals[:, 2] + 0.2 * normals[:, 1])
scene.add(solid.moved(-front.shape[1] / 2, 0, 0), front)
title = scene.picture()
for _ in range(4):                                                   # a dark line, 4 pixels wide
    title = dwp.outline(title, "#1c0a08")
dwp.save(title, "title.png")
```

- **`letters.write` gives a plain array,** so you can change it: take out pixels for cracks, add a sword in place of an I,
  or colour each letter by its own ramp.
- **`dwp.extrude`** makes any picture solid, an item's icon too. Its walls have the colours of its edge pixels.
- **Look up at a title:** a `tilt` of -10 to -15 shows the lower sides and makes it large. Without a `distance` it stays
  a plan.

What makes a good title:

- **One word is the hero.** It takes the whole width, the rest stands below it, a third as tall.
- **Two materials that differ in light and colour,** such as gold and wood, with one dark line round everything.
- **Draw it anew for small sizes.** From about 64 pixels on take flat letters 14 to 18 pixels tall without texture;
  scaled down, a large title is only a blur.
- **Your own letters, not those of a game you like.** Don't rebuild another title's lettering.

`examples/title.py` in the repository draws one: https://github.com/matejkadlec/draw-with-python/tree/master/examples
