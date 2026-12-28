# Letters for titles and logos

Our own block letters, A to Z, 0 to 9 and `. , : ! ? - + ' /`, at any height and weight. Flat ones are for signs and
buttons, solid ones for a title.

```python
import dwp
from dwp import letters, ramps

shape = letters.write("ORCHARD", 18, weight=4)                       # where the letters are, true or false
front = letters.bevel(shape, ramps.COPPER, seed=2)                   # lit upper edges, dark lower ones
dwp.save(dwp.outline(dwp.paste(dwp.blank(front.shape[1] + 2, 20), front, 1, 1), "#1c0a08"), "sign.png")

below = letters.bevel(letters.write("AT THE MILL", 8, weight=2), ramps.STONE)
width = 640                                                          # and now as solid things in space
widest = max(front.shape[1], below.shape[1])
fits = min(0.9 * width / widest, 6)                                  # pixels for a unit: a long word takes 90 % of the width
scene = dwp.Scene(width, 260, target=(0, 13, 0), scale=fits, tilt=-12, distance=130)
for word, deep, y in ((front, 8, 12), (below, 4, 0)):                # y is where the lower edge of a line lies
    solid = dwp.extrude(word, deep).lit(lambda normals: 0.75 + 0.25 * normals[:, 2] + 0.2 * normals[:, 1])
    scene.add(solid.moved(-word.shape[1] / 2, y, 0), word)
title = scene.picture()
for _ in range(4):                                                   # a dark line, 4 pixels wide
    title = dwp.outline(title, "#1c0a08", behind=True)
dwp.save(title, "title.png")
```

- **Weights** from a fifth to a quarter of the height read best, and so do 7 pixels of height or more. `spacing` is what
  lies between two letters.
- **`letters.write` gives a plain array,** so you can change it: take out pixels for cracks or add a sword in place of an I.
  For letters in several colours write each one alone, bevel it with its own ramp and `paste` them side by side.
- **`dwp.extrude`** makes any picture solid, an item's icon too. Its walls have the colours of its edge pixels.
- **Too large?** `scale` is how many pixels a pixel of the letters takes. Both lines above are 30 of them tall with the
  gap, so a short word such as OAK needs a taller picture for a larger scale.
- **`behind=True`** lays the line's colour under the soft edges of the scene, or a light gap stays between both.
- **Look up at a title:** a `tilt` of -10 to -15 shows the lower sides and makes it large. Without a `distance` it stays
  a plan.

What makes a good title:

- **One word is the hero.** It takes the whole width, the rest stands below it, a third as tall.
- **Two materials that differ in light and colour,** such as gold and wood, with one dark line round everything.
- **Draw it anew for small sizes.** At a width of about 64 pixels and below take flat letters 14 to 18 pixels
  tall without texture; scaled down, a large title is only a blur.
- **Your own letters, not those of a game you like.** Don't rebuild another title's lettering.

`examples/title.py` in the repository draws one: https://github.com/matejkadlec/draw-with-python/tree/master/examples
