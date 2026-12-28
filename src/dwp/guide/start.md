# Drawing with draw-with-python

You write a short Python script, it draws a picture, you look at it and improve it. The looking is what makes it good.

## The way to work

1. Say in one sentence what the picture shows and how large it is in the game or program.
2. Write a script for the picture (or for a family of them) and run it.
3. Make a review sheet and **open it**: `dwp.sheet([picture], "out/sheet.png", ["name"])`.
4. Look at the small ones first. Is it clear at its real size what it is? Then look at the large one: light from one
   side, no stray pixels, nothing cut off.
5. Name what is wrong in words, change that, and look again. Two to four rounds are normal.
6. Run `dwp.check(picture, size=16, palette="my.gpl")`, or `dwp check` on the files.
7. Show the person the picture enlarged. When a look is not decided yet, show three versions that really differ.

## The basics

```python
import dwp
from dwp import Along, Around, ramps

STEEL = dwp.ramp("#16181e", "#b0bcc8", "#fafcff", steps=7)   # colours from dark to light


def blade(c):                                                # positions in pixels, (0, 0) is the upper left corner
    c.polygon([(5, 1), (9, 5), (7, 12), (3, 12)], Along((3, 0), (9, 0), [1, 0.6, 0.3]))


picture = dwp.relief(12, 14, blade, STEEL, edge="#17111a")
dwp.save(picture, "blade.png")
dwp.sheet([picture], "out/sheet.png", ["blade"])
```

- **A picture** is a numpy array, height x width x 4 (red, green, blue, alpha), so plain numpy works on it too.
- **Tones** are numbers from 0 (dark) to 1 (light). Shapes and textures are painted in tones, and a **ramp** gives them
  colours. That keeps a picture to a few colours and its light under control.
- **`relief`** draws one material. A picture with steel, wood and a gem is three reliefs, laid over each other with
  `dwp.paste(base, top)`.
- **`seed`** picks a variant of anything with chance in it. The same seed draws the same picture everywhere.

## What makes a picture good

- **The outline first.** Fill the shape with one tone in your mind: is it still clear what it is? If not, make the parts
  larger and fewer.
- **Use the space.** An item fills its 16 x 16 to about a pixel from the edge. Diagonals make tools look lively.
- **One light, from the upper left.** Light on upper left faces, dark on lower right ones, for every part.
- **Few colours with clear steps:** five to seven per material. More of them look blurred at a small size.
- **Contrast goes to what matters.** The subject has the lightest light and the darkest dark, the ground stays between.
- **Dark outline, not black.** A very dark brown or blue looks better than `#000000`.
- **No lonely pixels.** `dwp.drop_specks` takes them out. A highlight of one pixel is fine where you put it on purpose.
- **Exaggerate.** What is true to scale is too thin to see. A blade is three pixels wide or it is not there.

## House rules

- Draw everything yourself. Don't use or trace the game's own textures or other people's art, and don't draw their
  characters or logos.
- No image generators.
- A project with a palette keeps to it: `dwp.snap(picture, dwp.read_palette("my.gpl"))`.

## More

`dwp guide tiles`, `dwp guide icons`, `dwp guide mobs`, `dwp guide worlds`, `dwp guide gui`, `dwp guide letters` and
`dwp guide shapes` go into one kind of picture each.
For things in space there is `dwp.Scene`, a camera that sees textured faces: `python -c "import dwp; help(dwp.Scene)"`.
Every function explains itself: `python -c "import dwp; help(dwp.relief)"`.
