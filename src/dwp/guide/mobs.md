# Mobs: a model and its texture

A mob is boxes on bones, written as Bedrock geometry (`.geo.json`) for GeckoLib and Blockbench, and one texture. You
describe the boxes, say what each is made of, and the library unfolds them, paints them and adds the shade.

```python
import dwp
from dwp import ramps
from dwp.minecraft import mobs, skins

model = mobs.Model((64, 64), "geometry.potling")             # how large the texture is, and the model's name
clay = [skins.smooth(ramps.CLAY), skins.moss(0.05)]          # painters, one after the other
eyes = skins.pixels(["dd..dd", ".y..y."], {"d": "#2a1008", "y": "#ffd860"}, at=(1, 3), glow="y")

body = model.bone("body", (0, 4, 0))
body.box((-4, 3, -4), (8, 8, 8), paint=[*clay, eyes])        # corner with the smallest numbers, then the size
for name, side in (("right_leg", -1), ("left_leg", 1)):      # the mob's own right is at -x
    leg = model.bone(name, (2 * side, 4, 0), parent="body")
    leg.box((2 * side - 1.5, 0, -2), (3, 4, 4), paint=clay)
body.box((-3, 11, -3), (6, 2, 6), paint=skins.smooth(ramps.CLAY, tone=0.7, seed=1))

texture = skins.paint(model)
dwp.save(texture, "potling.png")
model.save("potling.geo.json")
walks = {"left_leg": (25, 0, 0), "right_leg": (-25, 0, 0)}   # degrees round x, y and z
mobs.sheet(model, texture, "out/potling.png", poses={"walks": walks})
print(mobs.check(model, texture))
```

`dwp mob potling.geo.json potling.png` shows and checks a finished one, also one from elsewhere. `mobs.load_model` reads
one, so that you can paint it anew: give its boxes a `paint`.

**Places** are pixels, 16 to a block. y goes up from the ground at 0, the mob looks toward -z. "left" and "right" are its
own. A player is 32 tall.

**Turning a box:** `body.box(..., rotation=(0, 0, 10))` leans it by 10 degrees round its middle, or round its
`pivot=(x, y, z)`. Angles are those of the file, for boxes, bones and poses alike: x -90 lifts a hanging arm forward,
z 20 swings it to the mob's right, y turns it on the spot.

**More for a box:** `inflate=0.25` makes it a little larger without a larger texture, as for a coat over the body.
`mirror=True` turns its texture about, for the other hand. Two boxes with the same `uv` share their pixels, such as
both legs: `right.uv = left.uv` after `model.pack()`. A size of 0 gives a flat one, for leaves, ears and cloth.

**Painters:** `smooth` (worked stone, cloth, leather), `bricks`, `rubble` (broken rock), `wood` (bark, with rings at the
ends), `crystal`. Over them: `moss`, `crack`, `pixels` (eyes, a mouth, a pattern). They take a ramp, so `smooth` with
`ramps.LEATHER` is a boot. A `seed` for each keeps boxes from looking alike.

**Your own painter** is a function that gets a `Face`:

```python
def stripes(face):
    face.fill(ramps.RED_CLOTH, 0.4 + 0.3 * (face.around // 2 % 2))   # around: pixels round the box, over its corners
    face.cover(face.noise(4) > 0.7, ramps.DIRT, 0.4)                  # a patch of something else
    face.cut((face.y == face.height - 1) & (face.x % 3 == 0))         # see-through: a torn hem


potling = mobs.view(model, texture, turn=30)
body.boxes[0].paint = stripes
dwp.sheet([potling, mobs.view(model, skins.paint(model), turn=30)], "out/stripes.png", tiled=False)
```

A `Face` also knows its `name` ("front"), `width` and `height`, `x` and `y` of every pixel, whether it is `upright`, the
`places` in space, and the `tones` painted so far, which you may change. `python -c "from dwp.minecraft import skins;
help(skins.Face)"` lists it all. `skins.crack([(2, 1), (4, 5), (3, 9)], inside=ramps.FIRE)` takes points in pixels.

What makes a mob good:

- **The outline first.** Look at it `from 12 blocks` on the sheet, where the player meets it. Is it clear what it is, and
  where it looks? Large simple boxes first, small ones only where they change the outline.
- **Not everything straight.** A few boxes turned by 5 to 15 degrees, one shoulder higher, something growing on one side.
- **The face is the lightest and the darkest place.** Dark sockets, small light eyes, nothing busy round them. Paint it
  last, over the moss.
- **Two or three materials,** each with its own ramp, and one accent.
- **Bones as the game's animations want them:** `body`, `head`, `left_arm`, `right_arm`, `left_leg`, `right_leg`, each
  with its pivot at the joint. Pose it to see that nothing comes off.
- **Whole sizes.** A pixel of the model is a pixel of its texture. Places may lie between pixels.
- **Faces in one plane flicker** in the game. `check` names them; move one box by a fifth of a pixel or make it deeper.

`examples/mob.py` in the repository draws a whole one: https://github.com/matejkadlec/draw-with-python/tree/master/examples
