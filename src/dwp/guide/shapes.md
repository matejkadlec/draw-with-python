# Shapes and reliefs

`dwp.relief(width, height, draw, ramp, edge=None, swell=0)` calls `draw` with a canvas. The canvas is eight times finer
than the picture and is averaged down, so fractions of pixels count.

```python
import dwp
from dwp import ramps


def buckle(c):
    c.polygon([(2, 3), (14, 3), (14, 13), (2, 13)], 0.5, holes=[[(5, 6), (11, 6), (11, 10), (5, 10)]])
    c.circle(8, 3, 1.5, 0.9)                                 # x, y, radius, tone; a radius (3, 2) makes an oval
    c.rectangle(7, 5, 2, 6, 0.8)                             # x, y, width, height, tone
    c.line([(3, 12), (13, 12)], (2, 1), 0.2)                 # points, width, tone; here thinner toward the end
    with c.moved(x=2, turn=45, size=(-1, 1), about=(8, 8)):  # moved, turned counterclockwise, mirrored
        c.rectangle(3, 7, 2, 2, 1)


picture = dwp.relief(16, 16, buckle, ramps.GOLD, edge="#2a1608")
```

**Points** are lists of (x, y), so they can be made and joined:

- `dwp.smooth(points, closed=True)`: a soft curve through the points
- `dwp.bezier(start, pull_start, pull_end, end)`: a curve with two handles
- `dwp.arc(x, y, radius, start, end)`: a part of a circle, 0 degrees to the right, 90 above

**Tones** are a number, or change over the shape:

- `Along((x0, y0), (x1, y1), [1, 0.6, 0.2])`: from one place to another. For something round like a handle, go across it.
- `Around(x, y, radius, [1, 0.7, 0.3])`: from a middle outward. For a ball, put the middle at its upper left.

Good to know:

- Later shapes cover earlier ones, inside one relief and between reliefs.
- `edge` draws the outline around that relief only, one pixel outside the shape. A shape that touches the border of
  the picture has no room for it. For one line around the whole picture, leave `edge` out and
  call `dwp.outline(picture, color)` at the end.
- `swell=3` rounds a shape from its border inward and lights it. Good for stones and drops, too soft for blades.
- A pixel is drawn when 45 % of it is covered. When a thin part breaks up, make it wider or move it by half a pixel.
- Small things of a few pixels are easier as text: `dwp.sprite([".rr.", "rwwr", ".rr."], {"r": "#a02020", "w": "#ffffff"})`.
