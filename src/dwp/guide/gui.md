# Parts of windows

Draw GUI at the game's own scale, one pixel to one GUI pixel. The game enlarges it.

```python
import dwp
from dwp import ramps
from dwp.minecraft import gui

window = gui.window(176, 120, seed=4, gem=ramps.RUBY)          # parchment in an ornate frame
window = dwp.paste(window, gui.slot(), 25, 56)                 # a sunken place for an item, 18 x 18
window = dwp.paste(window, gui.divider(120), 28, 42)
tab = gui.tab(30, 18, active=True)
dwp.sheet([window, tab], "out/window.png", tiled=False)
```

- `parchment(width, height, seed=1, torn=4)`: old paper, with torn edges if you like
- `ornate_frame(width, height, ramp=ramps.BRONZE, gem=ramps.RUBY)`: the frame alone, open in the middle
- `bevel(width, height, [0.3, 0.8, 0.5], ramp)`: a plain frame of nested lines, `sunken=True` for wells
- `stretch(frame, width, height, border)`: a frame at another size, its corners unchanged

Keep in mind:

- Text is what a window is for. Behind it the paper stays calm, with enough contrast to the ink.
- Raised things are light on the upper left, sunken things on the lower right.
- Look at it at two and three times its size, since that is how people see it.
