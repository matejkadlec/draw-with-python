# draw-with-python: design and work plan

Analysis of 2026-12-28 for Matěj. Implementation follows it issue by issue (section 9).

## 1. What it is

A Python library for drawing pixel art in code, written for coding agents (Claude in chat and in Claude Code) and
usable by people. It is general, but leans toward our use: Minecraft textures (block tiles, item and spell icons,
GUI parts, mob textures with their models).

- **Repository:** `matejkadlec/draw-with-python`, public, MIT.
- **Install name:** `draw-with-python`. **Import name:** `dwp` (neither name is taken on PyPI today).
- **Starting point:** about 3,500 lines of one-off scripts that drew Realmforge's spellbook, spell icons, three mobs,
  the logo and the Jira board's background. They hold Realmforge's art, so they are not in this repository; Matěj has
  them as `realmforge-draw-code.zip`.

## 2. Where it runs, and what follows from it

| Place | Python | How it gets the library |
| --- | --- | --- |
| Claude chat (cloud, Linux, 2 cores, no GPU, new machine per chat) | 3.13 | `pip install` from GitHub or PyPI |
| Claude Code cloud sessions (Linux) | repo's pin (Realmforge: 3.14) | `uv sync` |
| WSL on Matěj's PC (no sudo) | 3.14 | `uv sync` |
| Windows on Matěj's PC (local-only tickets) | 3.14 | `uv sync` |

Consequences:

1. **Nothing is compiled at install.** Today's renderer is C built with gcc; Windows has no compiler. The package is
   pure Python, and every dependency has ready-made builds for Windows and Linux.
2. **No system libraries.** pycairo has no ready-made Linux build (it wants cairo's headers, so sudo), which rules
   cairo out.
3. **Python 3.12 to 3.14**, the range Realmforge allows.
4. **No fixed paths or system fonts.** Paths go through `pathlib`; letter shapes ship inside the package.
5. **Pictures are compared by pixels, with a small tolerance.** PNG bytes differ between zlib builds, and a few
   pixels can flip between platforms where a float lands on a tone's edge.

## 3. What was measured

| Question | Result |
| --- | --- |
| Can the renderer live without C? (board background: 83,808 quads at 2880 × 1620) | C 0.27 s; numba 0.30 s after a 1.5 s first compile; plain numpy 9.6 s. numba matches C on all but 0.01 % of pixels, numpy on all but 0.13 % |
| Do numba, numpy, Pillow have builds for 3.14 on Windows and Linux? | Yes, pip resolves all of them (numba 0.68.1, numpy 2.5.5, Pillow 13.0). Not run on Windows |
| Can reliefs be drawn without cairo? | Yes. A 110-line stand-in on Pillow drew the seven Arms icons; 4.7 % of pixels differ (edge pixels), by eye they are the same icons. 0.10 s for seven icons |
| Is OpenCV needed? | No. It is used for 9 simple operations (resize, dilate, erode, blur, distance, k-means); numpy and Pillow cover them |

## 4. Decisions

1. **Core needs only numpy and Pillow.** `pip install draw-with-python` works in all four places.
2. **Vector shapes are filled by our own few lines of numpy** at a multiple of the size and averaged down: exact, and
   the same everywhere. Pillow's polygons, tried first, come out half a fine pixel too large on every side.
3. **3D rendering has two paths with the same result:** a short numpy renderer that works everywhere, and a numba
   one that is chosen by itself when numba is installed (`draw-with-python[fast]`). Small things (a mob, an item
   model) are quick on numpy; big scenes want numba.
4. **Everything is a plain numpy array:** an RGBA picture (`uint8`, height × width × 4), a height map or a tone map
   (`float`). Functions take arrays and return arrays, so an agent can drop to numpy at any point.
5. **Paint in tones, then colour.** A painter writes a tone map (a position on a ramp from dark to light); a ramp
   turns it into colours. This is what gives the pixel-art look and keeps a picture inside a palette.
6. **Seeded and repeatable.** Every function with chance takes `seed`; there is no global random state.
7. **Looking is part of the library.** One call writes a review sheet: the picture large, at its real size, on dark
   and light ground, tiled when it is a tile. Checks report problems as a list.
8. **The guide ships inside the package.** `python -m dwp guide [topic]` prints the instructions that match the
   installed version, in every environment. A Claude skill points to it.
9. **Minecraft is a sub-package, not the core.** `dwp.minecraft` knows sizes, tiles, icons, GUI parts, Bedrock
   geometry and block worlds; the core knows nothing about Minecraft.
10. **Realmforge's own pictures stay out.** The scripts of the logo, icon, mobs and background go to Realmforge's
    `art/draw/` later. The library gets neutral samples of its own. The Jira background may be shown in the README
    as a sample; the README then says that sample pictures are not under MIT.

## 5. Layout

```
draw-with-python/
  src/dwp/
    image.py      blank, paste, tile, crop, scale, save, load
    color.py      hex, OKLab, ramps (with hue shift), .gpl palettes, snap, quantize, dither
    ramps.py      ready ramps by material
    noise.py      integer hash, value noise 2D/3D, fractal, seamless, cells
    tone.py       tone maps to colours, light from a height map, contact shade
    shape.py      a canvas for polygons, circles, lines, curves and gradients, in tones
    relief.py     height map -> lit -> ramp -> outline
    pixel.py      sprites from text rows, outlines, clumps, cleanup
    sheet.py      review sheets, before/after, galleries
    compare.py    telling whether two pictures are the same to the eye
    check.py      size, hard alpha, palette, colour count, darkest colour, seams
    render/       quads, camera, numpy and numba renderers, light, depth
    text/         our own block letters, 3D extrusion (logos)
    minecraft/
      tiles.py    block and material tiles: stone, bricks, planks, dirt, grass, leaves, ore, moss, cracks
      icons.py    item, spell and effect icons; grounds; slot previews
      gui.py      nine-slice frames, parchment, tabs, slots
      entity.py   boxes, UV packing, Bedrock geometry in and out, face painters, baked shade, model checks
      world.py    block worlds: terrain, trees, parts of blocks, sky, air, drawn lines
    guide/        the agent's guide as markdown, printed by `dwp guide`
    __main__.py   dwp sheet | check | guide
  examples/       neutral samples, one script per picture, with its PNG
  skills/draw-with-python/SKILL.md
  tests/          reference pictures, compared with tolerance
```

## 6. How a drawing script looks (sketch, names may change)

```python
import dwp
from dwp.minecraft import tiles, icons

STEEL = dwp.ramp("#16181e", "#fafcff", steps=7, hue_shift=-12)

# a 16 x 16 block tile
t = tiles.stone(seed=3)                  # tone map
t = tiles.ore(t, seed=3, amount=6)       # marks ore pixels as a second material
img = dwp.colour(t, {0: dwp.ramps.STONE, 1: dwp.ramps.SAPPHIRE})
dwp.save(img, "art/textures/block/sapphire_ore.png")

# a 22 x 22 spell icon: a painted ground, then reliefs per material
icon = icons.ground(22, ramp=dwp.ramps.BLOOD, rays=8, seed=1)
def blade(c):
    c.polygon([(4, 18), (15, 3), (18, 6), (7, 20)], tone=(0.35, 0.99))   # gradient along the shape
icon = dwp.paste(icon, dwp.relief(22, 22, blade, ramp=STEEL, outline="#0e0808"))

dwp.sheet([img, icon], "review.png", tiled=[True, False])   # look at it, large and at game size
print(dwp.check(icon, size=22, palette="art/palette/realmforge.gpl"))
```

## 7. How an agent works with it

1. Read `python -m dwp guide` (short), then the topic it needs (`guide minecraft.icons`).
2. Write one script per picture or family; run it.
3. Open the review sheet and look: large, at game size, on both grounds.
4. Fix and repeat until it reads at game size; run `dwp check`.
5. Show the person a sheet with before and after, or with versions A/B/C.

The guide also holds the house rules: no vanilla textures and no other artists' work as input or to trace, one
palette per project, no pure black, clumps of at least a few pixels, light from the top left.

## 8. What moves from the old scripts

| Old script | Goes to |
| --- | --- |
| `kit.py`, `spells.py`, `icons.py` | `relief`, `shape`, `pixel`, `minecraft.icons` |
| `book2.py`, `sheet.py`, `dragon.py` (generic parts) | `minecraft.gui` |
| `stone.py` | `noise`, `tone`, `minecraft.tiles`, `minecraft.entity` |
| `geo.py`, `rast.c` | `render` |
| `world.py`, `bg.py`, `bg2.py` | `minecraft.world`, `render` |
| `letters.py`, `fonts.py` | `text` |
| `check.py`, `sheet_*.py`, `show.py` | `check`, `sheet` |
| `logo*.py`, `icon.py`, `sentinel.py`, `chanter.py`, `astone.py`, scene parts of `bg.py` | stay Realmforge's (R2) |

## 9. Work plan

The numbers are those of the GitHub issues. Sizes are rough; an L issue is split before it starts.

**v0.1: 2D and Minecraft textures.** After it, Realmforge's RLM-701 and the five tickets behind it can start.

| # | Issue | Size | After | Done when |
| --- | --- | --- | --- | --- |
| 1 | Skeleton: uv project, `src/dwp`, numpy + Pillow, extra `fast`, ruff, pytest, CI on Ubuntu and Windows with Python 3.12 and 3.14, the `dwp` command | S | | CI is green on both systems |
| 2 | Core: `image`, `color`, `noise`, `tone`, without OpenCV | M | 1 | reference pictures pass on both systems |
| 3 | `shape`, `relief`, `pixel` | M | 2 | seven neutral sample icons are drawn and approved by eye |
| 4 | `sheet`, `check`, the `dwp` command, the picture-compare helper for tests | M | 2 | `dwp sheet` and `dwp check` work on Windows and Linux |
| 5 | `minecraft.tiles` | M | 2 | ten sample tiles, each seamless by the check |
| 6 | `minecraft.icons`, `minecraft.gui` | M | 3 | sample icons at 16, 18 and 22 px, a parchment window with a frame and tabs |
| 7 | Guide, skill, examples, README with pictures, tag `v0.1.0` | M | 3 to 6 | a fresh chat installs it from GitHub and draws a sample from the guide alone |

Issues 3, 4 and 5 can run side by side, then 6, then 7.

**v0.2: models.**

| # | Issue | Size | After | Done when |
| --- | --- | --- | --- | --- |
| 8 | `render`: numpy and numba renderers with matching pictures | M | 2 | the two differ on under 0.5 % of pixels; a 100,000-quad scene takes under 1 s with numba |
| 9 | `minecraft.entity`: boxes, UV packing, Bedrock geometry, face painters, baked shade, checks, turntable sheets | L | 5, 8 | a neutral sample golem: texture, `geo.json`, review sheet; a round trip of a `geo.json` keeps bones and pivots |

**v0.3: scenes and letters.**

| # | Issue | Size | After | Done when |
| --- | --- | --- | --- | --- |
| 10 | `minecraft.world`: block worlds with light, air, lines and one palette | M | 8 | a neutral sample landscape at 960 × 540 |
| 11 | `text`: block letters and 3D extrusion | M | 8 | a sample wordmark, large and at 64 px |

**Realmforge's side.**

| # | Ticket | After |
| --- | --- | --- |
| R1 | RLM-701 (exists): connect the library, `rf art draw`, ADR, docs | v0.1.0 |
| R2 | New: Realmforge's own drawings (logo, icon, QA logo, three mobs, board background) move to `art/draw/` on the library, with their pictures unchanged within tolerance | v0.2 and v0.3 |

Later, when wanted: a release on PyPI (needs Matěj's PyPI account).

## 10. Risks

- **numba follows new Python versions with a delay.** The numpy renderer keeps everything working meanwhile, only
  slower on big scenes.
- **Not yet run on Windows.** Issue 1's CI is the first real proof.
- **Small pixel differences between platforms.** Committed PNGs are the truth for a project; redrawing on another
  system may flip a few edge pixels. Tests compare with tolerance.
- **Scope creep.** The library takes a tool when a second picture needs it; one-off tricks stay in the picture's
  script.
