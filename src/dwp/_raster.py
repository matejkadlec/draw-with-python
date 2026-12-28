"""Draws triangles with a texture and a depth buffer, in numpy: many triangles at once, pixel by pixel in long lists.

``_raster_fast`` does the same with numba. Change both together; a test holds them to the same picture.
"""

from __future__ import annotations

import itertools

import numpy as np
from numpy.typing import NDArray

NEAR_STEP = 2e-6
"""Depths closer than this count as one, so that two faces in one place don't fight over their pixels."""
NEAR_START = 0.2718
"""Where the first step begins: at an odd place, since depths like 1/8 would lie just between two steps otherwise."""
EDGE = 1e-9
"""How far outside a triangle a pixel's middle may lie, or thin gaps would open between neighbours."""
SOLID = 26
"""From this alpha on a texture pixel is solid."""
AT_ONCE = 1_000_000


def draw(
    triangles: NDArray[np.float64],
    texture: NDArray[np.uint8],
    near: NDArray[np.float64],
    seen: NDArray[np.uint8],
) -> None:
    """Draw into ``near`` and ``seen``. A triangle is 3 points of x, y, near, size, u * size, v * size, shade * size."""
    height, width = near.shape
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    left = np.clip(np.floor(triangles[..., 0].min(1)), 0, width).astype(np.int64)
    right = np.clip(np.ceil(triangles[..., 0].max(1)), 0, width).astype(np.int64)
    top = np.clip(np.floor(triangles[..., 1].min(1)), 0, height).astype(np.int64)
    bottom = np.clip(np.ceil(triangles[..., 1].max(1)), 0, height).astype(np.int64)
    good = np.flatnonzero((np.abs(area) > EDGE) & (right > left) & (bottom > top))
    if len(good) == 0:
        return
    # so many rows at once that they fit into memory, even when the triangles are very tall
    rows = np.cumsum((bottom - top)[good]) // AT_ONCE
    for part in np.split(good, np.flatnonzero(np.diff(rows)) + 1):
        _rows(
            triangles[part], area[part], left[part], right[part], top[part], bottom[part], texture, near, seen
        )


def _rows(triangles, area, left, right, top, bottom, texture, near, seen) -> None:
    """Every row of every triangle's box, then every pixel of every row."""
    tall = bottom - top
    owner = np.repeat(np.arange(len(tall)), tall)
    y = np.arange(len(owner)) - np.repeat(np.cumsum(tall) - tall, tall) + top[owner]
    start, end = _spans(triangles, area, owner, y, left, right)
    filled = end > start
    owner, y, start, end = owner[filled], y[filled], start[filled], end[filled]
    batch = np.cumsum(end - start) // AT_ONCE
    cuts = [0, *(np.flatnonzero(np.diff(batch)) + 1), len(owner)]
    for low, high in itertools.pairwise(cuts):
        part = slice(low, high)
        _batch(triangles, area, owner[part], y[part], start[part], end[part], texture, near, seen)


def _spans(triangles, area, owner, y, left, right):
    """Between which columns a row of a triangle's box can lie inside, a pixel more on both sides."""
    start, end = left[owner].astype(float), right[owner].astype(float)
    for first, second in ((0, 1), (1, 2), (2, 0)):
        p, q = triangles[owner, first, :2], triangles[owner, second, :2]
        down = q[:, 1] - p[:, 1]
        # inside is where the edge's side has the sign of the area
        steep = np.abs(down) > EDGE
        cross = p[:, 0] + (y + 0.5 - p[:, 1]) * (q[:, 0] - p[:, 0]) / np.where(steep, down, 1)
        rising = down * np.sign(area[owner]) < 0
        start = np.where(steep & rising, np.maximum(start, np.floor(cross) - 1), start)
        end = np.where(steep & ~rising, np.minimum(end, np.ceil(cross) + 1), end)
    return start.astype(np.int64), end.astype(np.int64)


def _batch(triangles, area, owner, y, start, end, texture, near, seen) -> None:
    pixels = end - start
    which = owner.repeat(pixels)
    x = np.arange(len(which)) - np.repeat(np.cumsum(pixels) - pixels, pixels) + start.repeat(pixels)
    y = y.repeat(pixels)

    # how much each corner has to say at the pixel's middle
    a, b, c = (triangles[:, corner, :2] for corner in range(3))
    from_a_x, from_a_y = x + 0.5 - a[which, 0], y + 0.5 - a[which, 1]
    of_c = ((b - a)[which, 0] * from_a_y - (b - a)[which, 1] * from_a_x) / area[which]
    of_b = (from_a_x * (c - a)[which, 1] - from_a_y * (c - a)[which, 0]) / area[which]
    of_a = 1 - of_b - of_c

    def at(column: int, chosen) -> NDArray[np.float64]:
        corner = triangles[which[chosen], :, column]
        return corner[:, 0] * of_a[chosen] + corner[:, 1] * of_b[chosen] + corner[:, 2] * of_c[chosen]

    inside = np.flatnonzero((of_a >= -EDGE) & (of_b >= -EDGE) & (of_c >= -EDGE))
    place = (y * near.shape[1] + x)[inside]
    depth = np.round(at(2, inside) / NEAR_STEP + NEAR_START) * NEAR_STEP
    nearer = depth > near.ravel()[place]
    inside, place, depth = inside[nearer], place[nearer], depth[nearer]

    size = at(3, inside)
    u = np.clip(np.floor(at(4, inside) / size), 0, texture.shape[1] - 1).astype(np.int64)
    v = np.clip(np.floor(at(5, inside) / size), 0, texture.shape[0] - 1).astype(np.int64)
    color = texture[v, u]
    solid = np.flatnonzero(color[:, 3] >= SOLID)

    # of all that fall on one pixel, the nearest, and the first of those that are equally near
    order = solid[np.lexsort((-depth[solid], place[solid]))]
    order = order[np.diff(place[order], prepend=-1) > 0]
    shade = at(6, inside[order]) / size[order]
    place = place[order]
    near.reshape(-1)[place] = depth[order]
    flat = seen.reshape(-1, 4)
    flat[place, :3] = np.clip(color[order, :3] * shade[:, None] + 0.5, 0, 255).astype(np.uint8)
    flat[place, 3] = 255
