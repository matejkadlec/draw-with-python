"""The same as ``_raster``, one pixel after the other, translated to machine code by numba on first use."""

from __future__ import annotations

import math

import numba

from dwp._raster import EDGE, NEAR_STEP, SOLID


@numba.njit(cache=True)
def draw(triangles, texture, near, seen) -> None:
    height, width = near.shape
    for index in range(len(triangles)):
        a, b, c = triangles[index, 0], triangles[index, 1], triangles[index, 2]
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if not abs(area) > EDGE:
            continue
        left = int(min(max(math.floor(min(a[0], b[0], c[0])), 0), width))
        right = int(min(max(math.ceil(max(a[0], b[0], c[0])), 0), width))
        top = int(min(max(math.floor(min(a[1], b[1], c[1])), 0), height))
        bottom = int(min(max(math.ceil(max(a[1], b[1], c[1])), 0), height))
        for y in range(top, bottom):
            for x in range(left, right):
                from_a_x, from_a_y = x + 0.5 - a[0], y + 0.5 - a[1]
                of_c = ((b[0] - a[0]) * from_a_y - (b[1] - a[1]) * from_a_x) / area
                of_b = (from_a_x * (c[1] - a[1]) - from_a_y * (c[0] - a[0])) / area
                of_a = 1 - of_b - of_c
                if of_a < -EDGE or of_b < -EDGE or of_c < -EDGE:
                    continue
                depth = round((a[2] * of_a + b[2] * of_b + c[2] * of_c) / NEAR_STEP) * NEAR_STEP
                if not depth > near[y, x]:
                    continue
                size = a[3] * of_a + b[3] * of_b + c[3] * of_c
                u = math.floor((a[4] * of_a + b[4] * of_b + c[4] * of_c) / size)
                v = math.floor((a[5] * of_a + b[5] * of_b + c[5] * of_c) / size)
                u = int(min(max(u, 0), texture.shape[1] - 1))
                v = int(min(max(v, 0), texture.shape[0] - 1))
                if texture[v, u, 3] < SOLID:
                    continue
                shade = (a[6] * of_a + b[6] * of_b + c[6] * of_c) / size
                near[y, x] = depth
                for channel in range(3):
                    seen[y, x, channel] = int(min(max(texture[v, u, channel] * shade + 0.5, 0), 255))
                seen[y, x, 3] = 255
