"""Pictures of things in space: textured four-cornered faces, seen by a camera, with a depth buffer.

Space is right-handed: x to the right, y up, z toward someone who looks at the front. Its unit is up to you; what belongs
to Minecraft uses one texture pixel, a sixteenth of a block.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dwp import _raster
from dwp.color import Color, rgb
from dwp.image import Picture

try:
    from dwp import _raster_fast
except ImportError:  # numba is not installed, or has no build for this Python yet
    _raster_fast = None

Numbers = NDArray[np.float64]


def _whole(shape: tuple[int, ...]) -> Callable[[], Numbers]:
    return lambda: np.zeros(shape)


@dataclass(frozen=True, eq=False)
class Quads:
    """Flat faces with four corners each, and what part of a texture lies on them.

    ``corners`` is n x 4 x 3. Seen from outside, they go clockwise from the one that is the upper left of the texture.
    ``uv`` is n x 4 x 2: the same corners on the texture, in its pixels. ``shade`` is n x 4: how bright each corner is,
    1 as in the texture, 0 black.
    """

    corners: Numbers = field(default_factory=_whole((0, 4, 3)))
    uv: Numbers = field(default_factory=_whole((0, 4, 2)))
    shade: Numbers | None = None

    def __post_init__(self) -> None:
        corners = np.asarray(self.corners, float)
        uv = np.asarray(self.uv, float)
        shade = np.ones(corners.shape[:2]) if self.shade is None else np.asarray(self.shade, float)
        if corners.ndim != 3 or corners.shape[1:] != (4, 3):
            raise ValueError(f"corners are n x 4 x 3, not {corners.shape}")
        if uv.shape != (len(corners), 4, 2) or shade.shape != (len(corners), 4):
            raise ValueError(f"{len(corners)} faces, but uv is {uv.shape} and shade is {shade.shape}")
        for name, value in (("corners", corners), ("uv", uv), ("shade", shade)):
            if not np.isfinite(value).all():
                raise ValueError(f"{name} holds numbers that are not finite")
            object.__setattr__(self, name, value)

    def __len__(self) -> int:
        return len(self.corners)

    @property
    def normals(self) -> Numbers:
        """Where each face looks: n arrows of length 1."""
        a, b, c, d = np.moveaxis(self.corners, 1, 0)
        across = np.cross(d - b, c - a)  # the diagonals, so that a corner may be there twice
        return across / np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-12)

    def moved(self, x: float = 0, y: float = 0, z: float = 0, *, turn: float = 0) -> Quads:
        """Turned round the upright axis by ``turn`` degrees, counterclockwise from above, then moved."""
        angle = np.radians(turn)
        turned = np.array([[np.cos(angle), 0, -np.sin(angle)], [0, 1, 0], [np.sin(angle), 0, np.cos(angle)]])
        return replace(self, corners=self.corners @ turned + np.array([x, y, z], float))

    def scaled(self, factor: float) -> Quads:
        """Larger or smaller, seen from the origin: 1 / 16 turns pixels into blocks."""
        return replace(self, corners=self.corners * factor)

    def lit(self, light: Callable[[Numbers], ArrayLike]) -> Quads:
        """Shaded by ``light``, which gets the normals and gives a brightness for each face."""
        return replace(self, shade=self.shade * np.asarray(light(self.normals), float).reshape(-1, 1))


def join_quads(parts: Sequence[Quads]) -> Quads:
    """All faces of several groups that share a texture."""
    if not parts:
        return Quads()
    return Quads(
        np.concatenate([part.corners for part in parts]),
        np.concatenate([part.uv for part in parts]),
        np.concatenate([part.shade for part in parts]),
    )


def extrude(picture: Picture, depth: float, *, back: float = 0.55) -> Quads:
    """A flat picture as a solid thing, such as letters for a title or an item in a hand.

    Its lower left corner is at the origin, a pixel is one unit, its front faces the viewer and it reaches ``depth`` units
    back. The walls have the colours of the pixels they belong to, ``back`` times as bright at their far end. Draw it with
    the picture itself as the texture.
    """
    if picture.ndim != 3 or picture.shape[2] != 4:
        raise ValueError("extrude takes a picture; colour a plain shape first, such as with letters.bevel")
    if not depth > 0:
        raise ValueError(f"the depth is over 0, not {depth}")
    solid = np.pad(picture[..., 3] >= _raster.SOLID, 1)
    height, width = picture.shape[:2]
    whole = [(0, height), (width, height), (width, 0), (0, 0)]
    front = [
        [(x, y, 0) for x, y in whole],
        [(x, y, -depth) for x, y in (whole[1], whole[0], whole[3], whole[2])],
    ]
    uv = [
        [(x, height - y) for x, y in whole],
        [(x, height - y) for x, y in (whole[1], whole[0], whole[3], whole[2])],
    ]
    parts = [Quads(np.array(front, float), np.array(uv, float))]
    # for every side: where the neighbour lies, and the two ends of the pixel's edge, going round clockwise
    sides = {
        (-1, 0): ((0, 0), (1, 0)),
        (1, 0): ((1, 1), (0, 1)),
        (0, -1): ((0, 1), (0, 0)),
        (0, 1): ((1, 0), (1, 1)),
    }
    for (down, across), ends in sides.items():
        rows, columns = np.nonzero(solid[1:-1, 1:-1] & ~np.roll(solid, (-down, -across), (0, 1))[1:-1, 1:-1])
        first, second = (np.stack([columns + x, height - rows - y], -1) for x, y in ends)
        near, far = np.zeros((len(rows), 1)), np.full((len(rows), 1), -float(depth))
        corners = [
            np.concatenate(p, -1) for p in ((first, far), (second, far), (second, near), (first, near))
        ]
        pixel = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
        places = np.stack([columns, rows], -1)[:, None] + pixel
        parts.append(Quads(np.stack(corners, 1), places, np.tile([back, back, 1, 1], (len(rows), 1))))
    return join_quads(parts)


class Scene:
    """A camera and what it has seen so far.

    It looks at ``target``, in the middle of the picture. ``turn`` degrees walk it round the target, counterclockwise from
    above: 0 looks at the front, 90 at the right side, 180 at the back. ``tilt`` lifts it, so 90 looks down from above.
    ``scale`` says how many pixels one unit is wide at the target. With a ``distance`` far things are smaller; without one
    everything keeps its size, as on a plan. The picture is drawn ``detail`` times larger and averaged down.
    """

    def __init__(
        self,
        width: int,
        height: int,
        *,
        target: tuple[float, float, float] = (0, 0, 0),
        scale: float = 1,
        turn: float = 0,
        tilt: float = 0,
        distance: float | None = None,
        detail: int = 3,
        fast: bool | None = None,
    ) -> None:
        if not np.isfinite([*target, scale, turn, tilt, 1 if distance is None else distance]).all():
            raise ValueError(
                "the camera needs finite numbers; leave distance out for a view without perspective"
            )
        if distance is not None and not distance > 0:
            raise ValueError("the camera needs a distance above 0")
        if min(width, height, detail) < 1 or not scale > 0:
            raise ValueError("width, height, detail and scale have to be above 0")
        if fast and _raster_fast is None:
            raise ImportError('the fast renderer needs numba: pip install "draw-with-python[fast]"')
        self.width, self.height, self.detail = width, height, detail
        self.scale, self.distance = scale, distance
        self.target = np.array(target, float)
        around, up = np.radians(turn), np.radians(tilt)
        back = np.array([np.sin(around) * np.cos(up), np.sin(up), np.cos(around) * np.cos(up)])
        right = np.array([np.cos(around), 0, -np.sin(around)])
        self._axes = np.stack([right, np.cross(back, right), back])
        self._draw = _raster.draw if fast is False or _raster_fast is None else _raster_fast.draw
        shape = (height * detail, width * detail)
        self._near = np.full(shape, -np.inf)
        self._seen = np.zeros((*shape, 4), np.uint8)

    def _project(self, points: Numbers) -> tuple[Numbers, Numbers, Numbers]:
        """Places on the enlarged picture, how near they are, and by what a texture shrinks there."""
        right, up, back = np.moveaxis((points - self.target) @ self._axes.T, -1, 0)
        if self.distance is None:
            size, near = np.ones_like(back), back * self.scale * 1e-3
        else:
            size = self.distance / np.maximum(self.distance - back, 1e-9)
            near = size
        zoom = self.scale * self.detail
        x = self.width * self.detail / 2 + right * size * zoom
        y = self.height * self.detail / 2 - up * size * zoom
        return np.stack([x, y], -1), near, size

    def _back(self, points: Numbers) -> Numbers:
        """How far points lie toward the camera from the target."""
        return (points - self.target) @ self._axes[2]

    def place(self, x: float, y: float, z: float) -> tuple[float, float]:
        """Where a point in space lies on the picture, in pixels. It has to lie in front of the camera."""
        if self.distance is not None and self._back(np.array([x, y, z], float)) >= self.distance:
            raise ValueError(f"{x}, {y}, {z} lies behind the camera")
        spot, _, _ = self._project(np.array([x, y, z], float))
        return float(spot[0]) / self.detail, float(spot[1]) / self.detail

    def add(self, quads: Quads, texture: Picture) -> None:
        """Draw the faces with their texture, behind what is nearer already.

        Texture pixels with an alpha under 10 % are holes, all others are solid. Of two faces in one place the first one
        stays. A face is left out when it reaches behind the camera, or closer to it than 2 % of the distance.
        """
        texture = np.asarray(texture)
        if texture.dtype != np.uint8 or texture.ndim != 3 or texture.shape[2] != 4 or texture.size == 0:
            raise ValueError(
                f"a texture is height x width x 4 of uint8, not {texture.shape} of {texture.dtype}"
            )
        if len(quads) == 0:
            return
        spot, near, size = self._project(quads.corners)
        seen = np.ones(len(quads), bool)
        if self.distance is not None:
            seen = (self._back(quads.corners) < self.distance * 0.98).all(1)
        # a hair inside the face's part of the texture, so that its border never shows what lies beside it
        uv = quads.uv + np.clip((quads.uv.mean(1, keepdims=True) - quads.uv) * 2e-4, -1e-3, 1e-3)
        # along a face on the picture, only what is divided by the distance changes evenly
        parts = [
            spot,
            near[..., None],
            size[..., None],
            uv * size[..., None],
            (quads.shade * size)[..., None],
        ]
        points = np.concatenate(parts, -1)[seen]
        triangles = points[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 7)
        self._draw(triangles, np.ascontiguousarray(texture), self._near, self._seen)

    def fade(self, color: Color, start: float, end: float, *, most: float = 1) -> None:
        """Let what was drawn so far take on ``color`` with the distance, as air does.

        Up to ``start`` units from the camera nothing changes, from ``end`` on ``most`` of the colour is the new one.
        """
        if self.distance is None:
            raise ValueError("only a camera with a distance knows what is far away")
        drawn = self._seen[..., 3] > 0
        away = self.distance / self._near[drawn]
        share = np.clip((away - start) / max(end - start, 1e-9), 0, 1)[:, None] * most
        mixed = self._seen[drawn, :3] * (1 - share) + np.array(rgb(color)) * share
        self._seen[drawn, :3] = np.round(mixed)

    def picture(self) -> Picture:
        """What the camera has seen, on a see-through ground."""
        total = np.zeros((self.height, self.width, 3), np.int32)
        solid = np.zeros((self.height, self.width), np.int32)
        for down in range(self.detail):
            for across in range(self.detail):
                part = self._seen[down :: self.detail, across :: self.detail]
                total += part[..., :3]  # black where nothing was drawn
                solid += part[..., 3] > 0
        result = np.zeros((self.height, self.width, 4), np.uint8)
        result[..., :3] = np.round(total / np.maximum(solid, 1)[..., None])
        result[..., 3] = np.round(solid * (255 / self.detail**2))
        return result
