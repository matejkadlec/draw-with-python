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
from dwp.image import Picture

try:
    from dwp import _raster_fast
except ImportError:  # numba is not installed, or has no build for this Python yet
    _raster_fast = None

Numbers = NDArray[np.float64]


def _whole(shape: tuple[int, ...]) -> Callable[[], Numbers]:
    return lambda: np.zeros(shape)


@dataclass(frozen=True)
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
            object.__setattr__(self, name, value)

    def __len__(self) -> int:
        return len(self.corners)

    @property
    def normals(self) -> Numbers:
        """Where each face looks: n arrows of length 1."""
        first = self.corners[:, 0]
        across = np.cross(self.corners[:, 3] - first, self.corners[:, 1] - first)
        return across / np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-12)

    def moved(self, x: float = 0, y: float = 0, z: float = 0, *, turn: float = 0) -> Quads:
        """Turned round the upright axis by ``turn`` degrees, counterclockwise from above, then moved."""
        angle = np.radians(turn)
        turned = np.array([[np.cos(angle), 0, -np.sin(angle)], [0, 1, 0], [np.sin(angle), 0, np.cos(angle)]])
        return replace(self, corners=self.corners @ turned + np.array([x, y, z], float))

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
        if distance is not None and distance <= 0:
            raise ValueError("the camera needs a distance above 0")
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
            size, near = np.ones_like(back), back * 1e-3
        else:
            size = self.distance / np.maximum(self.distance - back, 1e-9)
            near = size
        zoom = self.scale * self.detail
        x = self.width * self.detail / 2 + right * size * zoom
        y = self.height * self.detail / 2 - up * size * zoom
        return np.stack([x, y], -1), near, size

    def place(self, x: float, y: float, z: float) -> tuple[float, float]:
        """Where a point in space lies on the picture, in pixels."""
        spot, _, _ = self._project(np.array([x, y, z], float))
        return float(spot[0]) / self.detail, float(spot[1]) / self.detail

    def add(self, quads: Quads, texture: Picture) -> None:
        """Draw the faces with their texture, behind what is nearer already.

        Texture pixels with an alpha under 10 % are holes, all others are solid. Of two faces in one place the first one
        stays. A face that reaches behind the camera is left out.
        """
        if len(quads) == 0:
            return
        spot, near, size = self._project(quads.corners)
        seen = np.ones(len(quads), bool)
        if self.distance is not None:
            back = (quads.corners - self.target) @ self._axes[2]
            seen = (back < self.distance * 0.98).all(1)
        # a hair inside the face's part of the texture, so that its border never shows what lies beside it
        uv = quads.uv + (quads.uv.mean(1, keepdims=True) - quads.uv) * 2e-4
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

    def picture(self) -> Picture:
        """What the camera has seen, on a see-through ground."""
        blocks = (self.height, self.detail, self.width, self.detail)
        solid = self._seen[..., 3] > 0
        share = solid.reshape(blocks).mean((1, 3))
        total = (self._seen[..., :3] * solid[..., None].astype(float)).reshape(*blocks, 3).mean((1, 3))
        result = np.zeros((self.height, self.width, 4), np.uint8)
        result[..., :3] = np.round(total / np.maximum(share, 1e-9)[..., None])
        result[..., 3] = np.round(share * 255)
        return result
