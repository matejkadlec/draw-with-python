"""Mob models: boxes on bones, as Bedrock geometry, which GeckoLib and Blockbench read.

Places are those of the file: 16 pixels to a block, y up, the ground at 0. The mob looks toward -z, and its own right
side is at -x. "left" and "right" always mean the mob's own.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from dwp.image import Picture, blank, paste, save, trim
from dwp.image import scale as enlarge
from dwp.scene import Quads, Scene
from dwp.sheets import DARK, GAP, SHEET, label

Place = tuple[float, float, float]
Pose = Mapping[str, Sequence[float]]
"""A rotation for each bone that moves, in degrees round x, y and z, as in an animation file."""

FACES = {"front": "north", "back": "south", "right": "east", "left": "west", "top": "up", "bottom": "down"}
"""The faces of a box and their names in the file."""


@dataclass(eq=False)
class Box:
    """A box of a bone.

    ``origin`` is its corner with the smallest numbers. Its size is in whole pixels, since each pixel is one of the texture.
    ``uv`` is where its unfolded faces lie on the texture; ``Model.pack`` finds a place for boxes that have none.
    ``rotation`` turns it round ``pivot``, its middle unless given. ``inflate`` makes it larger on every side without a
    larger texture. ``paint`` is for ``skins.paint``.
    """

    origin: Place
    size: Place
    uv: tuple[int, int] | dict[str, Any] | None = None
    rotation: Place = (0, 0, 0)
    pivot: Place | None = None
    inflate: float | None = None
    mirror: bool | None = None
    paint: Callable[..., None] | None = None
    rest: dict[str, Any] = field(default_factory=dict)
    """What the file says beyond that. It is written back as it was."""

    def __post_init__(self) -> None:
        if any(self.rotation) and self.pivot is None:
            self.pivot = tuple(start + size / 2 for start, size in zip(self.origin, self.size, strict=True))

    @property
    def footprint(self) -> tuple[int, int]:
        """How much of the texture its unfolded faces take: width and height."""
        wide, tall, deep = (math.ceil(size) for size in self.size)
        return 2 * (wide + deep), tall + deep


@dataclass(eq=False)
class Bone:
    """A part that moves as one, round its ``pivot``, and with its parent."""

    name: str
    pivot: Place = (0, 0, 0)
    parent: str | None = None
    rotation: Place = (0, 0, 0)
    inflate: float | None = None
    mirror: bool | None = None
    boxes: list[Box] = field(default_factory=list)
    rest: dict[str, Any] = field(default_factory=dict)

    def box(
        self, origin: Place, size: Place, *, paint: Callable[..., None] | None = None, **options: Any
    ) -> Box:
        """Add a box. The options are those of ``Box``."""
        box = Box(tuple(origin), tuple(size), paint=paint, **options)
        self.boxes.append(box)
        return box


class Side(NamedTuple):
    """One face of a box in space."""

    bone: Bone
    box: Box
    name: str
    corners: NDArray[np.float64]
    """Four corners, clockwise as seen from outside."""
    uv: NDArray[np.float64]
    """The same corners on the texture."""


class Model:
    """A mob: its bones by name, and how large its texture is."""

    def __init__(self, texture: tuple[int, int] = (64, 64), identifier: str = "geometry.mob") -> None:
        self.texture = texture
        self.identifier = identifier
        self.bones: dict[str, Bone] = {}
        self.rest: dict[str, Any] = {}
        self.format_version = "1.12.0"

    def bone(self, name: str, pivot: Place = (0, 0, 0), *, parent: str | None = None, **options: Any) -> Bone:
        """Add a bone. The options are those of ``Bone``."""
        if name in self.bones:
            raise ValueError(f"there is a bone {name!r} already")
        self.bones[name] = Bone(name, tuple(pivot), parent, **options)
        return self.bones[name]

    @property
    def boxes(self) -> list[Box]:
        """All boxes, bone by bone."""
        return [box for bone in self.bones.values() for box in bone.boxes]

    def pack(self) -> None:
        """Find a place on the texture for every box without one, large boxes first, close to the upper left."""
        width, height = self.texture
        taken = np.zeros((height, width), bool)
        for box in self.boxes:
            for left, top, right, bottom in _regions(box):
                taken[max(top, 0) : max(bottom, 0), max(left, 0) : max(right, 0)] = True
        waiting = [box for box in self.boxes if box.uv is None]
        for box in sorted(waiting, key=lambda box: box.footprint[::-1], reverse=True):
            wide, tall = box.footprint
            sums = np.pad(taken.astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            if wide > width or tall > height:
                free = np.zeros((0, 2), int)
            else:
                inside = sums[tall:, wide:] - sums[:-tall, wide:] - sums[tall:, :-wide] + sums[:-tall, :-wide]
                free = np.argwhere(inside == 0)
            if len(free) == 0:
                raise ValueError(
                    f"no room for a box of {_size(box.size)} on a texture of {width} x {height}: "
                    f"take a larger one, or fewer and smaller boxes"
                )
            top, left = (int(place) for place in free[0])
            box.uv = (left, top)
            taken[top : top + tall, left : left + wide] = True

    def sides(self, pose: Pose | None = None) -> Iterator[Side]:
        """Every face in space, right-handed: x is the mob's right, y up, z its back."""
        pose = dict(pose or {})
        unknown = set(pose) - set(self.bones)
        if unknown:
            raise ValueError(
                f"no bones named {', '.join(sorted(unknown))}; there are {', '.join(self.bones)}"
            )
        for bone in self.bones.values():
            chain = self._chain(bone)
            for box in bone.boxes:
                for name, corners, uv in _unfold(bone, box):
                    if any(box.rotation):
                        corners = _turn(corners, box.rotation, box.pivot or (0, 0, 0))
                    for link in chain:
                        turned = np.add(link.rotation, pose.get(link.name, (0, 0, 0)))
                        corners = _turn(corners, turned, link.pivot)
                    yield Side(bone, box, name, corners, uv)

    def _chain(self, bone: Bone) -> list[Bone]:
        """The bone, its parent, the parent's parent and so on."""
        chain = [bone]
        while chain[-1].parent is not None:
            parent = self.bones.get(chain[-1].parent)
            if parent is None:
                raise ValueError(
                    f"the bone {chain[-1].name!r} has the parent {chain[-1].parent!r}, which is missing"
                )
            if parent in chain:
                raise ValueError(
                    f"the bones {', '.join(link.name for link in chain)} are each other's parents"
                )
            chain.append(parent)
        return chain

    def quads(self, pose: Pose | None = None) -> Quads:
        """The model for a ``Scene``, with its texture's pixels as units."""
        if any(box.uv is None for box in self.boxes):
            raise ValueError(
                "some boxes have no place on the texture yet: call pack() or skins.paint() first"
            )
        sides = list(self.sides(pose))
        if not sides:
            return Quads()
        return Quads(np.array([side.corners for side in sides]), np.array([side.uv for side in sides]))

    def to_json(self) -> dict[str, Any]:
        """The model as the content of a ``.geo.json`` file."""
        description = {
            "identifier": self.identifier,
            "texture_width": self.texture[0],
            "texture_height": self.texture[1],
            **self.rest.get("description", {}),
        }
        bones = []
        for bone in self.bones.values():
            entry: dict[str, Any] = {"name": bone.name}
            if bone.parent is not None:
                entry["parent"] = bone.parent
            entry["pivot"] = _numbers(bone.pivot)
            entry |= _written(bone) | bone.rest
            if bone.boxes:
                entry["cubes"] = [_box_json(box) for box in bone.boxes]
            bones.append(entry)
        geometry = {"description": description, "bones": bones} | self.rest.get("geometry", {})
        return {"format_version": self.format_version, "minecraft:geometry": [geometry]}

    def save(self, path: str | Path) -> Path:
        """Write the model as Bedrock geometry."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_json(), indent=2)
        text = re.sub(r"\[\s+((?:-?[\d.e-]+,?\s+)+)\]", lambda found: f"[{' '.join(found[1].split())}]", text)
        path.write_text(text + "\n", encoding="utf-8", newline="\n")
        return path


def load_model(path: str | Path, *, identifier: str | None = None) -> Model:
    """Read Bedrock geometry. A file with several models needs the ``identifier`` of one."""
    content = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    found = content.get("minecraft:geometry") if isinstance(content, dict) else None
    if not found:
        raise ValueError(f'{path} holds no "minecraft:geometry"; older formats are not read')
    names = [geometry["description"]["identifier"] for geometry in found]
    if identifier is None and len(found) > 1:
        raise ValueError(f"{path} holds several models, choose one with identifier: {', '.join(names)}")
    if identifier is not None and identifier not in names:
        raise ValueError(f"{path} holds no {identifier}, only {', '.join(names)}")
    geometry = found[names.index(identifier) if identifier else 0]
    description = dict(geometry["description"])
    model = Model(
        (int(description.pop("texture_width", 64)), int(description.pop("texture_height", 64))),
        description.pop("identifier"),
    )
    model.format_version = content.get("format_version", model.format_version)
    others = {key: value for key, value in geometry.items() if key not in ("description", "bones")}
    model.rest = {"description": description, "geometry": others}
    for entry in geometry.get("bones", []):
        entry = dict(entry)
        cubes = entry.pop("cubes", [])
        bone = model.bone(
            entry.pop("name"),
            entry.pop("pivot", (0, 0, 0)),
            parent=entry.pop("parent", None),
            **_read(entry),
        )
        bone.rest = entry
        for cube in map(dict, cubes):
            uv = cube.pop("uv", None)
            origin, size = cube.pop("origin", (0, 0, 0)), cube.pop("size", (0, 0, 0))
            options = _read(cube)
            pivot = cube.pop("pivot", (0, 0, 0) if "rotation" in options else None)
            box = bone.box(origin, size, pivot=None if pivot is None else tuple(pivot), **options)
            box.uv = tuple(uv) if isinstance(uv, list) else uv
            box.rest = cube
    return model


def _read(entry: dict[str, Any]) -> dict[str, Any]:
    """What boxes and bones have in common, taken out of an entry of the file."""
    options = {key: entry.pop(key) for key in ("rotation", "inflate", "mirror") if key in entry}
    if "rotation" in options:
        options["rotation"] = tuple(options["rotation"])
    return options


def _written(part: Box | Bone) -> dict[str, Any]:
    entry: dict[str, Any] = {}
    if any(part.rotation):
        entry["rotation"] = _numbers(part.rotation)
    if part.inflate is not None:
        entry["inflate"] = _number(part.inflate)
    if part.mirror is not None:
        entry["mirror"] = part.mirror
    return entry


def _box_json(box: Box) -> dict[str, Any]:
    entry: dict[str, Any] = {"origin": _numbers(box.origin), "size": _numbers(box.size)}
    if box.pivot is not None:
        entry["pivot"] = _numbers(box.pivot)
    entry |= _written(box) | box.rest
    if box.uv is not None:
        entry["uv"] = box.uv if isinstance(box.uv, dict) else _numbers(box.uv)
    return entry


def _number(value: float) -> int | float:
    value = round(float(value), 5)
    return int(value) if value == int(value) else value


def _numbers(values: Sequence[float]) -> list[int | float]:
    return [_number(value) for value in values]


def _size(values: Sequence[float]) -> str:
    return " x ".join(str(_number(value)) for value in values)


def _turn(
    points: NDArray[np.float64], rotation: Sequence[float], pivot: Sequence[float]
) -> NDArray[np.float64]:
    """Turn points in space as the game does with a rotation from the file: first round x, then y, then z."""
    if not any(rotation):
        return points
    # the file's x points the other way, which turns the rotations round x and y about
    x, y, z = np.radians(rotation) * (-1, -1, 1)
    round_x = [[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]]
    round_y = [[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]
    round_z = [[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]]
    middle = np.multiply(pivot, (-1, 1, 1))
    return (points - middle) @ (np.array(round_z) @ round_y @ round_x).T + middle


def _box_regions(box: Box, mirror: bool) -> dict[str, tuple[float, float, float, float]]:
    """Where each face of an unfolded box lies: left, top, right, bottom, with left and right swapped when mirrored."""
    wide, tall, deep = box.size
    u, v = box.uv
    regions = {
        "right": (u, v + deep, deep, tall),
        "front": (u + deep, v + deep, wide, tall),
        "left": (u + deep + wide, v + deep, deep, tall),
        "back": (u + 2 * deep + wide, v + deep, wide, tall),
        "top": (u + deep, v, wide, deep),
        "bottom": (u + deep + wide, v, wide, deep),
    }
    if mirror:
        regions["right"], regions["left"] = regions["left"], regions["right"]
        return {name: (x + w, y, x, y + h) for name, (x, y, w, h) in regions.items()}
    return {name: (x, y, x + w, y + h) for name, (x, y, w, h) in regions.items()}


def _unfold(bone: Bone, box: Box) -> Iterator[tuple[str, NDArray[np.float64], NDArray[np.float64]]]:
    """The faces of a box before any rotation: name, corners in space, corners on the texture."""
    inflate = box.inflate if box.inflate is not None else bone.inflate or 0
    mirror = box.mirror if box.mirror is not None else bool(bone.mirror)
    low = np.array(box.origin, float)
    high = low + box.size
    ax, bx = -high[0] - inflate, -low[0] + inflate
    (ay, az), (by, bz) = low[1:] - inflate, high[1:] + inflate
    corners = {
        "front": [(bx, by, az), (ax, by, az), (ax, ay, az), (bx, ay, az)],
        "back": [(ax, by, bz), (bx, by, bz), (bx, ay, bz), (ax, ay, bz)],
        "right": [(bx, by, bz), (bx, by, az), (bx, ay, az), (bx, ay, bz)],
        "left": [(ax, by, az), (ax, by, bz), (ax, ay, bz), (ax, ay, az)],
        "top": [(bx, by, bz), (ax, by, bz), (ax, by, az), (bx, by, az)],
        "bottom": [(bx, ay, az), (ax, ay, az), (ax, ay, bz), (bx, ay, bz)],
    }
    single = isinstance(box.uv, dict)
    regions = {} if box.uv is None or single else _box_regions(box, mirror)
    for name, places in corners.items():
        turns = 0
        if single:
            entry = box.uv.get(FACES[name])
            if entry is None:
                continue
            (left, top), size = entry["uv"], entry.get("uv_size") or _face_size(box, name)
            right, bottom = left + size[0], top + size[1]
            turns = round(entry.get("uv_rotation", 0) / 90) % 4
        elif box.uv is None:
            left, top, (right, bottom) = 0, 0, _face_size(box, name)
        else:
            left, top, right, bottom = regions[name]
            if name == "bottom":  # an unfolded box shows its bottom as if seen from inside
                top, bottom = bottom, top
        if left == right or top == bottom:
            continue
        uv = np.array([(left, top), (right, top), (right, bottom), (left, bottom)], float)
        yield name, np.array(places, float), np.roll(uv, turns, 0)


def _face_size(box: Box, name: str) -> tuple[float, float]:
    wide, tall, deep = box.size
    return {"top": (wide, deep), "bottom": (wide, deep), "left": (deep, tall), "right": (deep, tall)}.get(
        name, (wide, tall)
    )


def _regions(box: Box) -> list[tuple[int, int, int, int]]:
    """The parts of the texture a box takes: left, top, right, bottom in whole pixels."""
    if box.uv is None:
        return []
    if isinstance(box.uv, dict):
        flat = [uv for _, _, uv in _unfold(Bone(""), box)]
        ends = [(uv.min(0), uv.max(0)) for uv in flat]
        return [(*np.floor(a).astype(int).tolist(), *np.ceil(b).astype(int).tolist()) for a, b in ends]
    (left, top), (wide, tall) = (math.floor(place) for place in box.uv), box.footprint
    return [(left, top, left + wide, top + tall)]


def entity_light(normals: NDArray[np.float64]) -> NDArray[np.float64]:
    """How bright the game shows the faces of a mob, by where they look: two lamps from above and some light everywhere."""
    total = np.full(len(normals), 0.4)
    for lamp in ((0.2, 1.0, -0.7), (-0.2, 1.0, 0.7)):
        total += 0.6 * np.maximum(normals @ (np.array(lamp) / np.linalg.norm(lamp)), 0)
    return np.minimum(total, 1)


def view(
    model: Model,
    texture: Picture,
    *,
    turn: float = 30,
    tilt: float = 10,
    pose: Pose | None = None,
    scale: float = 6,
    detail: int = 3,
) -> Picture:
    """The mob as the game shows it, on a see-through ground.

    ``turn`` walks round it: 0 looks at its front, 90 at its left side, 180 at its back. ``scale`` is how many pixels one
    of its texture's pixels gets. All turns of one model give pictures of one size, so they can stand in a row.
    """
    quads = model.quads(pose)
    if len(quads) == 0:
        raise ValueError("the model has no boxes")
    _expect_size(model, texture)
    points = quads.corners.reshape(-1, 3)
    low, high = float(points[:, 1].min()), float(points[:, 1].max())
    around = float(np.hypot(points[:, 0], points[:, 2]).max())
    tilted = math.radians(tilt)
    tall = (high - low) * abs(math.cos(tilted)) + 2 * around * abs(math.sin(tilted))
    distance = max(150.0, 3 * max(around, high - low))
    near = distance / (distance - around)  # what stands closer to the camera is larger
    scene = Scene(
        math.ceil(2 * around * near * scale) + 4,
        math.ceil(tall * near * scale) + 4,
        target=(0, (low + high) / 2, 0),
        scale=scale,
        turn=180,
        tilt=tilt,
        distance=distance,
        detail=detail,
    )
    scene.add(quads.moved(turn=-turn).lit(entity_light), texture)
    return scene.picture()


def sheet(
    model: Model,
    texture: Picture,
    path: str | Path | None = None,
    *,
    poses: Mapping[str, Pose] | None = None,
    large: int = 380,
) -> Picture:
    """A sheet with the mob from four sides, in every pose, as large as from 12 blocks away, and with its texture.

    ``poses`` gives them names: ``{"walks": {"left_leg": (25, 0, 0)}}``. ``large`` is about how tall the large ones get.
    """
    points = model.quads().corners.reshape(-1, 3)
    size = large / max(float(np.ptp(points[:, 1])), 1.0)
    turns = {"front left": 30, "front right": -40, "side": 90, "back": 205}
    shown = [(name, view(model, texture, turn=turn, scale=size)) for name, turn in turns.items()]
    for name, pose in (poses or {}).items():
        shown.append((name, trim(view(model, texture, turn=30, scale=size, pose=pose))))
    # 1080 pixels tall and a field of view of 70 degrees, the game's defaults
    far = [view(model, texture, turn=turn, scale=771 / 12 / 16, detail=2) for turn in (30, 205)]
    height, width = far[0].shape[:2]
    row = paste(paste(blank(2 * width + GAP, height), far[0], 0, 0), far[1], width + GAP, 0)
    shown.append(("from 12 blocks", row))
    factor = max(1, large // texture.shape[0])
    shown.append((f"texture {texture.shape[1]}x{texture.shape[0]}", enlarge(texture, factor)))
    cards = [_card(name, picture, large) for name, picture in shown]
    rows: list[list[Picture]] = [[]]
    for card in cards:
        if rows[-1] and sum(c.shape[1] + GAP for c in rows[-1]) + card.shape[1] > 1500:
            rows.append([])
        rows[-1].append(card)
    width = max(sum(c.shape[1] + GAP for c in row) for row in rows) + GAP
    heights = [max(c.shape[0] for c in row) + GAP for row in rows]
    result = blank(width, sum(heights) + GAP, SHEET)
    for row, top in zip(rows, itertools.accumulate([GAP, *heights]), strict=False):
        left = GAP
        for card in row:
            result = paste(result, card, left, top)
            left += card.shape[1] + GAP
    if path is not None:
        save(result, path)
    return result


def _card(name: str, picture: Picture, tall: int) -> Picture:
    title = label(name)
    height, width = max(picture.shape[0], tall // 2), max(picture.shape[1], title.shape[1])
    card = blank(width + 2 * GAP, height + 2 * GAP, DARK)
    card = paste(
        card, picture, (card.shape[1] - picture.shape[1]) // 2, card.shape[0] - picture.shape[0] - GAP
    )
    result = blank(card.shape[1], card.shape[0] + title.shape[0] + 6, SHEET)
    return paste(paste(result, title, 0, 0), card, 0, title.shape[0] + 6)


def _expect_size(model: Model, texture: Picture) -> None:
    height, width = texture.shape[:2]
    if (width, height) != tuple(model.texture):
        raise ValueError(f"the texture is {width} x {height}, but the model wants {_size(model.texture)}")


def check(model: Model, texture: Picture | None = None) -> list[str]:
    """What is wrong with a model, and with its texture if given, in one sentence each. An empty list is a good sign."""
    problems = []
    for bone in model.bones.values():
        try:
            model._chain(bone)
        except ValueError as error:
            return [str(error)]
    width, height = model.texture
    places: dict[tuple[int, int, int, int], str] = {}
    for bone in model.bones.values():
        for number, box in enumerate(bone.boxes, 1):
            name = f"box {number} of {bone.name}"
            if box.uv is None:
                problems.append(f"{name} has no place on the texture yet: call pack()")
                continue
            if not isinstance(box.uv, dict) and any(size != int(size) for size in box.size):
                problems.append(f"{name} has the size {_size(box.size)}; programs differ on parts of pixels")
            for region in _regions(box):
                left, top, right, bottom = region
                if left < 0 or top < 0 or right > width or bottom > height:
                    problems.append(f"{name} reaches out of the texture, to {right}, {bottom}")
                for other, owner in places.items():
                    apart = right <= other[0] or other[2] <= left or bottom <= other[1] or other[3] <= top
                    # two boxes may share one place on purpose, such as both legs
                    if not apart and region != other and owner != name:
                        problems.append(f"{name} and {owner} overlap on the texture")
                places.setdefault(region, name)
    sides = [side for side in model.sides() if side.box.uv is not None]
    lowest = min((side.corners[:, 1].min() for side in sides), default=0)
    if lowest < -0.51:
        problems.append(f"it reaches {-lowest:.1f} pixels into the ground")
    problems += _flicker(model, sides)
    if texture is not None:
        if (texture.shape[1], texture.shape[0]) != tuple(model.texture):
            problems.append(
                f"the texture is {texture.shape[1]} x {texture.shape[0]}, not {_size(model.texture)}"
            )
        else:
            problems += _unpainted(model, sides, texture)
    return list(dict.fromkeys(problems))


def _name(model: Model, side: Side) -> str:
    return f"box {side.bone.boxes.index(side.box) + 1} of {side.bone.name}"


def _flicker(model: Model, sides: list[Side]) -> list[str]:
    """Faces of two boxes that lie in one plane, look the same way and overlap: the game can't tell which is in front."""
    planes: dict[tuple[int, int, float], list[tuple[Side, list[float], list[float]]]] = {}
    for side in sides:
        low, high = side.corners.min(0), side.corners.max(0)
        flat = np.flatnonzero(high - low < 1e-6)
        if len(flat) != 1:  # turned, or without a surface
            continue
        axis = int(flat[0])
        facing = np.cross(side.corners[3] - side.corners[0], side.corners[1] - side.corners[0])[axis] > 0
        others = [index for index in range(3) if index != axis]
        key = (axis, int(facing), round(float(low[axis]), 4))
        planes.setdefault(key, []).append((side, low[others].tolist(), high[others].tolist()))
    problems = []
    for entries in planes.values():
        for (one, low, high), (two, low_two, high_two) in itertools.combinations(entries, 2):
            shared = [min(b, d) - max(a, c) for a, b, c, d in zip(low, high, low_two, high_two, strict=True)]
            if one.box is not two.box and min(shared) > 0.01:
                problems.append(
                    f"the {one.name} of {_name(model, one)} and of {_name(model, two)} lie in one plane and will flicker"
                )
    return problems


def _unpainted(model: Model, sides: list[Side], texture: Picture) -> list[str]:
    problems = []
    height, width = texture.shape[:2]
    for side in sides:
        left, top = np.floor(side.uv.min(0)).astype(int).clip(0)
        right, bottom = np.ceil(side.uv.max(0)).astype(int)
        part = texture[top : min(bottom, height), left : min(right, width), 3]
        if part.size and not (part > 0).any():
            problems.append(f"the {side.name} of {_name(model, side)} is empty on the texture")
    if ((texture[..., 3] > 0) & (texture[..., 3] < 255)).any():
        problems.append("some pixels are half see-through; the game shows them solid or not at all")
    return problems
