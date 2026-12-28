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
from dataclasses import dataclass, field, replace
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
    ``uv`` is where its unfolded faces lie on the texture; ``Model.pack`` finds a place for boxes that have none. Two
    boxes with the same ``uv`` share their pixels.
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

    @property
    def turning_point(self) -> Place:
        """The place it is turned round: its ``pivot``, or its middle."""
        if self.pivot is not None:
            return self.pivot
        return tuple(start + size / 2 for start, size in zip(self.origin, self.size, strict=True))

    @property
    def footprint(self) -> tuple[int, int]:
        """How much of the texture its unfolded faces take: width and height."""
        wide, tall, deep = _whole(self.size)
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
            if wide == 0 or tall == 0:  # nothing of it can be seen
                box.uv = (0, 0)
                continue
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
                for name, corners, uv in unfold(bone, box):
                    yield Side(bone, box, name, _settle(corners, box, chain, pose), uv)

    def solids(self) -> list[tuple[Box, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]:
        """Every box as a solid on the resting mob: its middle, its three directions as rows, and half its size."""
        found = []
        for bone in self.bones.values():
            chain = self._chain(bone)
            for box in bone.boxes:
                half = np.array(box.size, float) / 2
                middle = (np.array(box.origin, float) + half) * (-1, 1, 1)
                points = _settle(middle + np.concatenate([np.zeros((1, 3)), np.eye(3)]), box, chain, {})
                found.append((box, points[0], points[1:] - points[0], half))
        return found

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
        others = list(self.rest.get("others", []))
        others.insert(self.rest.get("place", 0), geometry)
        return {
            "format_version": self.format_version,
            **self.rest.get("file", {}),
            "minecraft:geometry": others,
        }

    def save(self, path: str | Path) -> Path:
        """Write the model as Bedrock geometry."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_json(), indent=2)
        text = re.sub(r"\[\s+((?:-?[\d.e-]+,?\s+)+)\]", lambda found: f"[{' '.join(found[1].split())}]", text)
        path.write_text(text + "\n", encoding="utf-8", newline="\n")
        return path


def load_model(path: str | Path, *, identifier: str | None = None) -> Model:
    """Read Bedrock geometry. A file with several models needs the ``identifier`` of one; the others are kept for writing."""
    content = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    found = content.get("minecraft:geometry") if isinstance(content, dict) else None
    if not found:
        raise ValueError(f'{path} holds no "minecraft:geometry"; older formats are not read')
    names = [geometry.get("description", {}).get("identifier") for geometry in found]
    if None in names:
        raise ValueError(f"{path} holds a model without an identifier in its description")
    if identifier is None and len(found) > 1:
        raise ValueError(f"{path} holds several models, choose one with identifier: {', '.join(names)}")
    if identifier is not None and identifier not in names:
        raise ValueError(f"{path} holds no {identifier}, only {', '.join(names)}")
    place = names.index(identifier) if identifier else 0
    geometry = found[place]
    description = dict(geometry["description"])
    model = Model(
        (int(description.pop("texture_width", 16)), int(description.pop("texture_height", 16))),
        description.pop("identifier"),
    )
    model.format_version = content.get("format_version", model.format_version)
    others = {key: value for key, value in geometry.items() if key not in ("description", "bones")}
    model.rest = {
        "description": description,
        "geometry": others,
        "place": place,
        "others": found[:place] + found[place + 1 :],
        "file": {k: v for k, v in content.items() if k not in ("format_version", "minecraft:geometry")},
    }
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
    if box.pivot is not None or any(box.rotation):
        entry["pivot"] = _numbers(box.turning_point)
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


def _whole(size: Sequence[float]) -> tuple[int, ...]:
    """A size as the texture is laid out for it: GeckoLib and Blockbench leave parts of pixels out."""
    return tuple(math.floor(part + 1e-6) for part in size)


def _settle(points: NDArray[np.float64], box: Box, chain: list[Bone], pose: Pose) -> NDArray[np.float64]:
    """Turn points of a box with the box, its bone and all the bones above."""
    if any(box.rotation):
        points = _turn(points, box.rotation, box.turning_point)
    for link in chain:
        points = _turn(points, np.add(link.rotation, pose.get(link.name, (0, 0, 0))), link.pivot)
    return points


def _box_regions(box: Box, mirror: bool) -> dict[str, tuple[float, float, float, float]]:
    """Where each face of an unfolded box lies: left, top, right, bottom, with left and right swapped when mirrored."""
    wide, tall, deep = _whole(box.size)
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


def unfold(bone: Bone, box: Box) -> Iterator[tuple[str, NDArray[np.float64], NDArray[np.float64]]]:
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
        if 0 in _face_size(box, name):
            continue
        turns = 0
        if single:
            entry = box.uv.get(FACES[name])
            if entry is None:
                continue
            (left, top), size = entry["uv"], entry.get("uv_size") or _face_size(box, name)
            right, bottom = left + size[0], top + size[1]
            turns = round(entry.get("uv_rotation", 0) / 90) % 4
        elif box.uv is None:
            left, top, (right, bottom) = 0, 0, _whole(_face_size(box, name))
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


def _regions(box: Box, bone: Bone | None = None) -> list[tuple[int, int, int, int]]:
    """The parts of the texture its faces take: left, top, right, bottom in whole pixels."""
    if box.uv is None:
        return []
    ends = [(uv.min(0), uv.max(0)) for _, _, uv in unfold(bone or Bone(""), box)]
    return [(*np.floor(a).astype(int).tolist(), *np.ceil(b).astype(int).tolist()) for a, b in ends]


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
    quads = replace(quads, uv=quads.uv * _times(model, texture))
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

    ``poses`` gives them names: ``{"walks": {"left_leg": (25, 0, 0)}}``. ``large`` is about how tall the large ones get,
    a low and wide mob stays smaller.
    """
    points = model.quads().corners.reshape(-1, 3)
    if len(points) == 0:
        raise ValueError("the model has no boxes")
    around = float(np.hypot(points[:, 0], points[:, 2]).max())
    size = large / max(float(np.ptp(points[:, 1])), 2 * around / 1.5, 1.0)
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


def _times(model: Model, texture: Picture) -> int:
    """How many pixels of the texture one pixel of the model has: 1, or more on a finer texture."""
    height, width = texture.shape[:2]
    times = width // model.texture[0]
    if times < 1 or (width, height) != (model.texture[0] * times, model.texture[1] * times):
        raise ValueError(f"the texture is {width} x {height}, but the model wants {_size(model.texture)}")
    return times


def check(model: Model, texture: Picture | None = None) -> list[str]:
    """What is wrong with a model, and with its texture if given, in one sentence each. An empty list is a good sign."""
    problems = []
    for bone in model.bones.values():
        try:
            model._chain(bone)
        except ValueError as error:
            return [str(error)]
    names = {
        id(box): f"box {n} of {bone.name}"
        for bone in model.bones.values()
        for n, box in enumerate(bone.boxes, 1)
    }
    placed: list[tuple[str, list[tuple[int, int, int, int]]]] = []
    for bone in model.bones.values():
        for box in bone.boxes:
            name, regions = names[id(box)], _regions(box, bone)
            if box.uv is None:
                problems.append(f"{name} has no place on the texture yet: call pack()")
                continue
            if isinstance(box.uv, dict):
                if box.mirror if box.mirror is not None else bone.mirror:
                    problems.append(
                        f"{name} is mirrored and has a place for each face; programs differ on that"
                    )
            elif (pixels := _whole(box.size)) != tuple(box.size):
                gone = any(count == 0 < side for count, side in zip(pixels, box.size, strict=True))
                problems.append(
                    f"{name} has the size {_size(box.size)}, but pixels for {_size(pixels)}: they get stretched"
                    + (", and the sides without pixels are missing in the pictures here" if gone else "")
                )
            problems += _outside(name, regions, model.texture)
            for other, taken in placed:
                # two boxes may share their pixels on purpose, all of them or a single face's
                if any(a != b and _overlap(a, b) for a in regions for b in taken):
                    problems.append(f"{name} and {other} overlap on the texture")
            placed.append((name, regions))
    sides = [side for side in model.sides() if side.box.uv is not None]
    lowest = min((side.corners[:, 1].min() for side in sides), default=0)
    if lowest < -0.51:
        problems.append(f"it reaches {-lowest:.1f} pixels into the ground")
    problems += _flicker(names, sides)
    if texture is not None:
        try:
            problems += _unpainted(names, sides, texture, _times(model, texture))
        except ValueError as error:
            problems.append(str(error))
    return problems


def _overlap(one: tuple[int, int, int, int], two: tuple[int, int, int, int]) -> bool:
    return one[0] < two[2] and two[0] < one[2] and one[1] < two[3] and two[1] < one[3]


def _outside(name: str, regions: list[tuple[int, int, int, int]], texture: tuple[int, int]) -> list[str]:
    if not regions:
        return []
    low, high = np.array(regions)[:, :2].min(0), np.array(regions)[:, 2:].max(0)
    if (low >= 0).all() and (high <= texture).all():
        return []
    return [f"{name} reaches out of the texture: it takes {low[0]}, {low[1]} to {high[0]}, {high[1]}"]


def _listed(words: Sequence[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _flicker(names: dict[int, str], sides: list[Side]) -> list[str]:
    """Faces of two boxes in one plane that look the same way and overlap: the game can't tell which is in front."""
    if not sides:
        return []
    corners = np.array([side.corners for side in sides])
    normals = np.cross(corners[:, 3] - corners[:, 1], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    height = (normals * corners[:, 0]).sum(1)
    same = (normals @ normals.T > 1 - 1e-7) & (np.abs(height[:, None] - height) < 0.004)
    found: dict[tuple[int, int], list[str]] = {}
    for first, second in np.argwhere(np.triu(same, 1)):
        one, two = sides[first], sides[second]
        if one.box is not two.box and _covers(one.corners, two.corners):
            found.setdefault((id(one.box), id(two.box)), []).append(one.name)
    return [
        f"the {_listed(faces)} of {names[one]} lie{'s' if len(faces) == 1 else ''} in one plane with {names[two]}"
        f" and will flicker"
        for (one, two), faces in found.items()
    ]


def _covers(one: NDArray[np.float64], two: NDArray[np.float64]) -> bool:
    """Whether two rectangles in one plane overlap: no edge of either has them on different sides."""
    for corners in (one, two):
        for edge in (corners[1] - corners[0], corners[3] - corners[0]):
            along = edge / np.linalg.norm(edge)
            a, b = one @ along, two @ along
            if min(a.max(), b.max()) - max(a.min(), b.min()) < 0.01:
                return False
    return True


def _unpainted(names: dict[int, str], sides: list[Side], texture: Picture, times: int) -> list[str]:
    height, width = texture.shape[:2]
    empty: dict[int, list[str]] = {}
    for side in sides:
        left, top = np.floor(side.uv.min(0) * times).astype(int).clip(0)
        right, bottom = np.ceil(side.uv.max(0) * times).astype(int)
        part = texture[top : min(bottom, height), left : min(right, width), 3]
        if part.size and not (part > 0).any():
            empty.setdefault(id(side.box), []).append(side.name)
    problems = [
        f"the {_listed(faces)} of {names[box]} {'is' if len(faces) == 1 else 'are'} empty on the texture"
        for box, faces in empty.items()
    ]
    if ((texture[..., 3] > 0) & (texture[..., 3] < 255)).any():
        problems.append("some pixels are half see-through; the game shows them solid or not at all")
    return problems
