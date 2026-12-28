"""The command line: ``dwp`` or ``python -m dwp``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import dwp
from dwp import guide
from dwp.minecraft import mobs


def _size(text: str) -> tuple[int, int]:
    width, _, height = text.partition("x")
    try:
        return int(width), int(height or width)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a size like 16 or 64x32") from None


def _files(paths: Sequence[Path]) -> list[Path]:
    """The given pictures, those inside given folders, and those that patterns like ``*.png`` stand for.

    The shells of Windows hand such patterns over as they are.
    """
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            here = path.glob("*.png")
        elif any(sign in str(path) for sign in "*?[") and not path.exists():
            if path.parent.is_dir():
                here = path.parent.glob(path.name)
            else:
                here = Path(path.anchor).glob(str(path.relative_to(path.anchor)))
            here = (match for match in here if match.is_file())
        else:
            here = [path]
        pictures = sorted(here)
        if not pictures:
            raise FileNotFoundError(f"no pictures in {path}")
        found += pictures
    return found


def _sheet(options: argparse.Namespace) -> int:
    files = _files(options.pictures)
    pictures = [dwp.load(path) for path in files]
    if options.before:
        if len(pictures) != 1:
            raise ValueError("--before takes one picture to compare it with")
        dwp.before_after(dwp.load(options.before), pictures[0], options.out, large=options.large)
    else:
        names = [path.stem for path in files]
        dwp.sheet(pictures, options.out, names, tiled=options.tiled, large=options.large)
    print(options.out)
    return 0


def _check(options: argparse.Namespace) -> int:
    wrong = 0
    for path in _files(options.pictures):
        problems = dwp.check(
            dwp.load(path),
            options.size,
            palette=options.palette,
            most_colors=options.most_colors,
            tile=options.tile,
        )
        wrong += bool(problems)
        print(f"{path}: {'; '.join(problems) if problems else 'fine'}")
    return 1 if wrong else 0


def _mob(options: argparse.Namespace) -> int:
    model = mobs.load_model(options.model, identifier=options.identifier)
    texture = dwp.load(options.texture)
    problems = mobs.check(model, texture)
    mobs.sheet(model, texture, options.out, large=options.large)
    print("\n".join([str(options.out), *problems]))
    return 1 if problems else 0


def _guide(options: argparse.Namespace) -> int:
    # Windows consoles may not know every character of the text
    sys.stdout.reconfigure(errors="replace") if hasattr(sys.stdout, "reconfigure") else None
    print(guide.read(options.topic))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dwp", description="Draw pixel art in code.")
    parser.add_argument("--version", action="version", version=f"draw-with-python {dwp.__version__}")
    commands = parser.add_subparsers(title="commands")

    text = commands.add_parser("guide", help="how to draw with this library; read it first")
    text.add_argument("topic", nargs="?", default="start", help=f"one of {', '.join(guide.topics())}")
    text.set_defaults(run=_guide)

    sheet = commands.add_parser("sheet", help="show pictures large and at their real size in one picture")
    sheet.add_argument("pictures", nargs="+", type=Path, help="PNG files, or folders with them")
    sheet.add_argument("-o", "--out", type=Path, default=Path("out/sheet.png"), help="where to write it")
    sheet.add_argument("--before", type=Path, help="the earlier version, to show what changed")
    sheet.add_argument("--tiled", action=argparse.BooleanOptionalAction, help="show as a wall, or don't")
    sheet.add_argument("--large", type=int, default=240, help="about how wide the enlarged picture gets")
    sheet.set_defaults(run=_sheet)

    check = commands.add_parser("check", help="find wrong sizes, soft edges, strange colours and seams")
    check.add_argument("pictures", nargs="+", type=Path, help="PNG files, or folders with them")
    check.add_argument("--size", type=_size, help="the size it has to have, 16 or 64x32")
    check.add_argument("--palette", type=Path, help="a GIMP palette (.gpl) whose colours are allowed")
    check.add_argument("--most-colors", type=int, help="how many colours are allowed")
    check.add_argument("--tile", action="store_true", help="it has to join itself on every side")
    check.set_defaults(run=_check)

    mob = commands.add_parser("mob", help="show a Minecraft mob from all sides and check its model")
    mob.add_argument("model", type=Path, help="Bedrock geometry, a .geo.json file")
    mob.add_argument("texture", type=Path, help="its texture, a PNG file")
    mob.add_argument("-o", "--out", type=Path, default=Path("out/mob.png"), help="where to write the picture")
    mob.add_argument("--identifier", help="which model, when the file holds several")
    mob.add_argument("--large", type=int, default=380, help="about how tall the large ones get")
    mob.set_defaults(run=_mob)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    options = parser.parse_args(argv)
    if not hasattr(options, "run"):
        parser.print_help()
        return 0
    try:
        return options.run(options)
    except (OSError, ValueError) as problem:
        print(f"dwp: {problem}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
