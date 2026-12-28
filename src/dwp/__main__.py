"""The command line: ``dwp`` or ``python -m dwp``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import dwp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dwp", description="Draw pixel art in code.")
    parser.add_argument("--version", action="version", version=f"draw-with-python {dwp.__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
