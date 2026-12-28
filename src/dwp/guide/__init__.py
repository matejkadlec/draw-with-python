"""How to draw with this library, for agents and people. It ships with the package, so it fits the installed version."""

from __future__ import annotations

from importlib.resources import files


def topics() -> list[str]:
    """What the guide covers, the start first."""
    names = sorted(
        entry.name.removesuffix(".md") for entry in files(__name__).iterdir() if entry.name.endswith(".md")
    )
    return ["start", *(name for name in names if name != "start")]


def read(topic: str = "start") -> str:
    """The text of one topic."""
    if topic not in topics():
        raise ValueError(f"the guide has no topic {topic!r}, only {', '.join(topics())}")
    return (files(__name__) / f"{topic}.md").read_text(encoding="utf-8")
