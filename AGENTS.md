# draw-with-python: agent guide

This file is the entry point for every session. Sessions start without memory: what the next one needs is written
into the repository (this file, `docs/`, the issues, git history). `CLAUDE.md` only imports this file, so edit this one.

## Project

A Python library for drawing pixel art in code, made for coding agents and usable by people. It is general, but leans
toward Minecraft textures: block tiles, item and spell icons, GUI parts, mob textures with their models.

- **Owner:** Matěj. Agents do most of the work; he sets direction and judges the pictures. The repository is in
  English; answer him in the language he writes in.
- **Main user:** [Realmforge](https://github.com/matejkadlec/realmforge), his Minecraft mod, whose art is drawn with it.
- **Design and plan:** [docs/design.md](docs/design.md). Read it before the first change; it says why things are as
  they are. When a decision changes, change that file in the same pull request.
- **Work queue:** [GitHub issues](https://github.com/matejkadlec/draw-with-python/issues), one milestone per version.
  There is no Jira for this project.

## Commands

[uv](https://docs.astral.sh/uv/) manages Python and the packages. The same commands work on Linux, WSL and Windows.

```bash
uv sync --all-extras          # set up, once and after pyproject.toml changes
uv run pytest                 # tests
uv run ruff check             # lint
uv run ruff format            # format
uv run dwp guide              # the drawing guide that ships with the library
```

## Repository map

| Path | Holds |
| --- | --- |
| `src/dwp/` | the library; nothing in it knows about Minecraft except the next row |
| `src/dwp/minecraft/` | tiles, icons, GUI parts, mobs, block worlds |
| `src/dwp/guide/` | how to draw with the library, shipped inside the package |
| `examples/` | one script per sample picture, with its PNG beside it; `readme.py` enlarges them for the README |
| `skills/` | the Claude skill that points to the guide |
| `tests/` | tests, with their reference pictures in `tests/reference/` |
| `docs/` | the design and the plan |
| `CHANGELOG.md` | what changed for users, by version |

## Rules

1. **It runs in four places:** Claude's cloud, Claude Code in the cloud, WSL and Windows, on Python 3.12 to 3.14.
   So nothing is compiled at install, nothing needs a system library or `sudo`, and paths go through `pathlib`.
   Text files are opened with `encoding="utf-8"`.
2. **The core needs numpy and Pillow, nothing else.** Anything faster or heavier is an extra, and the library works
   without it. A new dependency needs a reason in `docs/design.md` and ready-made builds for Windows and Linux.
3. **Pictures are plain numpy arrays:** RGBA, `uint8`, height x width x 4. Tone maps and height maps are `float`
   arrays from 0 (dark) to 1 (light). Functions take arrays and return new ones; they don't change their input.
   A seed, a switch and every other option is given by name (`*` in the signature), so that options can be added later.
4. **Same input, same picture.** Everything with chance takes a `seed`. No global random state, no clock.
5. **Look at what you draw.** After a change that touches pictures, open the review sheet and look at it, large and
   at its real size. A green test does not say that a picture is good.
6. **Only original art.** No vanilla Minecraft textures, no other artists' work and no known characters, neither as
   input nor to trace or redraw. No image generators.
7. **Realmforge's pictures stay out.** Its logo, mobs and textures are All Rights Reserved and live in its own
   repository. Samples here are neutral ones, drawn for this library.
8. **The library takes a tool when a second picture needs it.** A one-off trick stays in the picture's script.
9. **Names say what they do.** This is written for readers who see it for the first time: clear names, type hints, a
   docstring on what is public, no dense one-liners.
10. **Public functions are a promise from v0.1.0 on.** What users notice goes into `CHANGELOG.md`; a change that breaks
    callers is marked there.
11. **The guide keeps up.** A new tool that agents should know gets its lines in `src/dwp/guide/`.

## Tests and pictures

- Pictures are compared pixel by pixel with a small tolerance, since a few edge pixels differ between platforms.
  PNG bytes are not compared.
- A reference picture changes only when the drawing was meant to change. Look at both, then write it anew with
  `uv run pytest --update-pictures`, and say in the pull request why it changed.
- CI runs on Linux and Windows. A change is done when both are green.

## Git

- Work on a branch from a fresh `origin/master`, `<type>/<slug>` (`feat/ramps`, `fix/outline-gap`), and bring it in
  through a pull request that closes its issue (`Closes #2`). One issue, one pull request.
- Conventional Commits: `feat:`, `fix:`, `docs:`, `test:`, `ci:`, `chore:`.
- Stage explicit paths and read `git diff --staged` before a commit. Secrets, scratch files and review sheets stay out.
- **A second pair of eyes before the merge:** start a fresh review agent that has not seen the work, give it the pull
  request and this file, and fix what it finds (bugs, broken promises, pictures that look wrong). This holds for
  every pull request, also for changes that come from work on another project, such as Realmforge.
- Merge your own pull request (squash) once that review has nothing serious open and CI is green on both systems. Leave
  it open when Matěj should decide something first, and ask him.
- Don't rewrite history on `master`, and don't discard uncommitted work you did not make.
- Something worth doing that the pull request does not do becomes an issue.

## Reporting to Matěj

Short and in plain words: what is different now, with the picture when there is one (before and after when it changed).
Then what ran and passed, and what was not checked. End with a question only when something waits for him.

## Releases

1. In a pull request: raise `version` in `pyproject.toml` (then `uv lock`) and date the section in `CHANGELOG.md`.
   The first release on PyPI also changes the install commands in `README.md` and `skills/draw-with-python/SKILL.md` from
   the GitHub address to plain `draw-with-python`; PyPI keeps the README of each version as it was.
2. After the merge, `master` gets the tag. Claude's cloud sessions can't push tags, so there the command goes to Matěj:

   ```bash
   git fetch origin
   git tag -a v0.1.1 -m "draw-with-python 0.1.1" origin/master
   git push origin v0.1.1
   ```
3. The tag starts `.github/workflows/release.yml`, which tests, builds and publishes to
   [PyPI](https://pypi.org/project/draw-with-python/). A version there can't be replaced, only followed by a new one.

**PyPI trusts that workflow by name** (Trusted Publishing, so there is no token): project `draw-with-python`, owner
`matejkadlec`, repository `draw-with-python`, workflow `release.yml`, environment `pypi`. A renamed file or environment
needs the same change on PyPI.

The README is also the page on PyPI, so its links and pictures need full addresses.
