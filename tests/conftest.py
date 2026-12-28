"""The ``picture`` fixture: compares what a test drew with the picture kept in ``tests/reference/``."""

from pathlib import Path

import pytest

import dwp

REFERENCE = Path(__file__).parent / "reference"
OUT = Path(__file__).parents[1] / "out" / "tests"


def pytest_addoption(parser):
    parser.addoption(
        "--update-pictures", action="store_true", help="keep what the tests draw as the new reference"
    )


@pytest.fixture
def picture(request):
    def compare(drawn, name, *, share=0.005):
        path = REFERENCE / f"{name}.png"
        if request.config.getoption("--update-pictures"):
            dwp.save(drawn, path)
            return
        assert path.exists(), f"no reference picture {name}: look at it, then run pytest --update-pictures"
        if not dwp.same(dwp.load(path), drawn, share=share):
            kept = dwp.save(drawn, OUT / f"{name}.png")
            pytest.fail(f"{name} changed; the new picture is in {kept}")

    return compare
