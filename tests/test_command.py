import subprocess
import sys

import pytest

import dwp
from dwp.__main__ import main


def test_version_is_printed(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert dwp.__version__ in capsys.readouterr().out


def test_runs_as_a_module():
    run = subprocess.run([sys.executable, "-m", "dwp"], capture_output=True, text=True, check=True)
    assert "usage: dwp" in run.stdout
