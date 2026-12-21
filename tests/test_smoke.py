"""Smoke tests for the Kognos alpha scaffold."""

import subprocess
import sys

import kognos
from kognos.cli import main


def test_version() -> None:
    assert kognos.__version__ == "0.0.1"


def test_describe() -> None:
    info = kognos.describe()
    assert info["name"] == "Kognos"
    assert info["version"] == "0.0.1"
    assert info["homepage"] == "https://github.com/mze3e/kognos"


def test_cli_info(capsys) -> None:
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "version: 0.0.1" in out


def test_cli_version_flag() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "kognos", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "kognos 0.0.1"
