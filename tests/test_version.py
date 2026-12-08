"""`pyproject.toml` is the only place the version is written; the package must report the same value."""

import tomllib
from pathlib import Path

import staticlms


def test_version_matches_pyproject() -> None:
    pyproject = Path(__file__).resolve().parents[1] / 'pyproject.toml'
    with pyproject.open('rb') as f:
        assert staticlms.__version__ == tomllib.load(f)['project']['version']
