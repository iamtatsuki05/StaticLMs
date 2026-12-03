from pathlib import Path

import datasets
import pytest

from tests.hub import FakeHub


@pytest.fixture(autouse=True)
def datasets_cache(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the Arrow files the tests write out of the user's datasets cache, also in the processes they start."""
    cache = tmp_path_factory.mktemp('datasets_cache')
    monkeypatch.setattr(datasets.config, 'HF_DATASETS_CACHE', cache)
    monkeypatch.setenv('HF_DATASETS_CACHE', str(cache))
    return cache


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeHub:
    """The Hub in memory (`tests.hub.FakeHub`), empty."""
    return FakeHub(monkeypatch, tmp_path / 'hub_downloads')
