from pathlib import Path

import pytest

from staticlm.common.utils.cli_utils import load_cli_config


def test_overrides_replace_top_level_and_nested_values(tmp_path: Path) -> None:
    path = tmp_path / 'c.yaml'
    path.write_text('name: run\ntraining:\n  max_steps: 10000\n  seed: 0\n')

    merged = load_cli_config(path, name='smoke', **{'training.max_steps': 50, 'model.num_hidden_layers': 4})

    assert merged == {'name': 'smoke', 'training': {'max_steps': 50, 'seed': 0}, 'model': {'num_hidden_layers': 4}}


def test_no_file_uses_overrides_only() -> None:
    assert load_cli_config(None, a=1) == {'a': 1}


def test_dotted_override_through_a_scalar_fails(tmp_path: Path) -> None:
    path = tmp_path / 'c.yaml'
    path.write_text('training: 3\n')
    with pytest.raises(TypeError, match='not a mapping'):
        load_cli_config(path, **{'training.max_steps': 50})
