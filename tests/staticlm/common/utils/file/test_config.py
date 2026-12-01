from pathlib import Path

import pytest

from staticlm.common.utils.file.config import load_config

EXPECTED = {'model': {'num_hidden_layers': 1, 'conditioning': 'residual'}, 'name': 'run'}


@pytest.mark.parametrize(
    ('filename', 'text'),
    [
        ('c.json', '{"model": {"num_hidden_layers": 1, "conditioning": "residual"}, "name": "run"}'),
        ('c.yaml', 'model:\n  num_hidden_layers: 1\n  conditioning: residual\nname: run\n'),
        ('c.yml', 'model: {num_hidden_layers: 1, conditioning: residual}\nname: run\n'),
        ('c.toml', 'name = "run"\n[model]\nnum_hidden_layers = 1\nconditioning = "residual"\n'),
    ],
)
def test_load_config_reads_every_format(tmp_path: Path, filename: str, text: str) -> None:
    path = tmp_path / filename
    path.write_text(text)
    assert load_config(path) == EXPECTED


def test_load_config_rejects_unknown_extension(tmp_path: Path) -> None:
    path = tmp_path / 'c.ini'
    path.write_text('')
    with pytest.raises(ValueError, match='Unsupported'):
        load_config(path)


def test_load_config_rejects_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / 'c.yaml'
    path.write_text('- a\n- b\n')
    with pytest.raises(TypeError, match='did not return a dict'):
        load_config(path)
