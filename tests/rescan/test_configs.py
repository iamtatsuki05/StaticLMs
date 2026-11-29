"""The shipped config files must validate against the argument models."""

from pathlib import Path

from rescan.common.utils.file.config import load_config
from rescan.data.prepare import PrepareArguments

CONFIG_DIR = Path(__file__).parents[2] / 'config'


def test_data_config_validates() -> None:
    PrepareArguments.model_validate(load_config(CONFIG_DIR / 'data' / 'wikitext103_potion8m.yaml'))
