"""The shipped config files must validate against the argument models."""

from pathlib import Path

import pytest

from rescan.common.utils.file.config import load_config
from rescan.data.prepare import PrepareArguments
from rescan.eval.run import EvalArguments
from rescan.train.arguments import ReScanTrainingArguments, TrainConfig

CONFIG_DIR = Path(__file__).parents[2] / 'config'


@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'train').glob('*.yaml')), ids=lambda p: p.name)
def test_train_configs_validate(path: Path) -> None:
    config = TrainConfig.model_validate(load_config(path))
    args = ReScanTrainingArguments(**{**config.training, 'bf16': False, 'use_cpu': True})
    assert 'output_dir' in config.training
    assert args.max_steps > 0  # the training window stream is endless, so a step budget is required


@pytest.mark.parametrize(
    ('model', 'path'),
    [(PrepareArguments, 'data/wikitext103_potion8m.yaml'), (EvalArguments, 'eval/default.yaml')],
)
def test_other_configs_validate(model: type[PrepareArguments | EvalArguments], path: str) -> None:
    model.model_validate(load_config(CONFIG_DIR / path))
