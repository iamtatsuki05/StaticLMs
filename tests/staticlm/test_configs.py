"""The shipped config files must validate against the argument models."""

from pathlib import Path

import pytest

from staticlm.common.utils.file.config import load_config
from staticlm.data.prepare import PrepareArguments
from staticlm.eval.run import EvalArguments
from staticlm.train.arguments import TrainConfig
from staticlm.train.distributed import REPLACING_SECTIONS, load_deepspeed_config

CONFIG_DIR = Path(__file__).parents[2] / 'config'


@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'train').glob('*.yaml')), ids=lambda p: p.name)
def test_train_configs_validate(path: Path) -> None:
    raw = load_config(path)
    raw['training'].update(bf16=False, use_cpu=True)
    config = TrainConfig.model_validate(raw)
    args = config.training_arguments()
    assert 'output_dir' in config.training
    assert args.max_steps > 0  # the training window stream is endless, so a step budget is required


@pytest.mark.parametrize(
    ('model', 'path'),
    [
        (PrepareArguments, 'data/wikitext103_potion8m.yaml'),
        (EvalArguments, 'eval/default.yaml'),
        (EvalArguments, 'eval/lm.yaml'),
        (EvalArguments, 'eval/lm_generation.yaml'),
    ],
)
def test_other_configs_validate(model: type[PrepareArguments | EvalArguments], path: str) -> None:
    model.model_validate(load_config(CONFIG_DIR / path))


@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'deepspeed').glob('*.json')), ids=lambda p: p.name)
def test_deepspeed_configs_leave_optimizer_and_schedule_to_the_trainer(path: Path) -> None:
    config = load_deepspeed_config(str(path))
    assert config is not None
    assert not set(REPLACING_SECTIONS) & config.keys()
    # bf16 autocast by DeepSpeed keeps float32 weights and the float32 static table, as the Trainer's bf16 does.
    assert config['torch_autocast'] == {'enabled': True, 'dtype': 'bfloat16'} and config['bf16'] == {'enabled': False}
