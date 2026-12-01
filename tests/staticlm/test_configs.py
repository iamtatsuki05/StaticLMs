"""The shipped config files must validate against the argument models."""

from pathlib import Path

import pytest
import torch

from staticlm.common.utils.file.config import load_config
from staticlm.data.prepare import PrepareArguments
from staticlm.eval.run import EvalArguments
from staticlm.train.arguments import parse_arguments
from staticlm.train.distributed import REPLACING_SECTIONS, load_deepspeed_config
from staticlm.train.run import build_model

CONFIG_DIR = Path(__file__).parents[2] / 'config'


@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'train').glob('*.yaml')), ids=lambda p: p.name)
def test_train_configs_build_their_model(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    arguments = parse_arguments([str(path), '--bf16', 'false', '--use_cpu', 'true'])
    assert 'output_dir' in arguments.given
    assert arguments.training_args.max_steps > 0  # the training window stream is endless, so a step budget is required
    # Both would make every step wait for the GPU (docs/training.md).
    assert arguments.training_args.include_num_input_tokens_seen == 'no'
    assert arguments.training_args.logging_nan_inf_filter is False
    monkeypatch.chdir(CONFIG_DIR.parent)  # config_name is relative to the repository root
    monkeypatch.setattr('staticlm.train.run.load_static_table', lambda *args, **kwargs: torch.zeros(40, 8))
    model = build_model(arguments.model_args, arguments.data_args.mlm)
    assert model.config.vocab_size == 40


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


@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'train' / 'ds_config').glob('*.json')), ids=lambda p: p.name)
def test_deepspeed_configs_leave_optimizer_and_schedule_to_the_trainer(path: Path) -> None:
    config = load_deepspeed_config(str(path))
    assert config is not None
    assert not set(REPLACING_SECTIONS) & config.keys()
    # Precision and batch sizes follow the Trainer's arguments.
    assert config['fp16'] == config['bf16'] == {'enabled': 'auto'}
    assert config['train_batch_size'] == config['gradient_accumulation_steps'] == config['gradient_clipping'] == 'auto'
