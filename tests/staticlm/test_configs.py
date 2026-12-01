"""The shipped config files must validate against the argument models."""

from pathlib import Path

import pytest
import torch
import yaml
from transformers import SchedulerType

from staticlm import StaticLMForMaskedLM
from staticlm.eval import arguments
from staticlm.train.arguments import parse_arguments
from staticlm.train.distributed import REPLACING_SECTIONS, load_deepspeed_config
from staticlm.train.run import build_model
from tests.staticlm.config_files import write_config

CONFIG_DIR = Path(__file__).parents[2] / 'config'


@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'train').glob('*.yaml')), ids=lambda p: p.name)
def test_train_configs_build_their_model(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    arguments = parse_arguments([str(path), '--bf16', 'false', '--use_cpu', 'true'])
    assert 'output_dir' in arguments.given
    # Both would make every step wait for the GPU (docs/training.md).
    assert arguments.training_args.include_num_input_tokens_seen == 'no'
    assert arguments.training_args.logging_nan_inf_filter is False
    monkeypatch.chdir(CONFIG_DIR.parent)  # config_name is relative to the repository root
    monkeypatch.setattr('staticlm.train.run.load_static_table', lambda *args, **kwargs: torch.zeros(40, 8))
    # It reads the tokenizers of both static models; tests/staticlm/train/test_run.py checks it on local ones.
    monkeypatch.setattr('staticlm.train.run.check_same_vocabulary', lambda *args: None)
    model = build_model(arguments.model_args, arguments.data_args.mlm)
    assert model.config.vocab_size == 40
    assert isinstance(model, StaticLMForMaskedLM) == arguments.data_args.mlm


@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'train').glob('*.yaml')), ids=lambda p: p.name)
def test_train_configs_with_wsd_decay_linearly(path: Path) -> None:
    training_args = parse_arguments([str(path), '--bf16', 'false', '--use_cpu', 'true']).training_args
    # A custom_lr_scheduler (prelim_cosine in prelim_repro.yaml) runs in place of lr_scheduler_type.
    if (
        training_args.custom_lr_scheduler is None
        and training_args.lr_scheduler_type == SchedulerType.WARMUP_STABLE_DECAY
    ):
        # transformers' WSD decays with a cosine unless decay_type says otherwise.
        kwargs = training_args.lr_scheduler_kwargs
        assert isinstance(kwargs, dict) and kwargs.get('decay_type') == 'linear'


@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'eval').glob('*.yaml')), ids=lambda p: p.name)
def test_eval_configs_parse(path: Path) -> None:
    arguments.parse_arguments([str(path)])


@pytest.mark.parametrize('suffix', ['.json', '.toml'])
@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'train').glob('*.yaml')), ids=lambda p: p.name)
def test_train_configs_parse_the_same_as_json_and_toml(path: Path, suffix: str, tmp_path: Path) -> None:
    converted = write_config(tmp_path / path.with_suffix(suffix).name, yaml.safe_load(path.read_text()))
    flags = ['--bf16', 'false', '--use_cpu', 'true', '--run_name', 'run']
    assert parse_arguments([str(converted), *flags]) == parse_arguments([str(path), *flags])


@pytest.mark.parametrize('suffix', ['.json', '.toml'])
@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'eval').glob('*.yaml')), ids=lambda p: p.name)
def test_eval_configs_parse_the_same_as_json_and_toml(path: Path, suffix: str, tmp_path: Path) -> None:
    converted = write_config(tmp_path / path.with_suffix(suffix).name, yaml.safe_load(path.read_text()))
    assert arguments.parse_arguments([str(converted)]) == arguments.parse_arguments([str(path)])


@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'train' / 'ds_config').glob('*.json')), ids=lambda p: p.name)
def test_deepspeed_configs_leave_optimizer_and_schedule_to_the_trainer(path: Path) -> None:
    config = load_deepspeed_config(str(path))
    assert config is not None
    assert not set(REPLACING_SECTIONS) & config.keys()
    # Precision and batch sizes follow the Trainer's arguments.
    assert config['fp16'] == config['bf16'] == {'enabled': 'auto'}
    assert config['train_batch_size'] == config['gradient_accumulation_steps'] == config['gradient_clipping'] == 'auto'
