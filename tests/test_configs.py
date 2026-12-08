"""The shipped config files must validate against the argument models."""

from pathlib import Path

import pytest
import torch
import yaml
from transformers import SchedulerType

from staticlms import StaticLMForMaskedLM
from staticlms.cli.arguments import parse_arguments, parse_eval_arguments
from staticlms.cli.train import build_model
from staticlms.static_table import StaticModelFile
from staticlms.training_args import REPLACING_SECTIONS, load_deepspeed_config
from tests.config_files import write_config

CONFIG_DIR = Path(__file__).parents[1] / 'examples' / 'config'


@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'train').glob('*.yaml')), ids=lambda p: p.name)
def test_train_configs_build_their_model(path: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    arguments = parse_arguments([str(path), '--bf16', 'false', '--use_cpu', 'true'])
    assert 'output_dir' in yaml.safe_load(path.read_text())
    # Both would make every step wait for the GPU (docs/en/guides/training.md).
    assert arguments.training_args.include_num_input_tokens_seen == 'no'
    assert arguments.training_args.logging_nan_inf_filter is False
    monkeypatch.chdir(CONFIG_DIR.parents[1])  # config_name is relative to the repository root
    modeling = 'staticlms.models.static_lm.modeling_static_lm'
    (tmp_path / 'model.safetensors').touch()
    file = StaticModelFile(tmp_path / 'model.safetensors', 'org/model', 'a' * 40)
    monkeypatch.setattr(f'{modeling}.static_model_file', lambda *args: file)
    monkeypatch.setattr(f'{modeling}.read_static_table', lambda *args: torch.zeros(40, 8))
    # It reads the tokenizers of both static models; tests/cli/test_train.py checks it on local ones.
    monkeypatch.setattr(f'{modeling}._check_same_token_ids', lambda *args: None)
    model = build_model(arguments.model_args, arguments.data_args.mlm)
    assert model.config.vocab_size == 40
    assert isinstance(model, StaticLMForMaskedLM) == arguments.data_args.mlm


@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'train').glob('*.yaml')), ids=lambda p: p.name)
def test_train_configs_with_wsd_decay_linearly(path: Path) -> None:
    training_args = parse_arguments([str(path), '--bf16', 'false', '--use_cpu', 'true']).training_args
    if training_args.lr_scheduler_type == SchedulerType.WARMUP_STABLE_DECAY:
        # transformers' WSD decays with a cosine unless decay_type says otherwise.
        kwargs = training_args.lr_scheduler_kwargs
        assert isinstance(kwargs, dict) and kwargs.get('decay_type') == 'linear'


@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'eval').glob('*.yaml')), ids=lambda p: p.name)
def test_eval_configs_parse(path: Path) -> None:
    parse_eval_arguments([str(path)])


@pytest.mark.parametrize('suffix', ['.json', '.toml'])
@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'train').glob('*.yaml')), ids=lambda p: p.name)
def test_train_configs_parse_the_same_as_json_and_toml(path: Path, suffix: str, tmp_path: Path) -> None:
    converted = write_config(tmp_path / path.with_suffix(suffix).name, yaml.safe_load(path.read_text()))
    flags = ['--bf16', 'false', '--use_cpu', 'true']
    assert parse_arguments([str(converted), *flags]) == parse_arguments([str(path), *flags])


@pytest.mark.parametrize('suffix', ['.json', '.toml'])
@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'eval').glob('*.yaml')), ids=lambda p: p.name)
def test_eval_configs_parse_the_same_as_json_and_toml(path: Path, suffix: str, tmp_path: Path) -> None:
    converted = write_config(tmp_path / path.with_suffix(suffix).name, yaml.safe_load(path.read_text()))
    assert parse_eval_arguments([str(converted)]) == parse_eval_arguments([str(path)])


@pytest.mark.parametrize('path', sorted((CONFIG_DIR / 'train' / 'ds_config').glob('*.json')), ids=lambda p: p.name)
def test_deepspeed_configs_leave_optimizer_and_schedule_to_the_trainer(path: Path) -> None:
    config = load_deepspeed_config(str(path))
    assert config is not None
    assert not set(REPLACING_SECTIONS) & config.keys()
    # Precision and batch sizes follow the Trainer's arguments.
    assert config['fp16'] == config['bf16'] == {'enabled': 'auto'}
    assert config['train_batch_size'] == config['gradient_accumulation_steps'] == config['gradient_clipping'] == 'auto'
