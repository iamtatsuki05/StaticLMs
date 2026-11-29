import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from rescan.train import tracking
from rescan.train.arguments import TrainConfig
from rescan.train.run import build_trainer, main

TRACKING_VARIABLES = (
    'WANDB_PROJECT',
    'WANDB_ENTITY',
    'WANDB_RUN_GROUP',
    'WANDB_TAGS',
    'WANDB_DIR',
    'WANDB_MODE',
    'WANDB_API_KEY',
    'TENSORBOARD_LOGGING_DIR',
    'SLURM_JOB_ID',
)
EXTRA_METRICS = ('perplexity', 'param_norm', 'seconds_per_step', 'samples_per_second', 'tokens_per_second')


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Start without tracker variables; monkeypatch restores whatever the code under test exports."""
    for name in TRACKING_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('WANDB_CONFIG_DIR', str(tmp_path / 'wandb-config'))
    monkeypatch.setenv('WANDB_CACHE_DIR', str(tmp_path / 'wandb-cache'))
    monkeypatch.setenv('WANDB_DATA_DIR', str(tmp_path / 'wandb-data'))


def _tracked_config(train_config: dict[str, Any], report_to: str) -> dict[str, Any]:
    train_config['training'].update(
        max_steps=10,
        logging_steps=5,
        eval_strategy='steps',
        eval_steps=10,
        include_num_input_tokens_seen=True,
        report_to=report_to,
        run_name='tiny_20261130-120000_local',
    )
    return train_config


def test_default_run_name_uses_config_stem_time_and_job(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 11, 30, 9, 5, 7)
    assert tracking.default_run_name('config/train/default.yaml', now) == 'default_20261130-090507_local'
    monkeypatch.setenv('SLURM_JOB_ID', '4242')
    assert tracking.default_run_name(None, now) == 'rescan_20261130-090507_4242'


def test_cli_names_the_run_unless_the_config_does(
    train_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str | None] = []
    monkeypatch.setattr('rescan.train.run.train', lambda config: seen.append(config.training.get('run_name')))
    monkeypatch.setenv('SLURM_JOB_ID', '77')
    overrides = {
        f'{section}.{key}': value
        for section in ('model', 'table', 'data')
        for key, value in train_config[section].items()
    }
    main(None, **overrides, **{'training.max_steps': 1})
    main(None, **overrides, **{'training.max_steps': 1, 'training.run_name': 'mine'})
    assert seen[0] is not None and seen[0].startswith('rescan_') and seen[0].endswith('_77')
    assert seen[1] == 'mine'


def test_config_and_environment_must_agree(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    settings = {'WANDB_PROJECT': 'from-config', 'WANDB_ENTITY': None}
    required, defaults = tracking.tracking_environment(['wandb', 'tensorboard'], str(tmp_path), 'run', settings)
    assert required == {'WANDB_PROJECT': 'from-config'}
    assert defaults == {'WANDB_DIR': str(tmp_path), 'TENSORBOARD_LOGGING_DIR': str(tmp_path / 'runs' / 'run')}

    monkeypatch.setenv('WANDB_DIR', 'kept')
    tracking.apply_tracking_environment(required, defaults)
    assert os.environ['WANDB_PROJECT'] == 'from-config' and os.environ['WANDB_DIR'] == 'kept'

    monkeypatch.setenv('WANDB_PROJECT', 'from-environment')
    with pytest.raises(ValueError, match='WANDB_PROJECT'):
        tracking.apply_tracking_environment(required, defaults)


def test_missing_tracker_package_names_the_extra(
    train_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tracking.importlib.util, 'find_spec', lambda name: None)
    train_config['training']['report_to'] = ['tensorboard']
    with pytest.raises(ImportError, match=r'rescan\[tracking\]'):
        build_trainer(TrainConfig.model_validate(train_config))


def test_tensorboard_events_carry_the_extra_metrics_and_records(train_config: dict[str, Any]) -> None:
    pytest.importorskip('tensorboard')
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    config = _tracked_config(train_config, 'tensorboard')
    build_trainer(TrainConfig.model_validate(config)).train()

    run_dir = Path(config['training']['output_dir']) / 'runs' / config['training']['run_name']
    events = EventAccumulator(str(run_dir), size_guidance={'tensors': 0, 'scalars': 0})
    events.Reload()
    scalars = set(events.Tags()['scalars'])
    assert {f'train/{name}' for name in EXTRA_METRICS} | {'train/loss', 'eval/loss', 'eval/perplexity'} <= scalars
    texts = {tag.removesuffix('/text_summary') for tag in events.Tags()['tensors']}
    assert {'run_meta', 'rescan_config'} <= texts


def test_wandb_offline_run_gets_settings_metrics_and_records(
    train_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    wandb = pytest.importorskip('wandb')
    monkeypatch.setenv('WANDB_MODE', 'offline')
    config = _tracked_config(train_config, 'wandb')
    config['tracking'] = {'wandb_project': 'rescan-test', 'wandb_group': 'tiny', 'wandb_tags': ['a', 'b']}
    try:
        build_trainer(TrainConfig.model_validate(config)).train()
        run = wandb.run
        assert run is not None
        assert (run.project, run.group, tuple(run.tags), run.name) == (
            'rescan-test',
            'tiny',
            ('a', 'b'),
            'tiny_20261130-120000_local',
        )
        assert run.config['run_meta']['launch'] == 0
        assert run.config['rescan_config']['model']['hidden_size'] == 32
        assert {f'train/{name}' for name in EXTRA_METRICS} | {'eval/perplexity'} <= set(run.summary.keys())
    finally:
        wandb.finish()
    out = Path(config['training']['output_dir'])
    assert len(list((out / 'wandb').glob('offline-run-*'))) == 1
