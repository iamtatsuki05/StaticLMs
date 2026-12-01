from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from staticlm.train import tracking
from staticlm.train.arguments import parse_arguments
from staticlm.train.run import build_trainer
from tests.staticlm.train.conftest import Parse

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
    """Start without tracker variables; monkeypatch restores whatever the test sets."""
    for name in TRACKING_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('WANDB_CONFIG_DIR', str(tmp_path / 'wandb-config'))
    monkeypatch.setenv('WANDB_CACHE_DIR', str(tmp_path / 'wandb-cache'))
    monkeypatch.setenv('WANDB_DATA_DIR', str(tmp_path / 'wandb-data'))


def _tracked_config(train_config: dict[str, Any], report_to: str | list[str]) -> dict[str, Any]:
    train_config.update(
        max_steps=10,
        logging_steps=5,
        eval_strategy='steps',
        eval_steps=10,
        report_to=report_to,
        run_name='tiny_20261130-120000_local',
    )
    return train_config


def test_default_run_name_uses_config_stem_time_and_job(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 11, 30, 9, 5, 7)
    assert tracking.default_run_name('config/train/default.yaml', now) == 'default_20261130-090507_local'
    monkeypatch.setenv('SLURM_JOB_ID', '4242')
    assert tracking.default_run_name(None, now) == 'staticlm_20261130-090507_4242'


def test_the_run_is_named_unless_the_arguments_name_it(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('SLURM_JOB_ID', '77')
    from_file = parse(train_config).training_args.run_name  # the file is train.yaml
    assert from_file is not None and from_file.startswith('train_') and from_file.endswith('_77')
    from_flags = parse_arguments([f'--{key}={value}' for key, value in train_config.items()])
    assert from_flags.training_args.run_name is not None and from_flags.training_args.run_name.startswith('staticlm_')
    assert parse(train_config, '--run_name', 'mine').training_args.run_name == 'mine'


def test_missing_tracker_package_names_the_extra(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tracking.importlib.util, 'find_spec', lambda name: None)
    train_config['report_to'] = ['tensorboard']
    with pytest.raises(ImportError, match=r'staticlm\[tracking\]'):
        build_trainer(parse(train_config))


def test_tensorboard_events_carry_the_extra_metrics(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip('tensorboard')
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    config = _tracked_config(train_config, 'tensorboard')
    run_dir = Path(config['output_dir']) / 'runs' / config['run_name']
    monkeypatch.setenv('TENSORBOARD_LOGGING_DIR', str(run_dir))
    build_trainer(parse(config)).train()

    events = EventAccumulator(str(run_dir), size_guidance={'tensors': 0, 'scalars': 0})
    events.Reload()
    scalars = set(events.Tags()['scalars'])
    assert {f'train/{name}' for name in EXTRA_METRICS} | {'train/loss', 'eval/loss', 'eval/perplexity'} <= scalars


def test_wandb_offline_run_gets_settings_and_metrics(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch
) -> None:
    wandb = pytest.importorskip('wandb')
    config = _tracked_config(train_config, 'wandb')
    out = Path(config['output_dir'])
    out.mkdir(parents=True)
    for name, value in {
        'WANDB_MODE': 'offline',
        'WANDB_DIR': str(out),
        'WANDB_PROJECT': 'staticlm-test',
        'WANDB_RUN_GROUP': 'tiny',
        'WANDB_TAGS': 'a,b',
    }.items():
        monkeypatch.setenv(name, value)
    try:
        build_trainer(parse(config)).train()
        run = wandb.run
        assert run is not None
        assert (run.project, run.group, tuple(run.tags), run.name) == (
            'staticlm-test',
            'tiny',
            ('a', 'b'),
            'tiny_20261130-120000_local',
        )
        assert {f'train/{name}' for name in EXTRA_METRICS} | {'eval/perplexity'} <= set(run.summary.keys())
    finally:
        wandb.finish()
        wandb.teardown()  # wandb keeps the settings it read from the environment until teardown
    assert len(list((out / 'wandb').glob('offline-run-*'))) == 1
