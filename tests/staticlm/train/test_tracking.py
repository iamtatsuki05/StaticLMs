import copy
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from staticlm.train import tracking
from staticlm.train.arguments import TrackingArguments, TrainConfig
from staticlm.train.run import build_trainer, main, train
from staticlm.train.tracking import TrackerExtra
from staticlm.train.trainer import StaticLMTrainer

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
SENT_RUN_META = {'world_size', 'git', 'versions', 'gpus'}
EXTRA_METRICS = ('perplexity', 'param_norm', 'seconds_per_step', 'samples_per_second', 'tokens_per_second')


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Start without tracker variables; monkeypatch restores whatever the code under test exports."""
    for name in TRACKING_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('WANDB_CONFIG_DIR', str(tmp_path / 'wandb-config'))
    monkeypatch.setenv('WANDB_CACHE_DIR', str(tmp_path / 'wandb-cache'))
    monkeypatch.setenv('WANDB_DATA_DIR', str(tmp_path / 'wandb-data'))


def _tracked_config(train_config: dict[str, Any], report_to: str | list[str]) -> dict[str, Any]:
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
    assert tracking.default_run_name(None, now) == 'staticlm_20261130-090507_4242'


def test_cli_names_the_run_unless_the_config_does(
    train_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str | None] = []
    monkeypatch.setattr('staticlm.train.run.train', lambda config: seen.append(config.training.get('run_name')))
    monkeypatch.setenv('SLURM_JOB_ID', '77')
    overrides = {
        f'{section}.{key}': value
        for section in ('model', 'table', 'data')
        for key, value in train_config[section].items()
    }
    main(None, **overrides, **{'training.max_steps': 1})
    main(None, **overrides, **{'training.max_steps': 1, 'training.run_name': 'mine'})
    assert seen[0] is not None and seen[0].startswith('staticlm_') and seen[0].endswith('_77')
    assert seen[1] == 'mine'


def test_config_and_environment_must_agree(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    settings = {'WANDB_PROJECT': 'from-config', 'WANDB_ENTITY': None}
    environment = tracking.tracking_environment(['wandb', 'tensorboard'], str(tmp_path), 'run', settings)
    assert environment == {
        'WANDB_PROJECT': 'from-config',
        'WANDB_DIR': str(tmp_path),
        'TENSORBOARD_LOGGING_DIR': str(tmp_path / 'runs' / 'run'),
    }

    monkeypatch.setenv('WANDB_DIR', 'kept')
    assert 'WANDB_DIR' not in tracking.tracking_environment(['wandb'], str(tmp_path), 'run', settings)

    monkeypatch.setenv('WANDB_PROJECT', 'from-environment')
    with pytest.raises(ValueError, match='WANDB_PROJECT'):
        tracking.tracking_environment(['wandb'], str(tmp_path), 'run', settings)


def test_wandb_settings_need_wandb_in_report_to(train_config: dict[str, Any]) -> None:
    train_config['tracking'] = {'wandb_project': 'staticlm-test'}  # report_to stays 'none'
    with pytest.raises(ValueError, match='report_to'):
        build_trainer(TrainConfig.model_validate(train_config))


def test_wandb_tags_cannot_hold_commas() -> None:
    # WANDB_TAGS is comma-separated, so 'lr=1e-3,wd' would turn into two tags.
    with pytest.raises(ValidationError, match='comma'):
        TrackingArguments(wandb_tags=['residual', 'lr=1e-3,wd'])


@pytest.mark.parametrize('first_fails', [False, True])
def test_two_trainings_in_one_process_stay_apart(
    train_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch, first_fails: bool
) -> None:
    pytest.importorskip('tensorboard')
    pytest.importorskip('wandb')
    monkeypatch.setenv('WANDB_MODE', 'offline')
    first = _tracked_config(copy.deepcopy(train_config), ['tensorboard', 'wandb'])
    first['tracking'] = {'wandb_project': 'staticlm-first'}
    second = copy.deepcopy(first)
    second['training'].update(output_dir=str(Path(first['training']['output_dir']).parent / 'out2'), run_name='two')
    second['tracking'] = {'wandb_project': 'staticlm-second'}

    if first_fails:  # a notebook or sweep catches the error and trains again
        metrics = StaticLMTrainer.training_metrics
        calls = [0]

        def fail_once(self: StaticLMTrainer, loss: float) -> dict[str, float]:
            calls[0] += 1
            if calls[0] == 1:
                raise RuntimeError('interrupted')
            return metrics(self, loss)

        monkeypatch.setattr(StaticLMTrainer, 'training_metrics', fail_once)
        with pytest.raises(RuntimeError, match='interrupted'):
            train(TrainConfig.model_validate(first))
    else:
        train(TrainConfig.model_validate(first))
    assert not any(name in os.environ for name in ('WANDB_PROJECT', 'WANDB_DIR', 'TENSORBOARD_LOGGING_DIR'))
    train(TrainConfig.model_validate(second))

    for config in (first, second):
        out = Path(config['training']['output_dir'])
        assert [p.name for p in (out / 'runs').iterdir()] == [config['training']['run_name']]
        assert len(list((out / 'wandb').glob('offline-run-*'))) == 1


def test_missing_tracker_package_names_the_extra(
    train_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tracking.importlib.util, 'find_spec', lambda name: None)
    train_config['training']['report_to'] = ['tensorboard']
    with pytest.raises(ImportError, match=r'staticlm\[tracking\]'):
        build_trainer(TrainConfig.model_validate(train_config))


def test_tensorboard_events_carry_the_extra_metrics_and_records(
    train_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip('tensorboard')
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    config = _tracked_config(train_config, 'tensorboard')
    config['training']['hub_token'] = 'hf_FAKE_SECRET'
    monkeypatch.setattr('sys.argv', ['staticlm-train', 'cfg.yaml', '--training.hub_token=hf_FAKE_SECRET'])
    build_trainer(TrainConfig.model_validate(config)).train()

    run_dir = Path(config['training']['output_dir']) / 'runs' / config['training']['run_name']
    events = EventAccumulator(str(run_dir), size_guidance={'tensors': 0, 'scalars': 0})
    events.Reload()
    scalars = set(events.Tags()['scalars'])
    assert {f'train/{name}' for name in EXTRA_METRICS} | {'train/loss', 'eval/loss', 'eval/perplexity'} <= scalars
    texts = {
        tag.removesuffix('/text_summary'): b''.join(e.tensor_proto.string_val[0] for e in events.Tensors(tag)).decode()
        for tag in events.Tags()['tensors']
    }
    assert {'run_meta', 'staticlm_config'} <= texts.keys()
    assert not any('FAKE' in text for text in texts.values())
    meta = json.loads(texts['run_meta'].removeprefix('```json\n').removesuffix('\n```'))
    assert set(meta) == SENT_RUN_META and set(meta['git']) == {'commit', 'dirty'}
    local = json.loads((Path(config['training']['output_dir']) / '_staticlm' / 'run_meta.json').read_text())
    assert {'hostname', 'command', 'environment'} <= local.keys()


def test_tracker_run_meta_adds_only_the_listed_extras() -> None:
    meta = {
        'launch': 0,
        'time': 't',
        'world_size': 2,
        'git': {'commit': 'c', 'dirty': True, 'untracked': ['notes.txt'], 'patch': 'uncommitted.patch'},
        'versions': {'staticlm': '0'},
        'gpus': {'count': 0, 'names': []},
        'hostname': 'node',
        'environment': {'SLURM_JOB_ID': '1'},
        'command': ['staticlm-train'],
    }
    assert tracking.tracker_run_meta(meta, []) == {
        'world_size': 2,
        'git': {'commit': 'c', 'dirty': True},
        'versions': {'staticlm': '0'},
        'gpus': {'count': 0, 'names': []},
    }
    extras = [TrackerExtra.COMMAND, TrackerExtra.HOSTNAME, TrackerExtra.ENVIRONMENT, TrackerExtra.GIT_UNTRACKED]
    sent = tracking.tracker_run_meta(meta, extras)
    assert sent['git'] == {'commit': 'c', 'dirty': True, 'untracked': ['notes.txt']}
    assert (sent['hostname'], sent['command'], sent['environment']) == (
        'node',
        ['staticlm-train'],
        {'SLURM_JOB_ID': '1'},
    )
    assert tracking.tracker_run_meta({'world_size': 1, 'git': None}, extras) == {'world_size': 1, 'git': None}


def test_wandb_offline_run_gets_settings_metrics_and_records(
    train_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    wandb = pytest.importorskip('wandb')
    monkeypatch.setenv('WANDB_MODE', 'offline')
    config = _tracked_config(train_config, 'wandb')
    config['tracking'] = {'wandb_project': 'staticlm-test', 'wandb_group': 'tiny', 'wandb_tags': ['a', 'b']}
    try:
        build_trainer(TrainConfig.model_validate(config)).train()
        run = wandb.run
        assert run is not None
        assert (run.project, run.group, tuple(run.tags), run.name) == (
            'staticlm-test',
            'tiny',
            ('a', 'b'),
            'tiny_20261130-120000_local',
        )
        assert set(run.config['run_meta']) == SENT_RUN_META
        assert run.config['staticlm_config']['model']['hidden_size'] == 32
        assert {f'train/{name}' for name in EXTRA_METRICS} | {'eval/perplexity'} <= set(run.summary.keys())
    finally:
        wandb.finish()
        wandb.teardown()  # wandb keeps the settings it read from the environment until teardown
    out = Path(config['training']['output_dir'])
    assert len(list((out / 'wandb').glob('offline-run-*'))) == 1
