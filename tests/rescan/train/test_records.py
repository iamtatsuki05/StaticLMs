import json
import math
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from huggingface_hub.utils import filter_repo_objects
from pydantic import ValidationError

from rescan.train.arguments import RecordsArguments, TrainConfig
from rescan.train.records import MetaField, collect_run_meta, git_state
from rescan.train.run import build_trainer, train
from rescan.train.trainer import is_log_spaced_save_step


def _events(records: Path) -> list[dict[str, Any]]:
    lines = (records / 'progress.jsonl').read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_run_records_survive_a_resume(train_config: dict[str, Any]) -> None:
    out = Path(train_config['training']['output_dir'])
    records = out / '_rescan'
    train_config['training'].update(
        max_steps=20, save_strategy='steps', save_steps=10, include_num_input_tokens_seen=True
    )
    train(TrainConfig.model_validate(train_config))
    first_meta = (records / 'run_meta.json').read_text()

    train_config['training']['resume_from_checkpoint'] = str(out / 'checkpoint-10')
    train(TrainConfig.model_validate(train_config))

    events = [(e['event'], e['step'], e['launch']) for e in _events(records)]
    assert events == [
        ('start', 0, 0),
        ('save', 10, 0),
        ('save', 20, 0),
        ('end', 20, 0),
        ('resume', 10, 1),
        ('save', 20, 1),
        ('end', 20, 1),
    ]
    tokens_per_step = 16 * 8  # per_device_train_batch_size x max_positions
    assert [e['num_input_tokens_seen'] for e in _events(records)][:3] == [
        0,
        10 * tokens_per_step,
        20 * tokens_per_step,
    ]
    assert (records / 'run_meta.json').read_text() == first_meta
    assert json.loads(first_meta)['launch'] == 0
    assert json.loads((records / 'run_meta.1.json').read_text())['launch'] == 1
    resumed_config = TrainConfig.model_validate(yaml.safe_load((records / 'config.1.yaml').read_text()))
    assert resumed_config.training['resume_from_checkpoint'] == str(out / 'checkpoint-10')
    assert TrainConfig.model_validate(yaml.safe_load((records / 'config.yaml').read_text())).model.hidden_size == 32


def test_records_stay_out_of_a_hub_upload(train_config: dict[str, Any]) -> None:
    # Trainer.push_to_hub uploads output_dir with ignore_patterns=['_*', 'checkpoint-*'].
    final_dir = train(TrainConfig.model_validate(train_config))
    out = final_dir.parent
    files = [str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()]
    assert (out / '_rescan' / 'run_meta.json').exists()
    uploaded = list(filter_repo_objects(files, ignore_patterns=['_*', 'checkpoint-*']))
    assert uploaded and all(name.startswith('final/') for name in uploaded)


def test_disabled_records_write_nothing(train_config: dict[str, Any]) -> None:
    train_config['records'] = {'enabled': False}
    final_dir = train(TrainConfig.model_validate(train_config))
    assert sorted(p.name for p in final_dir.parent.iterdir()) == ['final']


def test_run_meta_keeps_only_listed_environment_and_sections(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SLURM_JOB_ID', '12345')
    monkeypatch.setenv('SOME_OTHER_VARIABLE', 'not recorded')
    monkeypatch.delenv('SLURM_ARRAY_TASK_ID', raising=False)
    meta, _ = collect_run_meta(
        world_size=2,
        environment=['SLURM_JOB_ID', 'SLURM_ARRAY_TASK_ID'],
        exclude=[MetaField.HOSTNAME, MetaField.COMMAND, MetaField.GIT],
    )
    assert meta['environment'] == {'SLURM_JOB_ID': '12345'}
    assert meta['world_size'] == 2
    assert set(meta) == {'time', 'world_size', 'versions', 'gpus', 'environment'}
    assert set(meta['versions']) == {'python', 'torch', 'cuda', 'transformers', 'rescan'}


def test_credential_like_environment_names_are_rejected() -> None:
    with pytest.raises(ValidationError, match='credential'):
        RecordsArguments(environment=['SLURM_JOB_ID', 'HF_TOKEN'])
    with pytest.raises(ValidationError):
        RecordsArguments.model_validate({'exclude': ['no_such_section']})


def _git(repo: Path, *args: str) -> None:
    identity = ['-c', 'user.name=test', '-c', 'user.email=test@example.com']
    subprocess.run(['git', *identity, *args], cwd=repo, check=True, capture_output=True)


def test_git_state_reports_commit_dirty_tree_and_patch(tmp_path: Path) -> None:
    assert git_state(tmp_path) == (None, '')

    _git(tmp_path, 'init', '-q')
    (tmp_path / 'tracked.txt').write_text('before\n')
    _git(tmp_path, 'add', 'tracked.txt')
    _git(tmp_path, 'commit', '-q', '-m', 'init')
    clean, patch = git_state(tmp_path)
    assert clean is not None and len(clean['commit']) == 40
    assert clean['dirty'] is False and patch == ''

    (tmp_path / 'tracked.txt').write_text('after\n')
    (tmp_path / 'new.txt').write_text('x\n')
    dirty, patch = git_state(tmp_path)
    assert dirty == {'commit': clean['commit'], 'dirty': True, 'untracked': ['new.txt']}
    assert '-before\n+after' in patch


def test_logged_metrics_are_consistent(train_config: dict[str, Any]) -> None:
    train_config['training'].update(
        max_steps=20, logging_steps=5, eval_strategy='steps', eval_steps=10, include_num_input_tokens_seen=True
    )
    trainer = build_trainer(TrainConfig.model_validate(train_config))
    trainer.train()

    train_logs = [e for e in trainer.state.log_history if 'loss' in e]
    eval_logs = [e for e in trainer.state.log_history if 'eval_loss' in e]
    assert len(train_logs) == 4 and len(eval_logs) == 2
    for e in train_logs:
        assert e['perplexity'] == pytest.approx(math.exp(e['loss']))
        assert e['param_norm'] > 0
        assert e['samples_per_second'] * e['seconds_per_step'] == pytest.approx(16)  # samples per optimizer step
        assert e['tokens_per_second'] / e['samples_per_second'] == pytest.approx(8)  # tokens per window
        assert 'max_memory_allocated_gib' not in e  # CPU run
    for e in eval_logs:
        assert e['eval_perplexity'] == pytest.approx(math.exp(e['eval_loss']))


def test_log_spaced_steps_follow_megatron_llmjp() -> None:
    saved = [step for step in range(12001) if is_log_spaced_save_step(step)]
    assert saved[:12] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30]
    assert saved[17:20] == [90, 100, 200]
    assert saved[-4:] == [9900, 10000, 11000, 12000]


def test_log_spaced_saves_replace_save_steps(train_config: dict[str, Any]) -> None:
    out = Path(train_config['training']['output_dir'])
    train_config['training'].update(max_steps=25, save_strategy='steps', save_steps=7, log_spaced_saves=True)
    train_config['records'] = {'enabled': False}
    build_trainer(TrainConfig.model_validate(train_config)).train()

    steps = sorted(int(p.name.removeprefix('checkpoint-')) for p in out.glob('checkpoint-*'))
    assert steps == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 25]


def test_log_spaced_saves_need_step_saves(train_config: dict[str, Any]) -> None:
    train_config['training'].update(log_spaced_saves=True, save_strategy='no')
    with pytest.raises(ValueError, match='save_strategy=steps'):
        build_trainer(TrainConfig.model_validate(train_config))
