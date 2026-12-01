import json
import logging
import math
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from datasets import Dataset
from huggingface_hub.utils import filter_repo_objects

from staticlm.train import records
from staticlm.train.arguments import parse_arguments
from staticlm.train.records import MetaField, collect_run_meta, git_state
from staticlm.train.run import build_trainer, train
from staticlm.train.trainer import is_log_spaced_save_step, optimizer_state_metrics
from tests.staticlm.train.conftest import Parse


def _events(records: Path) -> list[dict[str, Any]]:
    lines = (records / 'progress.jsonl').read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_run_records_survive_a_resume(train_config: dict[str, Any], parse: Parse) -> None:
    out = Path(train_config['output_dir'])
    records = out / '_staticlm'
    train_config.update(max_steps=20, save_strategy='steps', save_steps=10)
    train(parse(train_config))
    first_meta = (records / 'run_meta.json').read_text()

    train_config['resume_from_checkpoint'] = str(out / 'checkpoint-10')
    train(parse(train_config))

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
    tokens_per_step = 16 * 8  # per_device_train_batch_size x max_position_embeddings
    assert [e['num_input_tokens_seen'] for e in _events(records)] == [step * tokens_per_step for _, step, _ in events]
    assert (records / 'run_meta.json').read_text() == first_meta
    assert json.loads(first_meta)['launch'] == 0
    assert json.loads((records / 'run_meta.1.json').read_text())['launch'] == 1
    # The saved configs are flat argument files that staticlm-train reads back.
    resumed = parse_arguments([str(records / 'config.1.yaml')])
    assert resumed.training_args.resume_from_checkpoint == str(out / 'checkpoint-10')
    first = parse_arguments([str(records / 'config.yaml')])
    assert first.model_args.config_overrides == train_config['config_overrides']
    assert first.training_args.resume_from_checkpoint is None


def test_records_stay_out_of_a_hub_upload(train_config: dict[str, Any], parse: Parse) -> None:
    # Trainer.push_to_hub uploads output_dir with ignore_patterns=['_*', 'checkpoint-*'].
    final_dir = train(parse(train_config))
    out = final_dir.parent
    files = [str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()]
    assert (out / '_staticlm' / 'run_meta.json').exists()
    uploaded = list(filter_repo_objects(files, ignore_patterns=['_*', 'checkpoint-*']))
    assert uploaded and all(name.startswith('final/') for name in uploaded)


def test_secrets_are_masked_in_the_saved_config_and_command(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_config['hub_token'] = 'hf_FAKE_SECRET'
    monkeypatch.setattr(
        'sys.argv',
        ['staticlm-train', 'cfg.yaml', '--hub_token=hf_FAKE_SECRET', '--api_key', 'sk-FAKE', '--seed=1'],
    )
    records = train(parse(train_config)).parent / '_staticlm'

    saved = yaml.safe_load((records / 'config.yaml').read_text())
    assert saved['hub_token'] == '<HUB_TOKEN>'  # the rule of TrainingArguments.to_dict
    command = json.loads((records / 'run_meta.json').read_text())['command']
    assert command == [
        'staticlm-train',
        'cfg.yaml',
        '--hub_token=<MASKED>',
        '--api_key',
        '<MASKED>',
        '--seed=1',
    ]
    assert not any('FAKE' in (records / name).read_text() for name in ('config.yaml', 'run_meta.json'))


def test_disabled_records_write_nothing(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['save_run_records'] = False
    final_dir = train(parse(train_config))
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
    assert set(meta['versions']) == {'python', 'torch', 'cuda', 'transformers', 'staticlm'}


def test_credential_like_environment_names_are_rejected(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ValueError, match='credential'):
        parse(train_config, '--run_records_environment', 'SLURM_JOB_ID', 'HF_TOKEN')
    with pytest.raises(ValueError, match='no_such_section'):
        parse(train_config, '--run_records_exclude', 'no_such_section')


def _git(repo: Path, *args: str) -> None:
    identity = ['-c', 'user.name=test', '-c', 'user.email=test@example.com']
    subprocess.run(['git', *identity, *args], cwd=repo, check=True, capture_output=True)


def _staticlm_checkout(root: Path, name: str = 'staticlm') -> Path:
    """A git repository laid out like staticlm's: `pyproject.toml` naming the project and the package in `src/staticlm`."""
    package = root / 'src' / 'staticlm'
    package.mkdir(parents=True)
    (root / 'pyproject.toml').write_text(f'[project]\nname = "{name}"\n')
    (package / '__init__.py').write_text('')
    _git(root, 'init', '-q')
    _git(root, 'add', '.')
    _git(root, 'commit', '-q', '-m', 'init')
    return package


def test_git_state_reports_commit_dirty_tree_and_patch(tmp_path: Path) -> None:
    package = _staticlm_checkout(tmp_path)
    clean, patch = git_state(package)
    assert clean is not None and len(clean['commit']) == 40
    assert clean['dirty'] is False and patch == b''

    (package / '__init__.py').write_text('x = 1\n')
    (tmp_path / 'new.txt').write_text('x\n')
    dirty, patch = git_state(package)
    assert dirty == {'commit': clean['commit'], 'dirty': True, 'untracked': ['new.txt']}
    assert b'+x = 1' in patch


def test_git_state_keeps_a_non_utf8_diff_as_bytes(tmp_path: Path) -> None:
    package = _staticlm_checkout(tmp_path)
    (tmp_path / 'latin1.txt').write_bytes(b'caf\xe9\n')
    _git(tmp_path, 'add', '.')
    _git(tmp_path, 'commit', '-q', '-m', 'latin-1 file')
    (tmp_path / 'latin1.txt').write_bytes(b'caf\xe9 2\n')

    info, patch = git_state(package)
    assert info is not None and info['dirty'] is True
    assert b'+caf\xe9 2' in patch


def test_git_state_ignores_repositories_that_are_not_staticlm(tmp_path: Path) -> None:
    assert git_state(tmp_path) == (None, b'')  # not in a checkout

    # staticlm installed from a wheel into the virtualenv of another project, or under a $HOME kept in git.
    other = tmp_path / 'other'
    other.mkdir()
    _git(other, 'init', '-q')
    (other / 'settings.env').write_text('API=old\n')
    _git(other, 'add', '.')
    _git(other, 'commit', '-q', '-m', 'init')
    (other / 'settings.env').write_text('API=changed\n')
    site_package = other / '.venv' / 'lib' / 'python3.12' / 'site-packages' / 'staticlm'
    site_package.mkdir(parents=True)
    assert git_state(site_package) == (None, b'')

    # Same layout, but the project is not staticlm.
    assert git_state(_staticlm_checkout(tmp_path / 'fork', name='not-staticlm')) == (None, b'')


def test_sections_that_fail_are_null_with_one_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(*args: object) -> str:
        raise OSError('no such thing')

    monkeypatch.setattr(records.socket, 'gethostname', fail)
    monkeypatch.setattr(records, 'version', fail)
    with caplog.at_level(logging.WARNING, logger=records.__name__):
        meta, _ = collect_run_meta(world_size=1, environment=[], exclude=[MetaField.GIT])

    assert meta['hostname'] is None and meta['versions'] is None
    assert meta['gpus'] is not None and meta['command'] is not None
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert 'hostname' in warnings[0].getMessage() and 'versions' in warnings[0].getMessage()


def test_git_failing_inside_a_staticlm_checkout_is_null_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    package = _staticlm_checkout(tmp_path)
    monkeypatch.setenv('PATH', str(tmp_path / 'no-git-here'))  # git missing, as in a container image without it
    with caplog.at_level(logging.WARNING, logger=records.__name__):
        meta, patch = collect_run_meta(world_size=1, environment=[], exclude=[], package_dir=package)

    assert meta['git'] is None and patch == b''
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and 'git' in warnings[0]


def test_uncommitted_patch_is_capped(tmp_path: Path) -> None:
    package = _staticlm_checkout(tmp_path)
    (package / '__init__.py').write_text('x = 1\n' * 1000)

    meta, patch = collect_run_meta(world_size=1, environment=[], exclude=[], max_patch_bytes=100, package_dir=package)
    assert len(patch) == 100
    assert meta['git']['patch_truncated'] is True and meta['git']['patch_bytes'] > 6000

    meta, patch = collect_run_meta(
        world_size=1, environment=[], exclude=[], max_patch_bytes=10**6, package_dir=package
    )
    assert meta['git']['patch_truncated'] is False and len(patch) == meta['git']['patch_bytes']


def test_optimizer_state_metrics_match_adam_state() -> None:
    a, b = torch.nn.Parameter(torch.tensor([3.0, -4.0])), torch.nn.Parameter(torch.tensor([[12.0]]))
    optimizer = torch.optim.AdamW([a, b], lr=0.1, betas=(0.5, 0.5), weight_decay=0.0)
    assert optimizer_state_metrics(optimizer) == {}  # no state before the first step
    (a.sum() + 2 * b.sum()).backward()
    optimizer.step()

    metrics = optimizer_state_metrics(optimizer)
    # One step from zero: exp_avg = 0.5 * grad, exp_avg_sq = 0.5 * grad^2, with grad (1, 1) and (2).
    assert metrics['optimizer/momentum_l1'] == pytest.approx(2.0)
    assert metrics['optimizer/momentum_l2'] == pytest.approx(math.sqrt(1.5))
    assert metrics['optimizer/momentum_abs_max'] == pytest.approx(1.0)
    assert metrics['optimizer/variance_l1'] == pytest.approx(3.0)
    assert metrics['optimizer/variance_abs_max'] == pytest.approx(2.0)
    assert metrics['optimizer/variance_sqrt_l2'] == pytest.approx(math.sqrt(3.0))
    weights = torch.cat([a.detach().flatten(), b.detach().flatten()])
    assert metrics['optimizer/weight_l2'] == pytest.approx(weights.norm().item())
    assert metrics['optimizer/weight_abs_max'] == pytest.approx(weights.abs().max().item())
    assert len(metrics) == 12


def test_optimizer_state_metrics_skip_other_optimizers() -> None:
    weight = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.SGD([weight], lr=0.1, momentum=0.9)
    weight.sum().backward()
    optimizer.step()
    assert optimizer_state_metrics(optimizer) == {}


def test_logged_metrics(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(max_steps=20, logging_steps=5, eval_strategy='steps', eval_steps=10)
    trainer = build_trainer(parse(train_config))
    trainer.train()

    train_logs = [e for e in trainer.state.log_history if 'loss' in e]
    eval_logs = [e for e in trainer.state.log_history if 'eval_loss' in e]
    assert len(train_logs) == 4 and len(eval_logs) == 2
    for e in train_logs:
        assert e['perplexity'] == pytest.approx(math.exp(e['loss']))
        assert e['param_norm'] > 0
        assert e['batch_size'] == trainer.args.per_device_train_batch_size
        assert e['consumed_samples'] == e['step'] * e['batch_size']
        assert e['optimizer/weight_l2'] == pytest.approx(e['param_norm'], rel=1e-5)
        assert e['optimizer/variance_sqrt_abs_max'] == pytest.approx(math.sqrt(e['optimizer/variance_abs_max']))
        assert e['optimizer/momentum_l1'] > 0
        assert {'seconds_per_step', 'samples_per_second', 'tokens_per_second'} <= e.keys()
        assert 'max_memory_allocated_gib' not in e  # CPU run
    for e in eval_logs:
        assert e['eval_perplexity'] == pytest.approx(math.exp(e['eval_loss']))


TOKENS_PER_STEP = 16 * 8  # blocks per optimizer step x max_position_embeddings of the tiny config


def _check_token_counts(log_history: list[dict[str, Any]], first_step: int = 0) -> None:
    train_logs = [e for e in log_history if 'loss' in e and e['step'] > first_step]
    assert train_logs
    for e in log_history:
        assert e['num_input_tokens_seen'] == e['step'] * TOKENS_PER_STEP
    for e in train_logs:
        assert e['tokens_per_second'] * e['seconds_per_step'] == pytest.approx(TOKENS_PER_STEP)
        assert e['tokens_per_second'] == pytest.approx(e['samples_per_second'] * 8)


@pytest.mark.parametrize(
    'batch', [{}, {'per_device_train_batch_size': 4, 'gradient_accumulation_steps': 4}], ids=['plain', 'accumulated']
)
def test_token_counts_follow_from_steps_without_the_trainers_count(
    train_config: dict[str, Any], parse: Parse, batch: dict[str, int]
) -> None:
    train_config.update(max_steps=20, logging_steps=5, eval_strategy='steps', eval_steps=10, **batch)
    trainer = build_trainer(parse(train_config))
    assert trainer.args.include_num_input_tokens_seen == 'no' and not trainer.args.logging_nan_inf_filter
    trainer.train()

    _check_token_counts(trainer.state.log_history)
    assert trainer.state.num_input_tokens_seen == 20 * TOKENS_PER_STEP


def test_token_counts_restart_from_the_checkpoint_step(train_config: dict[str, Any], parse: Parse) -> None:
    out = Path(train_config['output_dir'])
    train_config.update(max_steps=20, logging_steps=5, save_strategy='steps', save_steps=10)
    build_trainer(parse(train_config)).train()
    state_file = out / 'checkpoint-10' / 'trainer_state.json'
    saved = json.loads(state_file.read_text())
    assert saved['num_input_tokens_seen'] == 10 * TOKENS_PER_STEP
    # A checkpoint saved without any token count, as staticlm saved them before it counted tokens itself.
    state_file.write_text(json.dumps({**saved, 'num_input_tokens_seen': 0}))

    resumed = build_trainer(parse(train_config))
    resumed.train(resume_from_checkpoint=str(out / 'checkpoint-10'))
    _check_token_counts(resumed.state.log_history, first_step=10)
    resume_event = [e for e in _events(out / '_staticlm') if e['event'] == 'resume']
    assert [e['num_input_tokens_seen'] for e in resume_event] == [10 * TOKENS_PER_STEP]


def test_token_count_is_exact_when_the_partial_batch_is_dropped(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    # 40 blocks in batches of 16 end each epoch with a batch of 8; dataloader_drop_last skips it.
    train_config.update(max_train_samples=40, max_steps=6, dataloader_drop_last=True)
    counted = build_trainer(parse(train_config))
    counted.train()
    train_config.update(output_dir=str(tmp_path / 'read'), include_num_input_tokens_seen='all')
    read = build_trainer(parse(train_config))
    read.train()

    assert counted.state.epoch == 3
    assert counted.state.num_input_tokens_seen == read.state.num_input_tokens_seen == 6 * TOKENS_PER_STEP


def test_the_trainers_own_token_count_replaces_staticlms(train_config: dict[str, Any], parse: Parse) -> None:
    # non_padding leaves out the [PAD] id 0 that the training text holds, so the two counts differ.
    Path(train_config['train_file']).write_text('w0 w1 [PAD] w2 w3\n' * 200)
    out = Path(train_config['output_dir'])
    train_config.update(max_steps=20, logging_steps=5, include_num_input_tokens_seen='non_padding')
    trainer = build_trainer(parse(train_config))
    trainer.train()

    counted = trainer.state.num_input_tokens_seen
    assert 0 < counted < 20 * TOKENS_PER_STEP
    train_logs = [e for e in trainer.state.log_history if 'loss' in e]
    assert train_logs[-1]['num_input_tokens_seen'] == counted
    assert all(e['tokens_per_second'] * e['seconds_per_step'] < TOKENS_PER_STEP for e in train_logs)
    assert [e['num_input_tokens_seen'] for e in _events(out / '_staticlm') if e['event'] == 'end'] == [counted]


def test_counting_block_tokens_rejects_split_batches(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['accelerator_config'] = {'split_batches': True}
    with pytest.raises(ValueError, match='split_batches'):
        build_trainer(parse(train_config))


def test_counting_block_tokens_needs_blocks_of_one_length(train_config: dict[str, Any], parse: Parse) -> None:
    trainer = build_trainer(parse(train_config))
    assert isinstance(trainer.train_dataset, Dataset)
    texts = Dataset.from_dict({'input_ids': [[5, 6], [5, 6, 7]]})
    for dataset in (texts, trainer.train_dataset.to_list()):
        with pytest.raises(TypeError, match='include_num_input_tokens_seen'):
            type(trainer)(model=trainer.model, args=trainer.args, train_dataset=dataset)


def _nan_from_step(step: int, compute_loss: Callable[..., Any]) -> Callable[..., Any]:
    calls = [0]

    def nan_loss(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        loss = compute_loss(*args, **kwargs)
        return loss * float('nan') if calls[0] >= step else loss

    return nan_loss


def test_a_nan_loss_stops_training_before_the_next_save(train_config: dict[str, Any], parse: Parse) -> None:
    out = Path(train_config['output_dir'])
    train_config.update(max_steps=20, logging_steps=5, save_strategy='steps', save_steps=5)
    trainer = build_trainer(parse(train_config))
    trainer.compute_loss = _nan_from_step(7, trainer.compute_loss)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match='up to 10 is nan'):
        trainer.train()

    assert trainer.state.log_history[-1]['step'] == 10 and math.isnan(trainer.state.log_history[-1]['loss'])
    assert sorted(p.name for p in out.glob('checkpoint-*')) == ['checkpoint-5']


def test_a_nan_loss_after_the_last_log_stops_before_the_final_model(
    train_config: dict[str, Any], parse: Parse
) -> None:
    # train() saves the final model only after trainer.train() returns.
    train_config.update(max_steps=12, logging_steps=5)
    trainer = build_trainer(parse(train_config))
    trainer.compute_loss = _nan_from_step(12, trainer.compute_loss)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match='up to 12 is nan'):
        trainer.train()

    assert [e['step'] for e in trainer.state.log_history if 'loss' in e] == [5, 10]
    assert math.isnan(trainer.state.log_history[-1]['train_loss'])


def test_the_nan_filter_logs_through_a_nan_loss(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(max_steps=20, logging_steps=5, logging_nan_inf_filter=True)
    trainer = build_trainer(parse(train_config))
    trainer.compute_loss = _nan_from_step(7, trainer.compute_loss)  # type: ignore[method-assign]
    trainer.train()

    assert trainer.state.global_step == 20
    assert all(math.isfinite(e['loss']) for e in trainer.state.log_history if 'loss' in e)


SLOW = 2.0  # seconds; a CPU step of the tiny model takes a few milliseconds, tens under a loaded test run


def _slowed_once(method: Callable[..., Any]) -> Callable[..., Any]:
    calls = [0]

    def slow(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        if calls[0] == 1:
            time.sleep(SLOW)
        return method(*args, **kwargs)

    return slow


def test_throughput_leaves_out_evaluation_and_saving(train_config: dict[str, Any], parse: Parse) -> None:
    # Evaluation at steps 5, 10 and 15, a checkpoint at step 10 (saved after that evaluation), a log every 5 steps.
    # The first evaluation and the first save are slow. Counted, the evaluation would land in steps 6-10 and the
    # save in steps 11-15.
    train_config.update(
        max_steps=15, logging_steps=5, eval_strategy='steps', eval_steps=5, save_strategy='steps', save_steps=10
    )
    train_config['save_run_records'] = False
    trainer = build_trainer(parse(train_config))
    trainer.evaluate = _slowed_once(trainer.evaluate)  # type: ignore[method-assign]
    trainer._save_checkpoint = _slowed_once(trainer._save_checkpoint)  # type: ignore[method-assign]
    trainer.train()

    intervals = [e['seconds_per_step'] for e in trainer.state.log_history if 'loss' in e]
    assert len(intervals) == 3
    assert max(intervals[1:]) < SLOW / 5 / 2


@pytest.mark.parametrize('eval_on_start', [False, True])  # with True, an evaluation runs before the replay
def test_throughput_after_a_resume_leaves_out_the_skipped_data(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch, eval_on_start: bool
) -> None:
    out = Path(train_config['output_dir'])
    train_config.update(max_steps=20, logging_steps=5, save_strategy='steps', save_steps=10)
    if eval_on_start:
        train_config.update(eval_strategy='steps', eval_steps=10, eval_on_start=True)
    train_config['save_run_records'] = False
    build_trainer(parse(train_config)).train()

    # A resume skips the batches read before the checkpoint, then reads its first batch before the first step;
    # make that read slow.
    monkeypatch.setattr(Dataset, '__getitems__', _slowed_once(Dataset.__getitems__))
    resumed = build_trainer(parse(train_config))
    resumed.train(resume_from_checkpoint=str(out / 'checkpoint-10'))

    intervals = [e['seconds_per_step'] for e in resumed.state.log_history if 'loss' in e and e['step'] > 10]
    assert len(intervals) == 2
    assert max(intervals) < SLOW / 5 / 2


def test_other_processes_write_no_records(train_config: dict[str, Any], parse: Parse) -> None:
    out = Path(train_config['output_dir'])
    trainer = build_trainer(parse(train_config))
    trainer.is_world_process_zero = lambda: False  # type: ignore[method-assign]
    trainer.train()

    assert trainer.state.global_step == 40
    assert not (out / '_staticlm').exists()


def test_log_spaced_steps_follow_megatron_llmjp() -> None:
    saved = [step for step in range(12001) if is_log_spaced_save_step(step)]
    assert saved[:12] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30]
    assert saved[17:20] == [90, 100, 200]
    assert saved[-4:] == [9900, 10000, 11000, 12000]


def test_log_spaced_saves_replace_save_steps(train_config: dict[str, Any], parse: Parse) -> None:
    out = Path(train_config['output_dir'])
    train_config.update(max_steps=25, save_strategy='steps', save_steps=7, log_spaced_saves=True)
    train_config['save_run_records'] = False
    build_trainer(parse(train_config)).train()

    steps = sorted(int(p.name.removeprefix('checkpoint-')) for p in out.glob('checkpoint-*'))
    assert steps == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 25]


def test_log_spaced_saves_need_step_saves(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(log_spaced_saves=True, save_strategy='no')
    with pytest.raises(ValueError, match='save_strategy=steps'):
        build_trainer(parse(train_config))


@pytest.mark.parametrize(
    'conflict',
    [
        {'load_best_model_at_end': True},  # the best step is usually not a log-spaced one
        {'metric_for_best_model': 'eval_loss'},
        {'save_total_limit': 2},  # would delete the early, densely spaced checkpoints
    ],
)
def test_log_spaced_saves_reject_options_that_undo_them(
    train_config: dict[str, Any], parse: Parse, conflict: dict[str, Any]
) -> None:
    train_config.update(
        log_spaced_saves=True, save_strategy='steps', eval_strategy='steps', eval_steps=10, save_steps=10, **conflict
    )
    with pytest.raises(ValueError, match='log_spaced_saves'):
        build_trainer(parse(train_config))
