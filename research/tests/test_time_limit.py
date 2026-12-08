"""`max_train_hours`: a run stopped by the time limit, or killed, resumes from its checkpoint and continues exactly as an
unbroken run."""

import shutil
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import load_file

import staticlms_research.train as module
from staticlms_research.train import INCOMPLETE, train
from staticlms_research.trainer import COMPLETE, ResearchTrainer, complete_checkpoints
from tests.cli.conftest import Parse, V
from tests.config_files import write_config
from tests.text_data import FIRST_WORD_ID, write_text

KEYS = ('loss', 'learning_rate', 'grad_norm', 'eval_loss')


@pytest.fixture
def config(train_config: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """40 steps over shuffled lines of random words, a cosine schedule with a floor, a mean loss every 4 steps and the
    dev loss every 10, so that a resume that reads other blocks, restarts the schedule or the window of a logged mean
    shows in the logs."""
    rng = np.random.default_rng(1)
    write_text(tmp_path / 'train.txt', [rng.integers(FIRST_WORD_ID, 40, size=rng.integers(5, 30)) for _ in range(400)])
    return {key: value for key, value in train_config.items() if key != 'custom_lr_scheduler'} | {
        'lr_scheduler_type': 'cosine_with_min_lr',
        'lr_scheduler_kwargs': '{"min_lr_rate":0.1}',
        'logging_steps': 4,
        'eval_strategy': 'steps',
        'eval_steps': 10,
    }


@pytest.fixture
def logs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, dict[str, float]]]:
    """The loss, rate, gradient norm and dev loss the Trainer logs, with their steps, over all the runs of a test."""
    logged: list[tuple[int, dict[str, float]]] = []
    log = ResearchTrainer.log

    def recording(self: ResearchTrainer, entry: dict[str, float], start_time: float | None = None) -> None:
        if picked := {key: entry[key] for key in KEYS if key in entry}:
            logged.append((self.state.global_step, picked))
        log(self, entry, start_time)

    monkeypatch.setattr(ResearchTrainer, 'log', recording)
    return logged


def fake_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the time limit's clock tick one second each time it is read (the start, then each logging step)."""
    ticks: Iterator[int] = iter(range(10**6))
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: float(next(ticks)), sleep=lambda s: None))


def assert_same_weights(expected_dir: Path, got_dir: Path) -> None:
    expected, got = load_file(expected_dir / 'model.safetensors'), load_file(got_dir / 'model.safetensors')
    assert expected.keys() == got.keys()
    for name in expected:
        torch.testing.assert_close(got[name], expected[name], rtol=0, atol=0, msg=name)


def test_a_run_stopped_twice_logs_every_step_of_an_unbroken_run(
    config: dict[str, Any],
    parse: Parse,
    tmp_path: Path,
    logs: list[tuple[int, dict[str, float]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unbroken = train(parse(config | {'output_dir': str(tmp_path / 'unbroken')}))
    expected = list(logs)
    logs.clear()

    broken = tmp_path / 'broken'
    stops = []
    for hours in (2.5 / 3600, 2.5 / 3600, 1.0):  # the clock passes 2.5 s at the third logging step of a job
        fake_clock(monkeypatch)
        train(parse(config | {'output_dir': str(broken), 'max_train_hours': hours}))
        if (broken / INCOMPLETE).exists():
            stops.append((broken / INCOMPLETE).read_text())
    assert stops == ['12\n', '24\n']  # at logging steps, not between them
    assert logs == expected  # the same data, schedule, logged means and dev losses at every step
    assert not list(broken.glob('checkpoint-*'))  # only kept to resume
    assert_same_weights(unbroken, broken)


def test_a_run_resumes_from_its_last_complete_checkpoint_not_from_one_cut_off(
    config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unbroken = train(parse(config | {'output_dir': str(tmp_path / 'unbroken')}))
    run = tmp_path / 'run'
    fake_clock(monkeypatch)
    train(parse(config | {'output_dir': str(run), 'max_train_hours': 2.5 / 3600}))
    # A job killed while it wrote checkpoint-20: the weights are there, the rest and the marker are not.
    (run / 'checkpoint-20').mkdir()
    shutil.copy(run / 'checkpoint-12' / 'model.safetensors', run / 'checkpoint-20')
    assert (run / 'checkpoint-12' / COMPLETE).exists()

    train(parse(config | {'output_dir': str(run), 'max_train_hours': 1.0}))
    assert_same_weights(unbroken, run)


def test_a_kill_while_a_checkpoint_is_being_marked_leaves_the_one_before_it(
    config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import staticlms_research.trainer as trainer_module

    unbroken = train(parse(config | {'output_dir': str(tmp_path / 'unbroken')}))
    run = tmp_path / 'run'
    config |= {'output_dir': str(run), 'save_total_limit': 1}  # as the shipped train configs set it
    fsync = trainer_module._fsync

    def killed_at_16(path: Path) -> None:
        if path.parent.name == 'checkpoint-16':
            raise KeyboardInterrupt  # as SIGKILL ends the job while the checkpoint of step 16 is fsynced
        fsync(path)

    monkeypatch.setattr(trainer_module, '_fsync', killed_at_16)
    fake_clock(monkeypatch)  # saves at steps 8 and 16 (see the test below)
    with pytest.raises(KeyboardInterrupt):
        train(parse(config | {'max_train_hours': 9.5 / 3600, 'checkpoint_hours': 1.5 / 3600}))
    assert [path.name for path in complete_checkpoints(run)] == ['checkpoint-8']
    assert (run / INCOMPLETE).read_text() == '8\n'  # the step a launcher sees the run reached

    monkeypatch.setattr(trainer_module, '_fsync', fsync)
    train(parse(config | {'max_train_hours': 1.0}))
    assert_same_weights(unbroken, run)


def test_a_run_directory_that_does_not_answer_for_a_moment_is_resumed_not_restarted(
    config: dict[str, Any],
    parse: Parse,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    logs: list[tuple[int, dict[str, float]]],
) -> None:
    unbroken = train(parse(config | {'output_dir': str(tmp_path / 'unbroken')}))
    run, away = tmp_path / 'run', tmp_path / 'away'
    fake_clock(monkeypatch)
    train(parse(config | {'output_dir': str(run), 'max_train_hours': 2.5 / 3600}))
    run.rename(away)  # an automounted volume that does not answer: the directory looks absent

    def sleep(seconds: float) -> None:
        if away.exists():
            away.rename(run)  # and answers again while the run waits

    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: 0.0, sleep=sleep))
    logs.clear()
    train(parse(config | {'output_dir': str(run), 'max_train_hours': 1.0}))
    assert logs[0][0] == 16  # resumed after the checkpoint of step 12, not from the start
    assert_same_weights(unbroken, run)


def test_a_checkpoint_that_cannot_be_written_costs_the_checkpoint_not_the_run(
    config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import staticlms_research.trainer as trainer_module

    unbroken = train(parse(config | {'output_dir': str(tmp_path / 'unbroken')}))
    mark = trainer_module._mark_complete
    failures = []

    def failing_at_8(checkpoint: Path, step: int) -> None:
        if step == 8:
            failures.append(step)
            raise OSError('Stale file handle')
        mark(checkpoint, step)

    monkeypatch.setattr(trainer_module, '_mark_complete', failing_at_8)
    monkeypatch.setattr(trainer_module, 'SAVE_WAIT', 0.0)
    run = tmp_path / 'run'
    fake_clock(monkeypatch)
    train(parse(config | {'output_dir': str(run), 'max_train_hours': 9.5 / 3600, 'checkpoint_hours': 1.5 / 3600}))
    assert failures == [8] * trainer_module.SAVE_ATTEMPTS
    # The failed save does not restart the interval: the next falls at the next logging step, 12, then 20, 28, and
    # the stop at 32 (against 8, 16, 24 and 28 when every save succeeds).
    assert [path.name for path in complete_checkpoints(run)] == ['checkpoint-28', 'checkpoint-32']
    assert (run / INCOMPLETE).read_text() == '32\n'
    train(parse(config | {'output_dir': str(run), 'max_train_hours': 1.0}))
    assert_same_weights(unbroken, run)


def test_a_run_directory_that_appears_while_the_run_is_built_stops_the_run(
    config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / 'run'
    fake_clock(monkeypatch)
    train(parse(config | {'output_dir': str(run), 'max_train_hours': 2.5 / 3600}))
    monkeypatch.setattr(module, 'settled_is_dir', lambda path: False)  # absent when looked for, there once built
    with pytest.raises(ValueError, match='was absent when the run started'):
        train(parse(config | {'output_dir': str(run), 'max_train_hours': 1.0}))


def test_checkpoints_of_older_code_stop_the_run_instead_of_restarting_it(
    config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / 'run'
    fake_clock(monkeypatch)
    train(parse(config | {'output_dir': str(run), 'max_train_hours': 2.5 / 3600}))
    (run / 'checkpoint-12' / COMPLETE).unlink()  # as code without the marker left it
    with pytest.raises(ValueError, match='without the mark of a complete one'):
        train(parse(config | {'output_dir': str(run), 'max_train_hours': 1.0}))


def test_a_run_saves_every_checkpoint_hours_and_keeps_the_newest_two(
    config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / 'run'
    fake_clock(monkeypatch)
    # Clock reads: 0 at the start, then one per logging step and one per save; a save after more than 1.5 s, at steps
    # 8, 16 and 24, and the stop after more than 9.5 s, at step 28.
    train(parse(config | {'output_dir': str(run), 'max_train_hours': 9.5 / 3600, 'checkpoint_hours': 1.5 / 3600}))
    assert (run / INCOMPLETE).read_text() == '28\n'
    assert sorted(path.name for path in run.glob('checkpoint-*')) == ['checkpoint-24', 'checkpoint-28']


def test_a_run_restarted_from_its_kept_state_continues_as_the_run_did(
    config: dict[str, Any], parse: Parse, tmp_path: Path, logs: list[tuple[int, dict[str, float]]]
) -> None:
    keep = {'max_train_hours': 1.0, 'kept_checkpoint_fractions': [0.9], 'weight_snapshot_fractions': [0.25, 0.5]}
    original = train(parse(config | keep | {'output_dir': str(tmp_path / 'original')}))
    # 90% of 40 steps is 36, a logging step; 25% and 50% round down to the logging steps 8 and 20.
    assert sorted(path.name for path in original.iterdir() if path.is_dir()) == [
        'kept-checkpoint-36',
        'snapshot-20',
        'snapshot-8',
    ]
    assert (original / 'snapshot-8' / 'model.safetensors').exists()
    after_kept = [entry for entry in logs if entry[0] > 36]
    logs.clear()

    branch = train(
        parse(
            config
            | {'max_train_hours': 1.0, 'output_dir': str(tmp_path / 'branch')}
            | {'resume_from_checkpoint': str(original / 'kept-checkpoint-36')}
        )
    )
    assert logs == after_kept
    assert_same_weights(original, branch)


@pytest.mark.timeout(300)  # three runs of two processes each
def test_a_ddp_run_stops_when_one_process_reaches_the_limit_and_resumes_as_an_unbroken_one(
    config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from research_resume_worker import run_resume_workers

    monkeypatch.delenv('WORLD_SIZE', raising=False)
    del config['validation_file']  # the dev loss under DDP is not what this checks
    config = {key: value for key, value in config.items() if not key.startswith('eval_')}
    unbroken = config | {'output_dir': str(tmp_path / 'unbroken'), 'max_train_hours': 1.0}
    expected = run_resume_workers(unbroken, tmp_path / 'w0', nproc=2, clock=0)[0]['logs']

    run = config | {'output_dir': str(tmp_path / 'run')}
    # Only rank 0's clock passes 1.5 s (at its second logging step, 8); a rank that stopped alone would hang the other.
    stopped = run_resume_workers(run | {'max_train_hours': 1.5 / 3600}, tmp_path / 'w1', nproc=2, clock=1)
    assert (tmp_path / 'run' / INCOMPLETE).read_text() == '8\n'
    resumed = run_resume_workers(run | {'max_train_hours': 1.0}, tmp_path / 'w2', nproc=2, clock=0)
    assert stopped[0]['logs'] + resumed[0]['logs'] == expected
    assert_same_weights(tmp_path / 'unbroken', tmp_path / 'run')


@pytest.mark.timeout(300)
def test_a_ddp_run_saves_every_checkpoint_hours_as_one_process_does(
    config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from research_resume_worker import run_resume_workers

    monkeypatch.delenv('WORLD_SIZE', raising=False)
    del config['validation_file']
    config = {key: value for key, value in config.items() if not key.startswith('eval_')}
    run = config | {'output_dir': str(tmp_path / 'run'), 'max_train_hours': 9.5 / 3600, 'checkpoint_hours': 1.5 / 3600}
    ranks = run_resume_workers(run, tmp_path / 'w', nproc=2, clock=2)
    # As in one process (see test_a_run_saves_every_checkpoint_hours_and_keeps_the_newest_two): a process that
    # judged the save by the marker on disk, which only the main process writes, would ask for one at every
    # logging step.
    assert [rank['saves'] for rank in ranks] == [[8, 16, 24, 28]] * 2


def test_main_waits_for_every_process_and_ends_the_process_group(
    config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A process that left with its group open aborted while exiting in some two-process runs (see end_distributed),
    # which the DDP tests above, whose worker ends as main does, showed as a failure after the work was done.
    calls: list[str] = []
    destroy = torch.distributed.destroy_process_group
    monkeypatch.setattr(module, 'train', lambda arguments: calls.append('train'))
    monkeypatch.setattr(torch.distributed, 'barrier', lambda: calls.append('barrier'))

    def destroying() -> None:
        calls.append('destroy')
        destroy()

    monkeypatch.setattr(torch.distributed, 'destroy_process_group', destroying)
    torch.distributed.init_process_group('gloo', init_method=f'file://{tmp_path / "group"}', rank=0, world_size=1)
    try:
        module.main([str(write_config(tmp_path / 'train.yaml', config | {'output_dir': str(tmp_path / 'run')}))])
    finally:
        left_open = torch.distributed.is_initialized()
        if left_open:
            destroy()
    assert not left_open
    assert calls == ['train', 'barrier', 'destroy']


def test_checkpoint_hours_needs_max_train_hours(config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ValueError, match='checkpoint_hours'):
        parse(config | {'checkpoint_hours': 0.5})


def test_max_train_hours_must_be_positive(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ValueError, match='max_train_hours'):
        parse(train_config | {'max_train_hours': 0})


def test_a_run_killed_before_its_time_limit_is_left_resumable(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from transformers import Trainer

    def killed(self: Trainer, *args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt  # as the job's time limit ends the process

    monkeypatch.setattr(Trainer, 'train', killed)
    config = train_config | {'output_dir': str(tmp_path / 'killed'), 'max_train_hours': 1.0}
    with pytest.raises(KeyboardInterrupt):
        train(parse(config))
    assert (tmp_path / 'killed' / INCOMPLETE).exists()


def test_a_chunk_with_other_arguments_does_not_resume_unless_told_to(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    config = train_config | {'output_dir': str(tmp_path / 'run')}
    train(parse(config | {'max_train_hours': 1e-9}))

    with pytest.raises(ValueError, match=r'training\.learning_rate.*--resume_despite_changes true'):
        train(parse(config | {'max_train_hours': 1.0, 'learning_rate': 1e-3}))
    resumed = train(parse(config | {'max_train_hours': 1.0, 'learning_rate': 1e-3, 'resume_despite_changes': True}))
    assert (resumed / 'model.safetensors').exists()


def test_a_chunk_of_other_code_does_not_resume(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import staticlms_research.train as module

    config = train_config | {'output_dir': str(tmp_path / 'run')}
    monkeypatch.setattr(module, 'code_commit', lambda: 'aaaa')
    train(parse(config | {'max_train_hours': 1e-9}))
    monkeypatch.setattr(module, 'code_commit', lambda: 'bbbb')
    with pytest.raises(ValueError, match=r'commit \(aaaa -> bbbb\)'):
        train(parse(config | {'max_train_hours': 1.0}))


def test_a_failed_final_save_leaves_the_run_resumable(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import staticlms_research.train as module

    def failing_save(trainer: Any) -> Path:
        raise OSError('Disk quota exceeded')

    monkeypatch.setattr(module, 'save_final_model', failing_save)
    config = train_config | {'output_dir': str(tmp_path / 'run'), 'max_train_hours': 1.0}
    with pytest.raises(OSError):
        train(parse(config))
    assert (tmp_path / 'run' / INCOMPLETE).exists()


def test_a_stopped_run_on_streamed_sources_resumes_to_the_weights_of_an_unbroken_run(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    rng = np.random.default_rng(2)
    texts = [' '.join(f'w{i - FIRST_WORD_ID}' for i in rng.integers(FIRST_WORD_ID, V, 9)) for _ in range(1500)]
    pq.write_table(pa.table({'text': texts}), tmp_path / 'web.parquet')
    del train_config['train_file']
    config = train_config | {
        'train_sources': [f'web={tmp_path / "web.parquet"}'],
        'source_workers': 1,
        'max_train_samples': 40 * 16,
        'dataloader_num_workers': 0,
    }
    unbroken = train(parse(config | {'output_dir': str(tmp_path / 'unbroken')}))

    config |= {'output_dir': str(tmp_path / 'broken')}
    stopped = train(parse(config | {'max_train_hours': 1e-9}))  # stops early, at a step the time limit chooses
    assert 0 < int((stopped / INCOMPLETE).read_text()) < 40
    resumed = train(parse(config | {'max_train_hours': 1.0}))
    expected, got = load_file(unbroken / 'model.safetensors'), load_file(resumed / 'model.safetensors')
    for name in expected:
        torch.testing.assert_close(got[name], expected[name], rtol=0, atol=0, msg=name)
