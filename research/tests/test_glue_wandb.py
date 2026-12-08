import json
import socket
import struct
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from staticlms_research import glue_wandb
from staticlms_research.glue import TASKS


def write_results(directory: Path, model: str, variant: str, scores: dict[str, float], seeds: int = 2) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for task, score in scores.items():
        for seed in range(seeds):
            record = {
                'task': task,
                'seed': seed,
                'model': model,
                'variant': variant,
                'mode': 'finetune',
                'learning_rate': 1e-4,
                'batch_size': 32,
                'pooling': 'mean',
                'holdout': 0.0,
                'epochs': 3,
                'main_metric': TASKS[task].main,
                'main_score': score + 0.01 * seed,
                'metrics': {TASKS[task].main: score + 0.01 * seed},
                'steps': 10,
                'seconds': 1.5,
                'device': 'cpu',
            }
            (directory / f'{task}_{variant}_lr0.0001_s{seed}.json').write_text(json.dumps(record))


def test_each_model_and_protocol_is_one_run_with_a_score_per_result(tmp_path: Path) -> None:
    write_results(tmp_path / 'a', 'outputs/p2pp1_run_s0', 'finetune-mean-b32', dict.fromkeys(TASKS, 0.5))
    write_results(tmp_path / 'b', 'minishlab/potion-base-8M', 'cbow-static', {'rte': 0.6})

    runs = {run.config['pretraining_run']: run for run in glue_wandb.glue_runs([tmp_path / 'a', tmp_path / 'b'])}

    run = runs['p2pp1_run_s0']
    assert run.name == 'glue_p2pp1_run_s0_finetune-mean-b32_lr0.0001'
    expected = {'variant': 'finetune-mean-b32', 'batch_size': 32, 'pooling': 'mean', 'holdout': 0.0}
    assert {key: run.config[key] for key in expected} == expected
    assert run.summary['glue/rte/s0'] == pytest.approx(50.0) and run.summary['glue/rte/s1'] == pytest.approx(51.0)
    assert run.summary['glue/glue8'] == pytest.approx(50.5) and run.summary['glue/rte'] == pytest.approx(50.5)
    assert runs['minishlab/potion-base-8M'].summary == pytest.approx(
        {'glue/rte': 60.5, 'glue/seeds_min': 2, 'glue/rte/s0': 60.0, 'glue/rte/s1': 61.0}
    )


def test_a_normalized_spelling_keeps_the_id_of_an_uploaded_run(tmp_path: Path) -> None:
    run = 'p2pp1_d0.706_re33dc8_wsd0.3_eurobert-static_s0'
    write_results(tmp_path, f'./outputs/{run}', 'finetune-mean-b32', {'rte': 0.6}, seeds=1)

    (glue_run,) = glue_wandb.glue_runs([tmp_path])

    # The id of the W&B run for this model, protocol and rate (the key's hash, which the deleted `p2glue-` run had too).
    assert glue_run.id == 'p2glue2-49926a8a281425f7'


@pytest.mark.parametrize('spelling', ['./outputs/p2pp1_run_s0', 'outputs/x/../p2pp1_run_s0'])
def test_spellings_of_one_model_are_one_run(tmp_path: Path, spelling: str) -> None:
    write_results(tmp_path / 'a', 'outputs/p2pp1_run_s0', 'finetune-mean-b32', {'rte': 0.6}, seeds=1)
    write_results(tmp_path / 'b', spelling, 'finetune-mean-b32', {'mrpc': 0.8}, seeds=1)

    (run,) = glue_wandb.glue_runs([tmp_path / 'a', tmp_path / 'b'])

    assert run.config['model'] == 'outputs/p2pp1_run_s0' and {'glue/rte/s0', 'glue/mrpc/s0'} <= run.summary.keys()


@pytest.mark.parametrize('model', ['/abs/outputs/r_s0', '../outputs/r_s0', 'r_s0', 'a/b/c'])
def test_a_model_that_is_neither_a_run_nor_a_hub_id_is_refused(tmp_path: Path, model: str) -> None:
    write_results(tmp_path, model, 'finetune-mean-b32', {'rte': 0.6}, seeds=1)

    with pytest.raises(ValueError, match='model'):
        glue_wandb.glue_runs([tmp_path])


def test_a_result_given_twice_is_refused(tmp_path: Path) -> None:
    write_results(tmp_path, 'outputs/r_s0', 'finetune-mean-b32', {'rte': 0.6})

    with pytest.raises(ValueError, match='repeats the result'):
        glue_wandb.glue_runs([tmp_path, tmp_path])


def fake_wandb(monkeypatch: pytest.MonkeyPatch, summary: dict[str, Any]) -> list[dict[str, Any]]:
    """A `wandb` module whose runs share `summary`; returns the keywords of each `init`."""
    started: list[dict[str, Any]] = []

    class Run:
        def __init__(self) -> None:
            self.summary = summary

        def finish(self) -> None:
            pass

    def init(**kwargs: Any) -> Run:
        started.append(kwargs)
        return Run()

    monkeypatch.setitem(sys.modules, 'wandb', types.SimpleNamespace(Settings=lambda **kwargs: kwargs, init=init))
    return started


def test_logging_replaces_the_scores_and_removes_those_no_longer_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_results(tmp_path, 'outputs/r_s0', 'finetune-mean-b32', {'rte': 0.6, 'mrpc': 0.8})
    # What an earlier upload left: a task this one lacks, the old table, and a key that is not a GLUE score.
    summary: dict[str, Any] = {'glue/cola': 10.0, 'glue/cola/s0': 10.0, 'glue/results': {}, '_runtime': 3}
    started = fake_wandb(monkeypatch, summary)

    glue_wandb.main([str(tmp_path), '--group', 'p2-glue'])

    (init,) = started
    assert init['group'] == 'p2-glue' and init['resume'] == 'allow' and init['id'].startswith('p2glue2-')
    # The record test cannot see statistics a short run never sampled, so the settings themselves are checked.
    assert {key: init['settings'][key] for key in ('x_disable_stats', 'x_disable_machine_info', 'x_disable_meta')} == {
        'x_disable_stats': True,
        'x_disable_machine_info': True,
        'x_disable_meta': True,
    }
    assert init['settings']['disable_git'] is True and init['settings']['host'] == 'p2-glue'
    assert set(summary) == {
        '_runtime',
        'glue/rte',
        'glue/mrpc',
        'glue/seeds_min',
        *(f'glue/{task}/s{seed}' for task in ('rte', 'mrpc') for seed in (0, 1)),
    }


def records(path: Path) -> list[Any]:
    """The `Record` protobufs of a `.wandb` file: a 7-byte header, then blocks of 32 KiB holding chunks of
    (checksum 4, length 2, type 1) and data, a record split over chunks of type first (2), middle (3) and last (4)."""
    from wandb.proto import wandb_internal_pb2

    data = path.read_bytes()
    assert data[:4] == b':W&B'
    position, pieces, partial = 7, [], b''
    while position + 7 <= len(data):
        left = 32768 - position % 32768
        _, length, kind = struct.unpack('<IHB', data[position : position + 7]) if left >= 7 else (0, 0, 0)
        if left < 7 or (kind == 0 and length == 0):
            position += left
            continue
        chunk = data[position + 7 : position + 7 + length]
        position += 7 + length
        if kind == 1:
            pieces.append(chunk)
        elif kind in (2, 3):
            partial += chunk
        elif kind == 4:
            pieces.append(partial + chunk)
            partial = b''
    parsed = []
    for piece in pieces:
        record = wandb_internal_pb2.Record()  # type: ignore[attr-defined]  # generated; its stubs lack Record
        record.ParseFromString(piece)
        parsed.append(record)
    return parsed


def test_the_offline_record_holds_no_host_git_statistics_or_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip('wandb')
    write_results(tmp_path / 'results', 'outputs/r_s0', 'finetune-mean-b32', {'rte': 0.6})
    monkeypatch.chdir(Path(__file__).parent)  # inside this repository, which has a git remote and a commit
    monkeypatch.setenv('WANDB_MODE', 'offline')
    monkeypatch.setenv('WANDB_SILENT', 'true')

    glue_wandb.log_runs(glue_wandb.glue_runs([tmp_path / 'results']), 'p2-glue', dir=str(tmp_path / 'w'))

    (path,) = (tmp_path / 'w').rglob('*.wandb')
    parsed = records(path)
    kinds = {record.WhichOneof('record_type') for record in parsed}
    (run,) = [record.run for record in parsed if record.WhichOneof('record_type') == 'run']
    assert {'run', 'summary'} <= kinds
    assert not kinds & {'stats', 'artifact', 'files'}
    assert run.host == 'p2-glue' and not run.git.remote_url and not run.git.commit
    assert socket.gethostname().encode() not in path.read_bytes()
    assert not list((tmp_path / 'w').rglob('wandb-metadata.json'))
