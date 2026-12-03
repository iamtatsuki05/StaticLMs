import json
import socket
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from staticlm_research import glue_wandb
from staticlm_research.glue import TASKS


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


def test_each_model_and_protocol_is_one_run_with_a_row_per_result(tmp_path: Path) -> None:
    every = dict.fromkeys(TASKS, 0.5)
    write_results(tmp_path / 'a', 'outputs/p2pp1_run_s0', 'finetune-mean-b32', every)
    write_results(tmp_path / 'b', 'minishlab/potion-base-8M', 'cbow-static', {'rte': 0.6})

    runs = {run.config['pretraining_run']: run for run in glue_wandb.glue_runs([tmp_path / 'a', tmp_path / 'b'])}

    run = runs['p2pp1_run_s0']
    assert run.name == 'glue_p2pp1_run_s0_finetune-mean-b32_lr0.0001'
    assert len(run.rows) == 2 * len(TASKS)
    row = dict(zip(glue_wandb.COLUMNS, run.rows[0], strict=True))
    assert row['pretraining_run'] == 'p2pp1_run_s0' and row['variant'] == 'finetune-mean-b32'
    assert json.loads(row['metrics']) == {TASKS[row['task']].main: row['main_score']}
    assert run.summary['glue/glue8'] == pytest.approx(50.5) and run.summary['glue/rte'] == pytest.approx(50.5)
    assert runs['minishlab/potion-base-8M'].summary == {'glue/rte': pytest.approx(60.5), 'glue/seeds_min': 2}
    # The id is the key's: logging again updates the same W&B run.
    again = {r.config['pretraining_run']: r for r in glue_wandb.glue_runs([tmp_path / 'a', tmp_path / 'b'])}
    assert again['p2pp1_run_s0'].id == run.id != runs['minishlab/potion-base-8M'].id


def test_logging_sends_the_table_and_summary_to_the_runs_own_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_results(tmp_path, 'outputs/r_s0', 'finetune-mean-b32', {'rte': 0.6, 'mrpc': 0.8})
    calls: list[tuple[str, Any]] = []
    summary: dict[str, Any] = {}

    class Run:
        def __init__(self) -> None:
            self.summary = summary

        def log(self, data: dict[str, Any]) -> None:
            calls.append(('log', data))

        def finish(self) -> None:
            calls.append(('finish', None))

    def init(**kwargs: Any) -> Run:
        calls.append(('init', kwargs))
        return Run()

    fake = types.SimpleNamespace(
        Settings=lambda **kwargs: kwargs,
        Table=lambda columns, data: {'columns': columns, 'data': data},
        init=init,
    )
    monkeypatch.setitem(sys.modules, 'wandb', fake)

    glue_wandb.main([str(tmp_path), '--group', 'p2-glue'])

    (_, started), (_, _) = calls
    assert started['group'] == 'p2-glue' and started['resume'] == 'allow' and started['id'].startswith('p2glue-')
    assert started['settings']['x_disable_meta'] and started['settings']['console'] == 'off'
    assert len(summary['glue/results']['data']) == 4
    assert summary['glue/rte'] == pytest.approx(60.5)


@pytest.mark.parametrize('spelling', ['./outputs/p2pp1_run_s0', 'outputs/x/../p2pp1_run_s0'])
def test_spellings_of_one_model_are_one_run(tmp_path: Path, spelling: str) -> None:
    write_results(tmp_path / 'a', 'outputs/p2pp1_run_s0', 'finetune-mean-b32', {'rte': 0.6}, seeds=1)
    write_results(tmp_path / 'b', spelling, 'finetune-mean-b32', {'mrpc': 0.8}, seeds=1)

    (run,) = glue_wandb.glue_runs([tmp_path / 'a', tmp_path / 'b'])

    assert run.config['model'] == 'outputs/p2pp1_run_s0' and len(run.rows) == 2


@pytest.mark.parametrize('model', ['/abs/outputs/r_s0', '../outputs/r_s0', 'r_s0', 'a/b/c'])
def test_a_model_that_is_neither_a_run_nor_a_hub_id_is_refused(tmp_path: Path, model: str) -> None:
    write_results(tmp_path, model, 'finetune-mean-b32', {'rte': 0.6}, seeds=1)

    with pytest.raises(ValueError, match='model'):
        glue_wandb.glue_runs([tmp_path])


def test_a_result_given_twice_is_refused(tmp_path: Path) -> None:
    write_results(tmp_path, 'outputs/r_s0', 'finetune-mean-b32', {'rte': 0.6})

    with pytest.raises(ValueError, match='repeats the result'):
        glue_wandb.glue_runs([tmp_path, tmp_path])


def test_the_offline_record_holds_no_host_git_or_system_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip('wandb')
    write_results(tmp_path / 'results', 'outputs/r_s0', 'finetune-mean-b32', {'rte': 0.6})
    monkeypatch.chdir(Path(__file__).parent)  # inside this repository, which has a git remote
    monkeypatch.setenv('WANDB_MODE', 'offline')
    monkeypatch.setenv('WANDB_SILENT', 'true')

    glue_wandb.log_runs(glue_wandb.glue_runs([tmp_path / 'results']), 'p2-glue', dir=str(tmp_path / 'w'))

    (record,) = (tmp_path / 'w').rglob('*.wandb')
    data = record.read_bytes()
    remote = subprocess.run(
        ['git', 'remote', 'get-url', 'origin'], capture_output=True, text=True, check=False
    ).stdout.strip()
    assert socket.gethostname().encode() not in data
    assert b'p2-glue' in data and b'rte' in data
    assert not remote or remote.encode() not in data
    assert b'system.' not in data
    assert not list((tmp_path / 'w').rglob('wandb-metadata.json'))
