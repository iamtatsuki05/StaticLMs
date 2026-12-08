from pathlib import Path
from typing import Any

import pytest
import yaml

from staticlms_research.sweep import Run, expand, launch

GRID: dict[str, Any] = {
    'name': 'g',
    'group': 'p1-pilot',
    'entry': 'research',
    'evals': 512,
    'train_config': 'code/train.yaml',
    'flags': '--max_steps 300',
    'axes': {
        'size': {'S0': '--text_config_overrides n_layer=2', 'S7': '--text_config_overrides n_layer=12'},
        'seed': {'s0': '--seed 0', 's1': '--seed 1'},
    },
    'rules': [
        {'when': {'size': ['S7']}, 'tier': 1, 'sbatch': '--gres=gpu:a100:1'},
        {'when': {'size': ['S7'], 'seed': ['s1']}, 'skip': True},
    ],
}


def test_a_grid_expands_to_named_runs_with_their_rules() -> None:
    runs = expand(GRID)
    assert [run.name for run in runs] == ['g_S0_s0', 'g_S0_s1', 'g_S7_s0']
    assert (
        runs[0].line() == 'g_S0_s0|p1-pilot|research|512|code/train.yaml|--max_steps 300 '
        '--text_config_overrides n_layer=2 --seed 0'
    )
    assert (runs[0].tier, runs[0].sbatch) == (0, '')
    assert (runs[2].tier, runs[2].sbatch) == (1, '--gres=gpu:a100:1')


def test_a_run_keeps_its_name_when_the_grid_grows() -> None:
    grown = GRID | {'axes': GRID['axes'] | {'size': {'S-1': '', **GRID['axes']['size']}}}
    assert {run.name: run for run in expand(GRID)}.items() <= {run.name: run for run in expand(grown)}.items()


@pytest.mark.parametrize(
    'change',
    [
        {'axes': {'size': {'S_0': ''}}},
        {'rules': [{'when': {'size': ['S9']}, 'skip': True}]},
        {'flags': '--a|b'},
    ],
)
def test_a_grid_that_would_give_unparseable_runs_is_rejected(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        expand(GRID | change)


class FakeSlurm:
    def __init__(self) -> None:
        self.jobs: list[str] = []
        self.commands: list[list[str]] = []

    def submit(self, command: list[str]) -> str:
        self.commands.append(command)
        self.jobs.append(next(arg.split('=', 1)[1] for arg in command if arg.startswith('--job-name=')))
        return str(len(self.jobs))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / 'outputs').mkdir()
    (tmp_path / 'grid.yaml').write_text(yaml.safe_dump(GRID, sort_keys=False))
    return tmp_path


def start(root: Path, slurm: FakeSlurm, max_jobs: int = 2, ignore_job: str | None = None) -> list[str]:
    return launch(
        root / 'grid.yaml',
        root,
        'slm-x',
        max_jobs,
        'run.sbatch',
        '--partition p --mail-type=END',
        ignore_job=ignore_job,
        queued=lambda: [*slurm.jobs, 'slm-other-job'],
        submit=slurm.submit,
    )


def finish(root: Path, slurm: FakeSlurm, name: str, ok: bool = True) -> None:
    slurm.jobs.remove(f'slm-x-{name}')
    (root / 'outputs' / name).mkdir(exist_ok=True)
    if ok:
        (root / 'outputs' / name / 'eval.json').write_text('{}')


def test_the_launcher_fills_the_queue_and_skips_what_is_done_or_queued(root: Path) -> None:
    slurm = FakeSlurm()
    assert start(root, slurm) == ['g_S0_s0', 'g_S0_s1']
    assert start(root, slurm) == []  # both queued, queue full
    finish(root, slurm, 'g_S0_s0')
    # S7 is a later tier, but no run of the lower tier waits to be submitted (g_S0_s1 is queued): the free slot is its.
    assert start(root, slurm) == ['g_S7_s0']
    command = slurm.commands[-1]
    assert command[:3] == ['sbatch', '--parsable', '--job-name=slm-x-g_S7_s0']
    assert command[-3:] == ['--mail-type=END', '--gres=gpu:a100:1', 'run.sbatch']
    assert (root / 'runs' / 'g' / 'g_S7_s0.txt').read_text() == expand(GRID)[2].line() + '\n'


def test_a_failed_run_is_retried_until_it_has_failed_max_attempts_times(root: Path) -> None:
    slurm = FakeSlurm()
    start(root, slurm, max_jobs=1)
    finish(root, slurm, 'g_S0_s0', ok=False)
    assert start(root, slurm, max_jobs=1) == ['g_S0_s0']
    (root / 'outputs' / 'g_S0_s0').rename(root / 'outputs' / 'g_S0_s0.failed-1')  # as the runner does
    finish(root, slurm, 'g_S0_s0', ok=False)
    # Failed twice: given up, and the next run takes the slot; the tier above it no longer waits for it.
    assert start(root, slurm, max_jobs=1) == ['g_S0_s1']
    finish(root, slurm, 'g_S0_s1')
    assert start(root, slurm, max_jobs=1) == ['g_S7_s0']


def test_run_line_holds_the_runners_fields() -> None:
    run = Run('n', 'g', 'staticlms', '512,1024', 'c.yaml', '--seed 0')
    assert run.line().split('|') == ['n', 'g', 'staticlms', '512,1024', 'c.yaml', '--seed 0']


def test_the_job_that_runs_the_launcher_as_it_ends_leaves_its_slot(root: Path) -> None:
    slurm = FakeSlurm()
    start(root, slurm, max_jobs=1)
    (root / 'outputs' / 'g_S0_s0').mkdir()
    (root / 'outputs' / 'g_S0_s0' / 'eval.json').write_text('{}')  # done, its job still in the queue
    assert start(root, slurm, max_jobs=1) == []
    assert start(root, slurm, max_jobs=1, ignore_job='slm-x-g_S0_s0') == ['g_S0_s1']


def test_a_later_tier_waits_while_a_lower_run_waits_for_a_slot(root: Path) -> None:
    slurm = FakeSlurm()
    assert start(root, slurm, max_jobs=1) == ['g_S0_s0']
    finish(root, slurm, 'g_S0_s0')
    assert start(root, slurm, max_jobs=1) == ['g_S0_s1']  # not g_S7_s0


def test_a_run_stopped_by_its_time_limit_is_resubmitted_while_its_step_advances(root: Path) -> None:
    slurm = FakeSlurm()
    start(root, slurm, max_jobs=1)
    for step in (100, 200, 300):  # more chunks than max_attempts, each one further
        crash(root, slurm, 'g_S0_s0', f'{step}\n')
        assert start(root, slurm, max_jobs=1) == ['g_S0_s0']


def crash(root: Path, slurm: FakeSlurm, name: str, incomplete: str) -> None:
    finish(root, slurm, name, ok=False)
    (root / 'outputs' / name / 'incomplete').write_text(incomplete)


def test_a_chunked_run_that_crashes_is_given_up_after_max_attempts(root: Path) -> None:
    # A crash, a killed job or a refused resume leaves "started": nothing advanced.
    slurm = FakeSlurm()
    start(root, slurm, max_jobs=1)
    crash(root, slurm, 'g_S0_s0', 'started\n')
    assert start(root, slurm, max_jobs=1) == ['g_S0_s0']  # first failure: retried
    crash(root, slurm, 'g_S0_s0', 'started\n')
    assert start(root, slurm, max_jobs=1) == ['g_S0_s1']  # second: given up, the next run takes the slot
    assert len(list((root / 'outputs').glob('g_S0_s0.stalled-*'))) == 2


def test_a_chunk_that_ends_at_the_step_it_started_from_counts_as_a_failure(root: Path) -> None:
    slurm = FakeSlurm()
    start(root, slurm, max_jobs=1)
    crash(root, slurm, 'g_S0_s0', '100\n')  # a real stop at 100: progress
    assert start(root, slurm, max_jobs=1) == ['g_S0_s0']
    crash(root, slurm, 'g_S0_s0', '100\n')  # no further
    assert start(root, slurm, max_jobs=1) == ['g_S0_s0']
    crash(root, slurm, 'g_S0_s0', '100\n')
    assert start(root, slurm, max_jobs=1) == ['g_S0_s1']


def test_a_failed_final_evaluation_counts_once_per_job(root: Path) -> None:
    # done_file downstream_p1.json: training finished (eval.json), the final evaluation did not.
    slurm = FakeSlurm()

    def go() -> list[str]:
        return launch(
            root / 'grid.yaml',
            root,
            'slm-x',
            1,
            'run.sbatch',
            '',
            done_file='downstream_p1.json',
            queued=lambda: list(slurm.jobs),
            submit=slurm.submit,
        )

    assert go() == ['g_S0_s0']
    finish(root, slurm, 'g_S0_s0')  # eval.json, no downstream_p1.json: training advanced, no failure
    assert go() == ['g_S0_s0']
    slurm.jobs.remove('slm-x-g_S0_s0')  # the evaluation fails again
    assert go() == ['g_S0_s0']
    slurm.jobs.remove('slm-x-g_S0_s0')
    assert go() == ['g_S0_s1']  # two failures without progress: given up


def test_with_a_share_the_cap_is_what_the_other_workers_leave(root: Path) -> None:
    slurm = FakeSlurm()

    def start_shared(others_queued: int) -> list[str]:
        return launch(
            root / 'grid.yaml',
            root,
            'slm-x',
            8,
            'run.sbatch',
            '',
            share=4,
            others=('slm-a', 'slm-b'),
            min_jobs=1,
            queued=lambda: [*slurm.jobs, *['slm-a-task'] * others_queued, 'slm-unrelated'],
            submit=slurm.submit,
        )

    assert start_shared(3) == ['g_S0_s0']  # 4 - 3
    assert start_shared(9) == []  # at the floor of 1, which this launcher already holds
    assert start_shared(1) == ['g_S0_s1', 'g_S7_s0']  # 4 - 1 = 3, one already queued


def test_progress_resets_the_failure_count_of_a_long_chain(root: Path) -> None:
    slurm = FakeSlurm()
    start(root, slurm, max_jobs=1)
    crash(root, slurm, 'g_S0_s0', 'started\n')  # failure 1
    assert start(root, slurm, max_jobs=1) == ['g_S0_s0']
    crash(root, slurm, 'g_S0_s0', '100\n')  # progress
    assert start(root, slurm, max_jobs=1) == ['g_S0_s0']
    crash(root, slurm, 'g_S0_s0', 'started\n')  # failure 1 again since the progress, not 2
    assert start(root, slurm, max_jobs=1) == ['g_S0_s0']


def test_reaching_again_a_step_already_reached_is_no_progress(root: Path) -> None:
    slurm = FakeSlurm()
    start(root, slurm, max_jobs=1)
    crash(root, slurm, 'g_S0_s0', '100\n')  # progress
    assert start(root, slurm, max_jobs=1) == ['g_S0_s0']
    crash(root, slurm, 'g_S0_s0', 'started\n')  # failure 1, the checkpoint lost
    assert start(root, slurm, max_jobs=1) == ['g_S0_s0']
    crash(root, slurm, 'g_S0_s0', '100\n')  # back at 100: not further than before, failure 2
    assert start(root, slurm, max_jobs=1) == ['g_S0_s1']
