"""The arguments every run of the research grids trains with, after the library's defaults are applied, and those of
the evaluation configs the run roots score with, held against `data/grid_arguments.jsonl`.

A default of staticlms or transformers that changes moves these arguments without a line of the grids changing; this
test then fails and names the runs and arguments that moved. A change meant to move them (a new grid, a changed
recipe) writes the file again, and its diff shows what moved:

    WRITE_GRID_ARGUMENTS=1 pytest research/tests/test_grid_arguments.py

The grids are those the generators write with their default options, for the lfm2 and Llama bodies, with the
families and fixed learning-rate fit below, and the grid files of research/config/sweep. A run's flags are split on
whitespace, as the runner's shell splits them. `muon_learning_rate` and `muon_momentum` are left out of the runs
without `use_muon`, on which they have no effect.
"""

import contextlib
import dataclasses
import io
import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from staticlms.cli.arguments import parse_arguments as staticlms_parse
from staticlms.cli.arguments import parse_eval_arguments
from staticlms_research import block_grid, encoder_grid, scaling
from staticlms_research.evaluate import parse_arguments as research_eval_parse
from staticlms_research.scaling import STATIC_REVISION
from staticlms_research.sweep import expand
from staticlms_research.train import parse_arguments as research_parse

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = Path(__file__).parent / 'data' / 'grid_arguments.jsonl'
FIT = {law: {'slope': -0.36, 'intercept': -1.0} for law in ('static', 'twin', 'tied')}
MUON_ONLY = ('muon_learning_rate', 'muon_momentum')
COLUMN_FAMILIES = ('static', 'twin', 'trained', 'factored', 'tied', 'normperm')


def _grid_commands(fit: str) -> dict[str, tuple[Callable[[list[str]], None], list[str]]]:
    commands: dict[str, tuple[Callable[[list[str]], None], list[str]]] = {}
    for body in ('lfm2', 'llama'):  # the RWKV-7 recipe's grids are not recorded yet
        body_flag = ['--body', body]
        commands |= {
            f'scaling lr_sweep {body}': (scaling.main, ['grid', 'lr_sweep', *body_flag]),
            f'scaling column {body}': (
                scaling.main,
                ['grid', 'column', '--budget', '0.706', '--lr_fit', fit, *body_flag, '--families', *COLUMN_FAMILIES],
            ),
            f'scaling ablation {body}': (scaling.main, ['grid', 'ablation', '--lr_fit', fit, *body_flag]),
            f'scaling objective {body}': (scaling.main, ['grid', 'objective', *body_flag]),
            f'scaling canary {body}': (scaling.main, ['grid', 'canary', '--families', 'static', 'twin', *body_flag]),
        }
    arch2 = (*scaling.ARCH2_FAMILIES, *scaling.ARCH2_REFERENCES, *scaling.ARCH2_PROBES)
    commands['scaling column 0.353 cosine'] = (
        scaling.main,
        ['grid', 'column', '--budget', '0.353', '--lr_fit', fit, '--schedule', 'cosine:0.1'],
    )
    commands['scaling lr_sweep tied'] = (scaling.main, ['grid', 'lr_sweep', '--families', 'tied'])
    commands['scaling arch2'] = (scaling.main, ['grid', 'arch2', '--families', *arch2])
    commands['scaling arch3'] = (
        scaling.main,
        ['grid', 'arch3', '--families', *scaling.ARCH3_FAMILIES, 'static', 'twin'],
    )
    pp1_rates = [f'{body}=1e-3' for body in encoder_grid.BODIES] + ['twin=1e-3']
    for kind, options in (
        ('canary', []),
        ('pp2', []),
        ('pp1', ['--lr', *pp1_rates]),
        ('schedule', ['--lr', 'eurobert=1e-3']),
        ('lr_sweep', []),
    ):
        commands[f'encoder_grid {kind}'] = (encoder_grid.main, ['grid', kind, *options])
    for preset, spec in block_grid.PRESETS.items():
        init = ['--init_from', 'outputs/p1_{size}'] if spec.init_budget else []
        commands[f'block_grid {preset}'] = (block_grid.main, ['grid', preset, '--lr_fit', fit, *init])
    return commands


def _grids(fit: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    fit.write_text(json.dumps(FIT))
    for name, (main, argv) in _grid_commands(str(fit)).items():
        written = io.StringIO()
        with contextlib.redirect_stdout(written):
            main(argv)
        yield name, yaml.safe_load(written.getvalue())
    for path in sorted((ROOT / 'research' / 'config' / 'sweep').glob('*.yaml')):
        yield f'file {path.name}', yaml.safe_load(path.read_text())


def _resolved(groups: tuple[Any, ...], names: tuple[str, ...]) -> dict[str, Any]:
    resolved = {
        name: group.to_dict() if hasattr(group, 'to_dict') else dataclasses.asdict(group)
        for name, group in zip(names, groups, strict=True)
    }
    training = resolved.get('training')
    if training is not None and not training['use_muon']:
        for name in MUON_ONLY:
            del training[name]
    out: dict[str, Any] = json.loads(json.dumps(resolved, default=str))
    return out


def resolved_arguments(scratch: Path) -> dict[str, dict[str, Any]]:
    """Run key -> the arguments it resolves to, by group."""
    out = {}
    for name, grid in _grids(scratch / 'fit.json'):
        for run in expand(grid):
            parse = research_parse if run.entry == 'research' else staticlms_parse
            config = ROOT / run.train_config.removeprefix('code/')
            groups = parse([str(config), *run.flags.split()])
            out[f'{name}/{run.name}'] = _resolved(tuple(groups), ('model', 'data', 'training'))
    for path in sorted((ROOT / 'examples' / 'config' / 'eval').glob('*.yaml')):
        out[f'staticlms eval/{path.name}'] = _resolved(parse_eval_arguments([str(path)]), ('eval', 'data'))
        out[f'research evaluate/{path.name}'] = _resolved(research_eval_parse([str(path)]), ('eval', 'data'))
    for path in sorted((ROOT / 'research' / 'config' / 'eval').glob('*.yaml')):
        out[f'research evaluate/research/{path.name}'] = _resolved(research_eval_parse([str(path)]), ('eval', 'data'))
    return out


def dump(runs: dict[str, dict[str, Any]]) -> str:
    """One line per grid with the arguments all its runs share, then one line per run with the rest."""
    by_grid: dict[str, dict[str, dict[str, Any]]] = {}
    for key, groups in runs.items():
        by_grid.setdefault(key.rsplit('/', 1)[0], {})[key] = groups
    lines = []
    for grid, members in by_grid.items():
        first = next(iter(members.values()))
        shared = {
            group: {name: value for name, value in values.items() if all(m[group].get(name, ...) == value
                                                                         for m in members.values())}
            for group, values in first.items()
        }  # fmt: skip
        lines.append({'grid': grid, 'shared': shared})
        for key, groups in members.items():
            rest = {
                group: {k: v for k, v in values.items() if k not in shared[group]} for group, values in groups.items()
            }
            lines.append({'run': key, 'rest': rest})
    return ''.join(json.dumps(line, sort_keys=True) + '\n' for line in lines)


def load(text: str) -> dict[str, dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = {}
    shared: dict[str, dict[str, Any]] = {}
    for line in map(json.loads, text.splitlines()):
        if 'grid' in line:
            shared = line['shared']
        else:
            runs[line['run']] = {group: shared[group] | values for group, values in line['rest'].items()}
    return runs


@pytest.fixture
def on_a_gpu_node(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve as on the CUDA nodes the runs train on: TrainingArguments refuses bf16 on a machine without a GPU, and
    on Apple's MPS it sets dataloader_multiprocessing_context to fork."""
    monkeypatch.setattr('transformers.training_args.is_torch_bf16_gpu_available', lambda: True)
    monkeypatch.setattr('transformers.training_args.is_torch_mps_available', lambda: False)


@pytest.mark.usefixtures('on_a_gpu_node')
def test_a_run_that_reads_a_local_table_pins_no_revision(tmp_path: Path) -> None:
    """staticlms refuses a revision with a local directory, so such a run would stop when it loads the table."""
    models = [groups['model'] for groups in resolved_arguments(tmp_path).values() if 'model' in groups]
    hub = {m['static_model_revision'] for m in models if m['static_model_name_or_path'] == 'minishlab/potion-base-8M'}
    local = {m['static_model_revision'] for m in models if m['static_model_name_or_path'].startswith('data/')}
    assert local == {None} and hub >= {STATIC_REVISION.split()[-1]}


@pytest.mark.usefixtures('on_a_gpu_node')
def test_every_grid_run_resolves_to_the_recorded_arguments(tmp_path: Path) -> None:
    current = resolved_arguments(tmp_path)
    if os.environ.get('WRITE_GRID_ARGUMENTS'):
        SNAPSHOT.write_text(dump(current))
        pytest.skip(f'wrote {SNAPSHOT.name}')
    recorded = load(SNAPSHOT.read_text())
    moved = [
        f'{key} {group}.{name}: {old.get(name)!r} -> {new.get(name)!r}'
        for key in sorted(recorded.keys() & current.keys())
        for group, (old, new) in ((g, (recorded[key][g], current[key][g])) for g in recorded[key])
        for name in sorted(old.keys() | new.keys())
        if old.get(name) != new.get(name)
    ]
    assert not moved, f'{len(moved)} resolved arguments moved:\n' + '\n'.join(moved[:50])
    assert current.keys() == recorded.keys(), (
        f'runs added: {sorted(current.keys() - recorded.keys())[:20]}; '
        f'runs gone: {sorted(recorded.keys() - current.keys())[:20]}'
    )
