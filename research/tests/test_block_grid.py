"""The P3 grids of `staticlms_research.block_grid`."""

import math
import re

import pytest

from staticlms_research.block_grid import BLOCK_SIZES, P3_FAMILIES, PRESETS, grid, main
from staticlms_research.scaling import FAMILIES, SIZE, Recipe, run_flags
from staticlms_research.sweep import expand

FIT = {family: {'slope': -0.36, 'intercept': -1.0} for family in ('static', 'twin')}
RECIPE = Recipe('llama', schedule='cosine:0.1')


def flags_of(out: dict, family: str, size: str) -> str:
    (rule,) = [r for r in out['rules'] if r.get('when') == {'size': [size], 'family': [family]}]
    return rule['flags']


@pytest.mark.parametrize('label', sorted(BLOCK_SIZES))
def test_a_block_family_is_p1s_run_with_the_block_flag_and_no_downstream_suite(label: str) -> None:
    preset = 'q1' if label in ('bd4', 'bd16', 'mdlm') else 'g2'
    out = grid(preset, FIT, RECIPE)
    flags = flags_of(out, label, 'S2')
    rate = float(flags.split('--learning_rate ')[1].split()[0])

    p1 = run_flags(SIZE['S2'], PRESETS[preset].budget, rate, RECIPE)

    # P1's own flags (the base function's default), less the downstream suite, with half the micro-batch.
    expected = re.sub(r' --downstream_eval_first_step \d+', '', p1).replace(
        '--per_device_train_batch_size 128 --gradient_accumulation_steps 1',
        '--per_device_train_batch_size 64 --gradient_accumulation_steps 2',
    )
    assert flags.replace(f' --block_diffusion_size {BLOCK_SIZES[label]}', '') == expected
    assert rate == pytest.approx(
        math.exp(-1.0 - 0.36 * math.log(FAMILIES['static'].trainable(SIZE['S2'], 'llama'))), rel=1e-3
    )
    assert 'downstream' not in out['flags']


def test_every_family_trains_p1s_count() -> None:
    for label, family in P3_FAMILIES.items():
        base = {'bd4-twin': 'twin', 'bd4-normperm': 'normperm'}.get(label, label if label in FAMILIES else 'static')
        for size in SIZE.values():
            assert family.trainable(size, 'llama') == FAMILIES[base].trainable(size, 'llama')


@pytest.mark.parametrize('label', sorted(PRESETS))
def test_every_preset_expands(label: str) -> None:
    preset = PRESETS[label]
    out = grid(label, FIT, RECIPE, 'outputs/p1_{size}' if preset.init_budget else None)
    runs = expand(out)

    cells = len(preset.families) * len(preset.sizes) * len(preset.seeds) * max(1, len(preset.lr_multipliers))
    assert len(runs) == cells - (2 if label == 'g4ar' else 0)
    assert out['group'] == preset.group and out['name'].startswith(f'p3{label}_d{preset.budget}_{RECIPE.tag}')
    assert all('--downstream' not in run.flags for run in runs)


def test_the_next_token_controls_leave_p1s_cell_to_p1() -> None:
    names = [run.name for run in expand(grid('g4ar', FIT, RECIPE))]
    assert not [n for n in names if '_static_' in n and n.endswith('_s0')]
    assert [n for n in names if '_twin_' in n and n.endswith('_s0')]


def test_the_initialised_arm_starts_from_the_given_model_only() -> None:
    runs = expand(grid('q1init', FIT, RECIPE, 'outputs/p1run'))
    assert all(run.flags.count('--init_from outputs/p1run') == 1 for run in runs)
    with pytest.raises(ValueError, match='needs init_from'):
        grid('q1init', FIT, RECIPE)
    with pytest.raises(ValueError, match='does not take init_from'):
        grid('q1', FIT, RECIPE, 'outputs/p1run')
    with pytest.raises(ValueError, match='inside the run root'):
        grid('q1init', FIT, RECIPE, '/home/someone/run')


def test_a_fit_of_another_recipe_is_refused(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    fit = tmp_path / 'fit.json'
    fit.write_text('{"recipe_tag": "r000000", "static": {"slope": 0, "intercept": 0}}')
    with pytest.raises(SystemExit):
        main(['grid', 'q1', '--lr_fit', str(fit)])
    assert 'fitted on the sweep of recipe r000000' in capsys.readouterr().err


def test_each_size_of_an_initialised_ladder_starts_from_its_own_model() -> None:
    runs = expand(grid('g1init', FIT, RECIPE, 'outputs/p1_d1.41_{size}'))

    assert len(runs) == 8
    for run in runs:
        size = run.name.split('_bd4_')[1].split('_')[0]
        assert run.flags.endswith(f' --init_from outputs/p1_d1.41_{size}')
    with pytest.raises(ValueError, match='by {size}'):
        grid('g1init', FIT, RECIPE, 'outputs/p1run')


@pytest.mark.parametrize(
    ('preset', 'start', 'start_budget', 'reads'),
    [('q1init', 'outputs/p1run', '0.353', ['fineweb_001']), ('g1init', 'outputs/p1_{size}', '1.41', ['fineweb_002'])],
)
def test_an_initialised_run_reads_data_its_start_did_not(
    preset: str, start: str, start_budget: str, reads: list[str]
) -> None:
    started = run_flags(SIZE['S2'], start_budget, 1e-3, RECIPE).split('--train_blocks ')[1].split(' --')[0].split()
    control = run_flags(SIZE['S2'], PRESETS[preset].budget, 1e-3, RECIPE)

    for run in expand(grid(preset, FIT, RECIPE, start)):
        blocks = run.flags.split('--train_blocks ')[1].split(' --')[0].split()
        assert [b.rsplit('/', 1)[1] for b in blocks] == reads
        assert not set(blocks) & set(started)
        # As many blocks as the budget's run from scratch reads, from the next file.
        assert '--max_train_samples ' + control.split('--max_train_samples ')[1].split()[0] in run.flags


def test_the_next_token_controls_keep_p1s_micro_batch() -> None:
    out = grid('g4ar', FIT, RECIPE)
    assert '--per_device_train_batch_size 64 --gradient_accumulation_steps 2' in flags_of(out, 'twin', 'S5')
    assert '--per_device_train_batch_size 32 --gradient_accumulation_steps 4' in flags_of(
        grid('g4', FIT, RECIPE), 'bd4', 'S5'
    )


def test_a_refit_of_the_rates_a_preset_reads_renames_its_runs() -> None:
    refit = FIT | {'static': {'slope': -0.36, 'intercept': -0.9}}
    unread = FIT | {'tied': {'slope': -0.3, 'intercept': -1.0}}

    names = {run.name for run in expand(grid('q1', FIT, RECIPE))}

    assert not names & {run.name for run in expand(grid('q1', refit, RECIPE))}
    assert names == {run.name for run in expand(grid('q1', unread, RECIPE))}


def test_unseen_blocks_uses_scaling_train_files_shard_count_and_checks_remaining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from staticlms_research.block_grid import unseen_blocks
    from staticlms_research.scaling import TRAIN_FILES

    with pytest.raises(ValueError, match='leaves 0 training files after its 74'):
        unseen_blocks('--train_blocks data/token_blocks/fineweb_000', '45.2')

    monkeypatch.setattr('staticlms_research.block_grid.TRAIN_FILES', (*TRAIN_FILES, 'extra_074'))
    shifted = unseen_blocks('--train_blocks data/token_blocks/fineweb_000 --seed 0', '45.2')
    assert shifted == '--train_blocks data/token_blocks/fineweb_extra_074 --seed 0'
