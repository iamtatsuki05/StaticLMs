import itertools
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from transformers import LlamaConfig, LlamaModel

from staticlms_research import block_grid, scaling
from staticlms_research.export import flag_values
from staticlms_research.scaling import (
    ABLATION_FAMILIES,
    BATCH,
    COMMON,
    FAMILIES,
    PROCESSES_LONG,
    SIZE,
    SIZES,
    SMALL_DIM,
    STATIC_DIM,
    TOKEN_BLOCKS,
    TRAIN_FILES,
    VOCAB,
    Recipe,
    Size,
    ablation_grid,
    best_lr,
    canary_grid,
    column_grid,
    common_flags,
    fit_lr,
    fit_tag,
    flagship_grid,
    lr_centre,
    lr_sweep_grid,
    main,
    objective_grid,
    run_flags,
    steps,
    train_files,
    warmup_steps,
)
from staticlms_research.scored_steps import doubling_steps
from staticlms_research.sweep import expand

T = Recipe().tag


@pytest.mark.parametrize('size', [SIZES[0], SIZES[2]], ids=lambda size: size.name)
def test_the_body_count_is_the_llama_models_without_its_token_table(size) -> None:  # type: ignore[no-untyped-def]
    config = LlamaConfig(
        hidden_size=size.d_model,
        num_hidden_layers=size.n_layer,
        num_attention_heads=size.heads,
        num_key_value_heads=size.heads,
        intermediate_size=size.intermediate,
        max_position_embeddings=512,
        vocab_size=1,
    )
    model = LlamaModel(config)
    assert size.body('llama') == sum(p.numel() for p in model.parameters()) - model.embed_tokens.weight.numel()


def test_budgets_warmup_and_rates_follow_the_design() -> None:
    s2 = SIZES[2]
    assert [steps(b) for b in ('0.088', '0.706', '5.65')] == [1346, 10766, 86128]
    # min(N_trainable tokens, 20% of the budget), in steps of 65,536 tokens
    static = FAMILIES['static'].trainable(s2)
    assert warmup_steps(s2, steps('0.353')) == round(static / 65536)
    assert warmup_steps(SIZES[7], steps('0.088')) == round(0.2 * 1346)
    assert lr_centre(s2) == pytest.approx(3e-3 * (static / 12.85e6) ** -0.36)


def test_the_lr_sweep_has_five_rates_per_size_and_family_and_holds_s7_back() -> None:
    runs = expand(lr_sweep_grid())
    assert len(runs) == 2 * 8 * 5
    s3 = [run for run in runs if run.name.startswith(f'p1lr_d0.353_{T}_static_S3_')]
    rates = sorted(float(run.flags.split('--learning_rate ')[1].split()[0]) for run in s3)
    assert rates == pytest.approx([lr_centre(SIZES[3]) * m for m in (0.5, 0.71, 1, 1.41, 2)], rel=1e-3)
    assert {run.tier for run in runs if '_S7_' in run.name} == {1}
    assert {run.tier for run in runs if '_S7_' not in run.name} == {0}
    assert all('input_embedding=learned' in run.flags for run in runs if '_twin_' in run.name)


def test_each_familys_column_reads_its_law_at_its_own_parameter_count() -> None:
    fit = {family: {'slope': -0.36, 'intercept': -1.0} for family in ('static', 'twin')}
    runs = {run.name: run for run in expand(column_grid('0.706', fit))}
    s2 = SIZES[2]

    def rate(name: str) -> float:
        return float(runs[name].flags.split('--learning_rate ')[1].split()[0])

    assert rate(f'p1_d0.706_{T}_{fit_tag(fit)}_static_S2_s0') == pytest.approx(
        math.exp(-1.0 - 0.36 * math.log(FAMILIES['static'].trainable(s2))), rel=1e-3
    )
    assert rate(f'p1_d0.706_{T}_{fit_tag(fit)}_twin_S2_s0') == pytest.approx(
        math.exp(-1.0 - 0.36 * math.log(FAMILIES['twin'].trainable(s2))), rel=1e-3
    )


def test_a_best_rate_at_the_end_of_the_sweep_is_flagged() -> None:
    assert best_lr([(1e-3, 4.5), (2e-3, 4.4), (4e-3, 4.3)])[1]
    assert not best_lr([(1e-3, 4.5), (2e-3, 4.3), (4e-3, 4.4)])[1]
    # A concave fit with the best point inside the range: no step further out is needed.
    concave = [(1e-3, 4.33), (1.41e-3, 4.30), (2e-3, 4.36), (2.83e-3, 4.37), (4e-3, 4.32)]
    assert best_lr(concave) == (pytest.approx(1.41e-3), False)


def test_a_written_grid_carries_no_path_of_the_machine(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fit = tmp_path / 'secret_user' / 'fit.json'
    fit.parent.mkdir()
    fit.write_text(json.dumps({family: {'slope': -0.36, 'intercept': -1.0} for family in ('static', 'twin')}))
    main(['grid', 'column', '--budget', '0.706', '--lr_fit', str(fit)])
    written = capsys.readouterr().out
    assert str(tmp_path) not in written and 'secret_user' not in written


def test_the_largest_sizes_accumulate_to_the_same_step() -> None:
    runs = {run.name: run for run in expand(lr_sweep_grid())}
    s7 = runs[f'p1lr_d0.353_{T}_static_S7_x1_s0'].flags
    assert s7.split('--per_device_train_batch_size ')[-1].split()[0] == '64'
    assert '--gradient_accumulation_steps 2' in s7
    assert (
        '--per_device_train_batch_size 128 --gradient_accumulation_steps 1'
        in runs[f'p1lr_d0.353_{T}_static_S3_x1_s0'].flags
    )


def test_a_run_reads_the_block_directories_its_budget_reaches() -> None:
    fit = {family: {'slope': -0.36, 'intercept': -1.0} for family in ('static', 'twin')}

    def blocks(budget: str) -> list[str]:
        flags = next(run for run in expand(column_grid(budget, fit)) if '_S0_' in run.name).flags
        return flags.split('--train_blocks ')[1].split(' --')[0].split()

    assert blocks('0.706') == ['data/token_blocks/fineweb_000']
    assert blocks('1.41') == ['data/token_blocks/fineweb_000', 'data/token_blocks/fineweb_001']
    assert blocks('5.65')[-2:] == ['data/token_blocks/fineweb_006', 'data/token_blocks/fineweb_008']  # not 007
    assert blocks('22.6')[7:9] == ['data/token_blocks/fineweb_008', 'data/token_blocks/fineweb_100bt_000']
    assert len(blocks('45.2')) == 74  # the 16 smaller directories at the end make up what 64 full files would
    assert blocks('45.2')[-1] == 'data/token_blocks/fineweb_100bt_065'
    assert '--validation_blocks data/token_blocks/fineweb_007' in next(iter(expand(column_grid('0.088', fit)))).flags


def test_the_body_and_the_schedule_are_arguments() -> None:
    recipe = Recipe(
        body='llama',
        model_config='code/research/config/other.json',
        size_overrides='hidden_size={d},num_hidden_layers={layers},num_attention_heads={heads}',
        schedule='wsd:0.3',
    )
    run = next(
        run for run in expand(lr_sweep_grid(recipe=recipe)) if run.name == f'p1lr_d0.353_{recipe.tag}_static_S2_x1_s0'
    )
    assert '--config_name code/research/config/other.json' in run.flags
    assert '--text_config_overrides hidden_size=256,num_hidden_layers=4,num_attention_heads=4 ' in run.flags
    decay = round(0.3 * steps('0.353'))
    assert f'--lr_scheduler_type warmup_stable_decay --lr_scheduler_kwargs {{"num_decay_steps":{decay},' in run.flags
    default = next(run for run in expand(lr_sweep_grid()) if run.name == f'p1lr_d0.353_{T}_static_S2_x1_s0')
    default_decay = round(0.3 * steps('0.353'))
    assert (
        f'--lr_scheduler_type warmup_stable_decay --lr_scheduler_kwargs {{"num_decay_steps":{default_decay},'
        in default.flags
    )
    assert '--config_name code/research/config/model/lfm2/lm_lfm2_S2.json ' in default.flags  # the lfm2 body
    assert '--text_config_overrides' not in default.flags
    llama = next(r for r in expand(lr_sweep_grid(recipe=Recipe(body='llama'))) if r.name.endswith('_static_S2_x1_s0'))
    assert 'num_key_value_heads=4,intermediate_size=683' in llama.flags
    with pytest.raises(ValueError, match='cosine'):
        Recipe(schedule='linear:0').schedule_flags(10)


def test_an_absolute_model_config_is_refused() -> None:
    for path in ('/home/someone/configs/body.json', '../../../home/someone/body.json', '~someone/body.json'):
        with pytest.raises(ValueError, match='inside the run root'):
            Recipe(model_config=path)
    with pytest.raises(ValueError, match='lie in a checkout'):
        Recipe(model_config='lm.json')  # the train config would be looked for in lm.json/examples/
    with pytest.raises(SystemExit):
        main(['grid', 'lr_sweep', '--model_config', '/home/someone/configs/body.json'])


@pytest.mark.parametrize('size', [SIZES[0], SIZES[4]], ids=lambda size: size.name)
def test_the_lfm2_counts_are_the_real_models(size: Size) -> None:
    import torch
    from transformers import Lfm2Config, Lfm2Model

    text = dict(size.lfm2_config()['text_config'])
    text.pop('model_type')
    with torch.device('meta'):
        model = Lfm2Model(Lfm2Config(**text))
    real = sum(p.numel() for p in model.parameters()) - model.embed_tokens.weight.numel()
    assert size.body('lfm2') == real
    # Matched to the Llama body of the size within 0.1%.
    assert abs(real - size.body('llama')) / size.body('llama') < 1e-3
    # The FLOPs: every weight of the blocks but the RMSNorms, 6 FLOPs each, the convolution kernels included.
    weights = sum(p.numel() for name, p in model.named_parameters() if 'norm' not in name and 'embed' not in name)
    attention = size.layer_types().count('full_attention')
    extra = 6 * ((STATIC_DIM + SMALL_DIM) * size.d_model + size.d_model * VOCAB) + 6 * attention * 512 * size.d_model
    assert size.flops_per_token('lfm2') == 6 * weights + extra


def test_the_lfm2_config_files_are_the_generators() -> None:
    directory = Path(__file__).parents[1] / 'config' / 'model' / 'lfm2'
    for size in SIZES:
        assert json.loads((directory / f'lm_lfm2_{size.name}.json').read_text()) == size.lfm2_config()
        for variant in ('norope', 'sinusoidal'):
            written = json.loads((directory / f'lm_lfm2_{variant}_{size.name}.json').read_text())
            assert written == size.lfm2_config(f'lfm2_{variant}')
    assert SIZES[2].lfm2_config()['text_config']['layer_types'] == ['conv', 'full_attention'] * 2


def sweep_table(recipe: Recipe, sizes: list[Size], lost: tuple[str, ...] = ()) -> list[dict[str, str]]:
    """Export rows of `lr_sweep_grid(recipe)`'s static runs at `sizes`, their recipe columns read from the runs'
    own flags as the export reads them, with dev CEs from a known law: the best rate exp(-1) N^-0.4, 1.1 x off each
    sweep's centre. `lost` names runs that never finished."""
    rows = []
    for run in expand(lr_sweep_grid(recipe=recipe)):
        size = next((size for size in sizes if f'_static_{size.name}_' in run.name), None)
        if size is None or run.name in lost:
            continue
        flags = flag_values(run.flags)
        n = FAMILIES['static'].trainable(size, recipe.body)
        best = math.exp(-1.0 - 0.4 * math.log(n))
        multiplier = float(run.name.split('_x')[1].split('_')[0])
        lr = best * multiplier * 1.1
        rows.append(
            flags
            | {
                'run': run.name,
                'learning_rate': str(lr),
                'params_trainable': str(n),
                'data': 'token_blocks',
                'dev_ce': str(4.0 + 0.3 * math.log(lr / best) ** 2),
            }
        )
    return rows


def test_the_fit_of_an_lfm2_sweep_recovers_a_power_law_of_the_best_rates() -> None:
    # The lfm2 body has one model config per size: the fit must take that for one recipe.
    fit = fit_lr(sweep_table(Recipe(), SIZES[:5]))
    assert fit['recipe_tag'] == Recipe().tag
    assert fit['static']['slope'] == pytest.approx(-0.4, abs=1e-6)
    assert fit['static']['intercept'] == pytest.approx(-1.0, abs=1e-5)
    assert not any(best['at_edge'] for best in fit['static']['best'].values())
    llama = fit_lr(sweep_table(Recipe(body='llama'), SIZES[:5]))
    assert llama['static']['slope'] == pytest.approx(-0.4, abs=1e-6)


def test_a_size_with_an_incomplete_sweep_is_left_out_of_the_fit_by_name() -> None:
    lost = tuple(f'p1lr_d0.353_{T}_static_S1_x{m}_s0' for m in ('0.71', '1.41', '2'))
    fit = fit_lr(sweep_table(Recipe(), SIZES[:4], lost))['static']
    assert fit['incomplete_sizes'] == ['S1'] and 'S1' not in fit['best']
    assert fit['slope'] == pytest.approx(-0.4, abs=1e-6)
    with pytest.raises(ValueError, match='at least 3'):
        fit_lr(sweep_table(Recipe(), SIZES[:2]))


def test_a_changed_recipe_names_other_runs_and_its_fit_refuses_a_mixed_table() -> None:
    wsd, cosine, beta = Recipe(), Recipe(schedule='cosine:0.1'), Recipe(adam_beta2=0.99)
    assert len({wsd.tag, cosine.tag, beta.tag}) == 3
    assert not {run.name for run in expand(lr_sweep_grid(recipe=wsd))} & {
        r.name for r in expand(lr_sweep_grid(recipe=beta))
    }
    with pytest.raises(ValueError, match='2 recipes'):
        fit_lr(sweep_table(wsd, SIZES[:3]) + sweep_table(cosine, SIZES[3:5]))
    rows = sweep_table(wsd, SIZES[:3])
    rows[0] = rows[0] | {'adam_beta2': '0.99'}  # one run of another optimiser under the same tag
    with pytest.raises(ValueError, match='adam_beta2'):
        fit_lr(rows)
    rows = sweep_table(wsd, SIZES[:3])
    rows[1] = {key: value for key, value in rows[1].items() if key != 'lr_scheduler_kwargs'}  # an old export
    with pytest.raises(ValueError, match='export it again'):
        fit_lr(rows)
    with pytest.raises(ValueError, match='fitted on the sweep of recipe'):
        column_grid('0.706', {'recipe_tag': cosine.tag, 'static': {}, 'twin': {}}, recipe=wsd)


def test_the_twin_has_no_input_projection_in_its_flops() -> None:
    s0 = SIZES[0]
    assert (
        s0.flops_per_token('lfm2', 'static') - s0.flops_per_token('lfm2', 'twin') == 6 * (STATIC_DIM + SMALL_DIM) * 128
    )


def test_an_extended_sweep_adds_only_the_steps_asked_for_and_keeps_every_name() -> None:
    plain = {run.name: run for run in expand(lr_sweep_grid())}
    extended = {
        run.name: run for run in expand(lr_sweep_grid(extend=('static:S2:high', 'static:S2:high', 'twin:S0:low')))
    }
    assert plain.items() <= extended.items()
    added = sorted(set(extended) - set(plain))
    assert added == sorted(
        [
            f'p1lr_d0.353_{T}_static_S2_x2.83_s0',
            f'p1lr_d0.353_{T}_static_S2_x4_s0',
            f'p1lr_d0.353_{T}_twin_S0_x0.354_s0',
        ]
    )

    def rate(name: str) -> float:
        return float(extended[name].flags.split('--learning_rate ')[1].split()[0])

    centre = rate(f'p1lr_d0.353_{T}_static_S2_x1_s0')
    assert rate(f'p1lr_d0.353_{T}_static_S2_x4_s0') == pytest.approx(4 * centre, rel=1e-3)
    with pytest.raises(ValueError, match='extend item'):
        lr_sweep_grid(extend=('static:S9:high',))


FIT = {law: {'slope': -0.36, 'intercept': -1.0} for law in ('static', 'twin', 'tied')}


def _rate(flags: str) -> float:
    return float(flags.split('--learning_rate ')[1].split()[0])


def test_a_control_family_reads_the_law_it_borrows_at_its_own_count() -> None:
    runs = {run.name: run for run in expand(column_grid('0.706', FIT, families=['trained', 'factored', 'tied']))}
    s2 = SIZES[2]
    for family in ('trained', 'factored', 'tied'):
        expected = math.exp(-1.0 - 0.36 * math.log(FAMILIES[family].trainable(s2)))
        assert _rate(
            runs[f'p1_d0.706_{T}_{fit_tag(FIT, ["trained", "factored", "tied"])}_{family}_S2_s0'].flags
        ) == pytest.approx(expected, rel=1e-3)
    with pytest.raises(ValueError, match='sweep tied first'):
        column_grid('0.706', {'static': FIT['static'], 'twin': FIT['twin']}, families=['tied'])
    with pytest.raises(ValueError, match='unknown families'):
        column_grid('0.706', FIT, families=['static_small'])


def test_the_tied_twin_has_a_sweep_of_its_own_that_the_fit_reads() -> None:
    names = {run.name for run in expand(lr_sweep_grid(families=['tied']))}
    assert len(names) == 8 * 5 and f'p1lr_d0.353_{T}_tied_S2_x1_s0' in names
    rows = [row | {'run': row['run'].replace('_static_', '_tied_')} for row in sweep_table(Recipe(), SIZES[:4])]
    assert fit_lr(rows)['tied']['slope'] == pytest.approx(-0.4, abs=1e-6)


def test_the_optional_axes_add_the_rate_and_seed_checks_to_named_cells() -> None:
    grid = column_grid(
        '0.353',
        FIT,
        families=['twin'],
        sizes=[SIZES[2], SIZES[5]],
        lr_multipliers=['x0.71', 'x1.41'],
        input_lr_multipliers=[4, 16],
        data_seeds=[1],
    )
    runs = {run.name: run.flags for run in expand(grid)}
    assert len(runs) == 2 * 2 * 2
    flags = runs[f'p1_d0.353_{T}_{fit_tag(FIT, ["twin"])}_twin_S5_x1.41_in16_d1_s0']
    centre = math.exp(-1.0 - 0.36 * math.log(FAMILIES['twin'].trainable(SIZES[5])))
    assert _rate(flags) == pytest.approx(1.41 * centre, rel=1e-3)
    assert {'--input_lr_multiplier 16', '--data_seed 1', '--seed 0'} <= set(flag_pairs(flags))


def test_a_canary_is_the_start_of_a_run_with_its_schedule_shortened() -> None:
    runs = {run.name: run for run in expand(canary_grid(['trained', 'tied'], 300, input_lr_multipliers=[4]))}
    assert set(runs) == {f'p1canary300_{T}_{family}_S2_in4_s0' for family in ('trained', 'tied')}
    run = runs[f'p1canary300_{T}_tied_S2_in4_s0']
    assert run.group == 'p1-controls-canary'
    assert '--max_train_samples 38400 ' in run.flags and '--warmup_steps 60 ' in run.flags
    assert '"num_decay_steps":90,' in run.flags and '--eval_steps 15 ' in run.flags
    assert _rate(run.flags) == pytest.approx(lr_centre(SIZES[2]), rel=1e-3)


def test_the_ablation_table_runs_every_ablation_at_s2_with_three_seeds() -> None:
    runs = expand(ablation_grid(FIT))
    assert len(runs) == len(ABLATION_FAMILIES) * 3
    assert {run.group for run in runs} == {'p1-ablation'}
    assert all('_S2_' in run.name and '--max_train_samples 1378048 ' in run.flags for run in runs)
    assert {'static', 'twin', 'factored', 'lfm2-nope', 'llama-nope'} <= set(ABLATION_FAMILIES)


def flag_pairs(flags: str) -> list[str]:
    """`--name value` of each flag with one value."""
    tokens = flags.split()
    return [f'{a} {b}' for a, b in itertools.pairwise(tokens) if a.startswith('--') and not b.startswith('--')]


def test_a_grid_kind_refuses_the_options_it_does_not_take(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fit = tmp_path / 'fit.json'
    fit.write_text(json.dumps(FIT))
    for argv in (
        ['ablation', '--lr_fit', str(fit), '--sizes', 'S5'],
        ['canary', '--families', 'tied', '--seeds', '1'],
    ):
        with pytest.raises(SystemExit):
            main(['grid', *argv])
        assert 'does not take' in capsys.readouterr().err
    main(['grid', 'ablation', '--lr_fit', str(fit)])
    assert '# families static twin factored static-init' in capsys.readouterr().out


def test_the_lstm_body_is_the_one_nearest_the_llama_bodys_count() -> None:
    assert SIZES[2].lstm_layers() == 6  # the "LSTM (same size)" of the preliminary ablation, lm_lstm6.json
    for size in SIZES:
        layers = size.lstm_layers()
        gap = abs(size.body('lstm') - size.body('llama'))
        for other in (layers - 1, layers + 1):
            assert gap <= abs(other * size._lstm_layer() + 2 * size.d_model - size.body('llama')), size.name
    with pytest.raises(ValueError, match='FLOPs are counted'):
        SIZES[2].flops_per_token('lstm')


def test_the_sweep_centre_is_part_of_the_recipe() -> None:
    flat = Recipe(body='llama', lr_centre=4e-3, lr_exponent=0.0)
    assert Recipe().tag == 'r78fb0b'  # the first sweep keeps its names
    assert flat.tag != Recipe(body='llama').tag
    assert Recipe(lr_exponent=0.0).tag != Recipe().tag != Recipe(lr_centre=4e-3).tag
    # The cluster's cosine sweep; 0 and -0.0 are the same exponent.
    assert Recipe(body='llama', schedule='cosine:0.1', lr_centre=4e-3, lr_exponent=0).tag == 'rd13373'
    assert Recipe(body='llama', schedule='cosine:0.1', lr_centre=4e-3, lr_exponent=-0.0).tag == 'rd13373'

    def rate(recipe: Recipe, size: str) -> float:
        run = next(r for r in expand(lr_sweep_grid(recipe=recipe)) if r.name.endswith(f'_static_{size}_x1_s0'))
        return float(run.flags.split('--learning_rate ')[1].split()[0])

    assert rate(flat, 'S0') == rate(flat, 'S7') == pytest.approx(4e-3)
    assert rate(Recipe(body='llama'), 'S0') > rate(Recipe(body='llama'), 'S7')
    objective = next(iter(expand(objective_grid(recipe=flat))))
    assert float(objective.flags.split('--learning_rate ')[1].split()[0]) == pytest.approx(4e-3)


def test_the_command_line_centre_reaches_a_canary(capsys: pytest.CaptureFixture[str]) -> None:
    main(['grid', 'canary', '--families', 'tied', '--lr_centre', '4e-3', '--lr_exponent', '0'])
    grid = yaml.safe_load(capsys.readouterr().out)
    run = next(iter(expand(grid)))
    assert float(run.flags.split('--learning_rate ')[1].split()[0]) == pytest.approx(4e-3)


def test_the_largest_body_has_every_budget_of_the_ladder() -> None:
    fit = {family: {'slope': -0.36, 'intercept': -1.0} for family in ('static', 'twin')}
    for budget in ('5.65', '45.2'):
        assert any('_S7_' in run.name for run in expand(column_grid(budget, fit)))


@pytest.mark.parametrize(('size', 'budget', 'points'), [('S0', '0.353', 2), ('S3', '5.65', 10), ('S3', '45.2', 28)])
def test_a_cell_scores_downstream_as_often_as_three_percent_of_its_run_allows(
    size: str, budget: str, points: int
) -> None:
    flags = run_flags(SIZE[size], budget, 1e-3, Recipe(body='llama', schedule='cosine:0.1'))
    first = int(flags.split('--downstream_eval_first_step ')[1].split()[0])
    total = int(flags.split('--max_train_samples ')[1].split()[0]) // BATCH
    assert len(doubling_steps(first, total)) == points
    assert '--downstream_eval_steps' not in flags


def test_a_long_cell_checkpoints_every_hour_inside_its_job() -> None:
    assert '--max_train_hours 3.25 --checkpoint_hours 1' in COMMON


def test_a_longer_context_keeps_the_tokens_of_a_budget_and_of_its_warmup() -> None:
    short, long = (
        Recipe(body='llama', schedule='cosine:0.1'),
        Recipe(body='llama', schedule='cosine:0.1', context=2048),
    )
    assert Recipe(context=512).tag == Recipe().tag == 'r78fb0b'
    assert long.tag != short.tag

    def flag(flags: str, name: str) -> str:
        return flags.split(f'--{name} ')[1].split()[0]

    for size, budget in (('S0', '0.353'), ('S7', '1.41')):
        a, b = (run_flags(SIZE[size], budget, 1e-3, recipe) for recipe in (short, long))
        assert int(flag(b, 'max_train_samples')) * 2048 == int(flag(a, 'max_train_samples')) * 512
        assert abs(int(flag(b, 'warmup_steps')) * 4 - int(flag(a, 'warmup_steps'))) < 4  # the same tokens
        assert 'max_position_embeddings=2048' in flag(b, 'text_config_overrides')
    assert int(flag(run_flags(SIZE['S0'], '0.353', 1e-3, long), 'max_train_samples')) // 128 == 1345
    grid = column_grid('1.41', {f: {'slope': 0.0, 'intercept': -6.0} for f in ('static', 'twin')}, recipe=long)
    assert grid['evals'] == '2048'
    for flags in (grid['flags'], common_flags(2048)):
        assert '--block_size 2048 --join_token_blocks true' in flags
        assert '--max_eval_samples 1008' in flags
    assert '--join_token_blocks' not in common_flags()


def test_a_batch_of_another_size_keeps_the_tokens_of_a_budget() -> None:
    recipe = Recipe(body='llama', schedule='cosine:0.1', context=2048, batch=256)
    flags = run_flags(SIZE['S0'], '1.41', 1e-3, recipe)
    assert '--per_device_train_batch_size 128 --gradient_accumulation_steps 2' in flags  # 128 a pass at most
    assert int(flags.split('--max_train_samples ')[1].split()[0]) * 2048 == steps('1.41') * BATCH * 512


def test_a_body_without_size_overrides_gets_a_well_formed_position_limit() -> None:
    flags = run_flags(SIZE['S3'], '1.41', 1e-3, Recipe(context=2048))  # lfm2: no overrides of its own
    assert flags.split('--text_config_overrides ')[1].split()[0] == 'max_position_embeddings=2048'


def test_a_larger_batch_keeps_the_tokens_of_the_steps_and_of_the_warmup() -> None:
    base = Recipe(body='llama', schedule='cosine:0.1', context=2048)
    for size in ('S0', 'S7'):
        one, two = (run_flags(SIZE[size], '1.41', 1e-3, recipe) for recipe in (base, replace(base, batch=256)))
        steps_of = [int(f.split('--max_train_samples ')[1].split()[0]) // b for f, b in ((one, 128), (two, 256))]
        warm = [int(f.split('--warmup_steps ')[1].split()[0]) for f in (one, two)]
        assert abs(steps_of[0] - 2 * steps_of[1]) <= 1 and abs(warm[0] - 2 * warm[1]) <= 1  # floors
        evals = [int(f.split('--eval_steps ')[1].split()[0]) for f in (one, two)]
        assert evals[0] == pytest.approx(2 * evals[1], abs=1)


@pytest.mark.parametrize(
    ('context', 'batch'), [(256, 128), (768, 128), (0, 128), (-512, 128), (2048, 0), (2048, -128)]
)
def test_a_context_or_batch_that_cannot_train_is_refused(context: int, batch: int) -> None:
    with pytest.raises(ValueError, match='context|batch'):
        Recipe(context=context, batch=batch)


def test_a_batch_that_the_micro_batch_does_not_divide_is_refused() -> None:
    with pytest.raises(ValueError, match='micro-batches of 64 on 1 GPUs at S7'):
        run_flags(SIZE['S7'], '1.41', 1e-3, Recipe(body='llama', context=2048, batch=96))


def test_a_refit_renames_the_grid_and_a_seed_states_its_data_order() -> None:
    other = {law: {'slope': -0.36, 'intercept': -0.9} for law in FIT}
    names = {run.name for run in expand(column_grid('0.706', FIT))}
    assert names.isdisjoint(run.name for run in expand(column_grid('0.706', other)))
    assert fit_tag(FIT) == fit_tag(dict(reversed(FIT.items())) | {'recipe_tag': T})  # the laws alone
    assert fit_tag(FIT) == fit_tag({law: FIT[law] for law in ('static', 'twin')})  # tied is not read
    alias = {'mine': replace(FAMILIES['tied'])}  # another grid's registry, as block_grid's
    assert fit_tag(FIT, ['mine'], alias) == fit_tag(FIT, ['tied']) != fit_tag(FIT, ['mine'])
    assert fit_tag(FIT, ['static', 'tied']) != fit_tag(
        {law: FIT[law] for law in ('static', 'twin')}, ['static', 'tied']
    )
    assert fit_tag({'static': {'slope': -1, 'intercept': 0}}, ['static']) == fit_tag(
        {'static': {'slope': -1.0, 'intercept': 0.0}}, ['static']
    )
    flags = {run.name: run.flags for run in expand(column_grid('0.706', FIT, seeds=(0, 2)))}
    assert all(f' --seed {n[-1]} --data_seed {n[-1]} ' in f' {f} ' for n, f in flags.items())
    with_data = expand(column_grid('0.706', FIT, seeds=(2,), data_seeds=[5]))
    assert all(run.flags.count('--data_seed') == 1 and '--data_seed 5' in run.flags for run in with_data)


def test_the_dev_evaluation_has_one_batch_shape_at_2048() -> None:
    assert '--max_eval_samples 1008 --per_device_eval_batch_size 63 ' in common_flags(2048)
    assert '--max_eval_samples 4033 --per_device_eval_batch_size 64 ' in common_flags()  # 512 as before


def test_at_2048_only_the_largest_size_splits_a_step() -> None:
    recipe = Recipe(body='llama', schedule='cosine:0.1', context=2048)
    for name, micro in (('S0', 128), ('S5', 128), ('S6', 128), ('S7', 64)):
        flags = run_flags(SIZE[name], '1.41', 1e-3, recipe)
        assert f'--per_device_train_batch_size {micro} --gradient_accumulation_steps {128 // micro}' in flags
    assert '--per_device_train_batch_size 64' in run_flags(SIZE['S4'], '1.41', 1e-3, Recipe())  # 512 as before
    wide = run_flags(SIZE['S6'], '1.41', 1e-3, replace(recipe, batch=256))  # no pass larger than measured
    assert '--per_device_train_batch_size 128 --gradient_accumulation_steps 2' in wide


def test_a_budget_reads_the_first_directories_that_hold_it_and_never_more_than_there_is() -> None:
    held = [entry['blocks'] for entry in TOKEN_BLOCKS['directories']]
    assert len(held) == len(TRAIN_FILES) == 74 and len(set(TRAIN_FILES)) == 74 and '007' not in TRAIN_FILES
    for budget, count in (('0.353', 1), ('1.41', 2), ('5.65', 8), ('22.6', 32), ('45.2', 74)):
        for context in (512, 2048):
            sequences = steps(budget) * BATCH * 512 // context
            files = train_files(sequences, context)
            assert len(files) == count
            assert sum(b // (context // 512) for b in held[:count]) >= sequences  # enough
            assert sum(b // (context // 512) for b in held[: count - 1]) < sequences  # and no directory more
    with pytest.raises(ValueError, match='exceed'):
        train_files(sum(held) // 4 + 1, 2048)


def test_s7_under_ddp_splits_its_step_over_two_gpus_not_over_accumulation() -> None:
    recipe = Recipe(body='llama', schedule='cosine:0.1', context=2048)
    fit = {law: {'slope': -0.36, 'intercept': -1.0} for law in ('static', 'twin')}
    one = {r.name: r.flags for r in expand(column_grid('1.41', fit, recipe=recipe, sizes=[SIZE['S6'], SIZE['S7']]))}
    two = {
        r.name: r.flags
        for r in expand(
            column_grid('1.41', fit, recipe=recipe, sizes=[SIZE['S6'], SIZE['S7']], processes=PROCESSES_LONG)
        )
    }
    assert one.keys() == two.keys()
    for name, flags in one.items():
        if '_S7_' in name:
            assert '--per_device_train_batch_size 64 --gradient_accumulation_steps 2' in flags
            assert '--per_device_train_batch_size 64 --gradient_accumulation_steps 1' in two[name]
            assert flags.replace('accumulation_steps 2', 'accumulation_steps 1') == two[name]
        else:
            assert flags == two[name]  # S6 untouched


def test_the_longest_run_reads_its_own_tokens_and_keeps_its_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit = {law: {'slope': -0.36, 'intercept': -1.0} for law in ('static', 'twin')}
    recipe = Recipe(body='llama', schedule='cosine:0.1', context=2048)
    monkeypatch.setattr(scaling, 'FLAGSHIP_TABLE', tmp_path / 'none.json')
    with pytest.raises(FileNotFoundError, match='not listed yet'):
        flagship_grid(fit, recipe)
    table = {'directories': [{'name': f'flagship_{i:03d}', 'blocks': 1_400_000} for i in range(700)]}
    (tmp_path / 'table.json').write_text(json.dumps(table))
    monkeypatch.setattr(scaling, 'FLAGSHIP_TABLE', tmp_path / 'table.json')
    grid = flagship_grid(fit, recipe)
    (run,) = expand(grid)
    blocks = run.flags.split('--train_blocks ')[1].split(' --')[0].split()
    sequences = int(run.flags.split('--max_train_samples ')[1].split()[0])
    assert sequences == 244_140_672 == 1_907_349 * 128 and sequences * 2048 >= 500e9  # whole steps, 0.5T at least
    assert blocks[0] == 'data/token_blocks/fineweb_flagship_000' and len(blocks) == -(-sequences // 350_000)
    assert '--per_device_train_batch_size 64 --gradient_accumulation_steps 1' in run.flags  # S3 on two GPUs
    assert '--downstream_eval_first_step 64' in run.flags and '--max_train_hours 195' in run.flags
    assert (
        '--weight_snapshot_fractions 0.0226 0.0452 0.0904 0.181 0.362 0.723 --kept_checkpoint_fractions 0.9'
        in run.flags
    )
    with pytest.raises(ValueError, match='exceed'):
        train_files(sequences, 2048, {'directories': table['directories'][:10]})


def test_the_command_line_writes_the_longest_run_and_a_ddp_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fit = tmp_path / 'fit.json'
    fit.write_text(json.dumps({law: {'slope': -0.36, 'intercept': -1.0} for law in ('static', 'twin')}))
    table = {'directories': [{'name': f'flagship_{i:03d}', 'blocks': 1_400_000} for i in range(700)]}
    (tmp_path / 'table.json').write_text(json.dumps(table))
    monkeypatch.setattr(scaling, 'FLAGSHIP_TABLE', tmp_path / 'table.json')
    common = ['--body', 'llama', '--schedule', 'cosine:0.1', '--context', '2048', '--lr_fit', str(fit)]
    main(['grid', 'flagship', *common])
    (run,) = expand(yaml.safe_load(capsys.readouterr().out))
    assert '_static_S3_' in run.name and '--weight_snapshot_fractions' in run.flags
    main(['grid', 'column', '--budget', '1.41', '--sizes', 'S7', '--families', 'static', '--ddp', *common])
    (run,) = expand(yaml.safe_load(capsys.readouterr().out))
    assert '--per_device_train_batch_size 64 --gradient_accumulation_steps 1' in run.flags


def test_every_split_keeps_the_step_whatever_the_gpus() -> None:
    for context in (512, 2048):
        for batch in (64, 128, 256):
            for gpus in (1, 2):
                recipe = Recipe(body='llama', context=context, batch=batch)
                for size in SIZES:
                    flags = run_flags(size, '1.41', 1e-3, recipe, processes=gpus)
                    micro = int(flags.split('--per_device_train_batch_size ')[1].split()[0])
                    accumulation = int(flags.split('--gradient_accumulation_steps ')[1].split()[0])
                    assert micro * accumulation * gpus == batch, (context, batch, gpus, size.name)


def _flag(flags: str, name: str) -> str:
    return flags.split(f'--{name} ')[1].split()[0]


def test_staticlms_s_input_is_part_of_the_recipe_only_where_it_changes() -> None:
    long = Recipe(body='llama', schedule='cosine:0.1', context=2048)
    assert long.tag == replace(long, static_input='static_small').tag == 'r979d1d'  # the 2,048 sweep keeps its names
    assert Recipe(static_input='static_small').tag == 'r78fb0b'
    tags = {replace(long, static_input=name).tag for name in ('static_small', 'static', 'static_norm')}
    assert len(tags) == 3
    with pytest.raises(ValueError, match="StaticLM's inputs"):
        Recipe(static_input='learned')


def test_a_column_of_the_frozen_input_warms_both_families_up_on_its_count() -> None:
    recipe = Recipe(body='llama', schedule='cosine:0.1', context=2048, static_input='static')
    fit = {
        'recipe_tag': 'rc9fd71',  # the sweep of the frozen input
        'static': {'slope': -0.36, 'intercept': -1.0},
        'twin': {'slope': -0.5, 'intercept': 0.0},
    }
    trained = {'S0': 4_235_608, 'S3': 15_706_648, 'S7': 107_858_264}  # body + 257 d + the output layer
    warmup = {'S0': 16, 'S3': 60, 'S7': 411}  # 23, 67 and 418 with the learned 64-wide rows
    runs = {r.name: r.flags for r in expand(column_grid('1.41', fit, recipe=recipe, sizes=[SIZE[s] for s in trained]))}
    default = Recipe(body='llama', schedule='cosine:0.1', context=2048)
    assert recipe.tag == 'rc9fd71'
    old = {**fit, 'recipe_tag': default.tag}
    before = {
        r.name: r.flags for r in expand(column_grid('1.41', old, recipe=default, sizes=[SIZE[s] for s in trained]))
    }
    assert len(runs) == 6 and runs.keys().isdisjoint(before)
    for name, flags in runs.items():
        family, size = name.split('_')[4:6]
        assert int(_flag(flags, 'warmup_steps')) == warmup[size]
        if family == 'static':
            assert _flag(flags, 'config_overrides') == 'input_embedding=static,output_embedding=learned'
            assert recipe.static.trainable(SIZE[size], 'llama') == trained[size]
            expected = math.exp(-1.0 - 0.36 * math.log(trained[size]))
        else:
            assert _flag(flags, 'config_overrides') == 'input_embedding=learned,output_embedding=learned'
            expected = math.exp(-0.5 * math.log(FAMILIES['twin'].trainable(SIZE[size], 'llama')))
            assert flags.replace(f'--warmup_steps {warmup[size]} ', '') == re.sub(
                r'--warmup_steps \d+ ', '', before[name.replace(recipe.tag, default.tag)]
            )  # the twin's run changes by its warmup only
        assert _rate(flags) == pytest.approx(expected, rel=1e-3)
    with pytest.raises(ValueError, match='fitted on the sweep of recipe r979d1d'):
        column_grid('1.41', old, recipe=recipe)  # a rate measured with the other input is never read


def test_the_command_line_input_reaches_a_column_and_the_longest_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fit = tmp_path / 'fit.json'
    fit.write_text(json.dumps({law: {'slope': -0.36, 'intercept': -1.0} for law in ('static', 'twin')}))
    table = {'directories': [{'name': f'flagship_{i:03d}', 'blocks': 1_400_000} for i in range(700)]}
    (tmp_path / 'table.json').write_text(json.dumps(table))
    monkeypatch.setattr(scaling, 'FLAGSHIP_TABLE', tmp_path / 'table.json')
    common = ['--body', 'llama', '--schedule', 'cosine:0.1', '--context', '2048', '--lr_fit', str(fit)]
    tag = Recipe(body='llama', schedule='cosine:0.1', context=2048, static_input='static').tag
    for kind in (['flagship'], ['column', '--budget', '1.41', '--sizes', 'S0', '--families', 'static']):
        main(['grid', *kind, *common, '--static_input', 'static'])
        (run,) = expand(yaml.safe_load(capsys.readouterr().out))
        assert f'_{tag}_' in run.name and '--config_overrides input_embedding=static,' in run.flags
    with pytest.raises(SystemExit):
        main(['grid', 'column', *common, '--static_input', 'learned'])


def test_a_sweep_and_a_canary_centre_on_the_count_of_the_recipes_input() -> None:
    recipe = Recipe(static_input='static')
    centre = 3e-3 * (recipe.static.trainable(SIZES[2]) / 12.85e6) ** -0.36
    assert recipe.static.trainable(SIZES[2]) < FAMILIES['static'].trainable(SIZES[2])  # the 64-wide rows are gone
    sweep = {r.name: r.flags for r in expand(lr_sweep_grid(recipe=recipe))}
    canary = {r.name: r.flags for r in expand(canary_grid(['static', 'twin'], recipe=recipe))}
    for family in ('static', 'twin'):
        assert _rate(sweep[f'p1lr_d0.353_{recipe.tag}_{family}_S2_x1_s0']) == pytest.approx(centre, rel=1e-3)
        assert _rate(canary[f'p1canary300_{recipe.tag}_{family}_S2_s0']) == pytest.approx(centre, rel=1e-3)


def test_the_normed_input_trains_its_projection_and_the_norms_gain_and_bias() -> None:
    for size in (SIZES[0], SIZES[7]):
        d = size.d_model
        body_and_output = size.body() + d * VOCAB + VOCAB
        assert Recipe(static_input='static_norm').static.trainable(size) - body_and_output == (256 + 3) * d


def test_the_grids_that_compare_with_the_first_input_refuse_another(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recipe = Recipe(body='llama', schedule='cosine:0.1', static_input='static')
    fit = {law: {'slope': -0.36, 'intercept': -1.0} for law in ('static', 'twin')}
    message = 'is for lr_sweep, column, flagship, canary'
    for build in (
        lambda: ablation_grid(fit, recipe=recipe),
        lambda: objective_grid(recipe=recipe),
        lambda: scaling.arch2_grid(['static', 'twin'], recipe=recipe),
        lambda: scaling.arch3_grid(['static', 'twin'], recipe=recipe),
        lambda: block_grid.grid('q1', fit, recipe),
    ):
        with pytest.raises(ValueError, match=message):
            build()
    path = tmp_path / 'fit.json'
    path.write_text(json.dumps(fit))
    for kind in (
        ['ablation', '--lr_fit', str(path)],
        ['objective'],
        ['arch2', '--families', 'static'],
        ['arch3', '--families', 'static'],
    ):
        with pytest.raises(SystemExit):
            main(['grid', *kind, '--static_input', 'static'])
        assert message in capsys.readouterr().err
    main(['grid', 'canary', '--families', 'static', '--static_input', 'static'])  # a grid that takes it
    assert 'input_embedding=static,' in capsys.readouterr().out


def test_flops_per_token_scales_with_context_and_recipe_validates_int_warmup_and_flagship_sizes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    s0 = SIZE['S0']
    short = s0.flops_per_token('llama', 'static')
    long = s0.flops_per_token('llama', 'static', context=2048)
    assert long - short == 6 * s0.n_layer * s0.d_model * (2048 - 512)
    long_recipe = Recipe(body='llama', context=2048)
    assert long_recipe.flops_per_token(s0, 'static') == long

    assert Recipe(warmup=200).warmup == '200'
    with pytest.raises(TypeError, match='bool'):
        Recipe(warmup=True)
    with pytest.raises(ValueError, match='positive number of optimizer steps'):
        Recipe(warmup=0)

    with pytest.raises(ValueError, match='model_config, size_overrides'):
        scaling._fitted_rate({'recipe_tag': 'r000000', 'static': {'slope': -0.3, 'intercept': -1.0}}, Recipe())

    fit = tmp_path / 'fit.json'
    fit.write_text(json.dumps({law: {'slope': -0.36, 'intercept': -1.0} for law in ('static', 'twin')}))
    with pytest.raises(SystemExit):
        main(['grid', 'flagship', '--lr_fit', str(fit), '--sizes', 'S2', 'S5'])
    assert 'flagship runs one size' in capsys.readouterr().err
