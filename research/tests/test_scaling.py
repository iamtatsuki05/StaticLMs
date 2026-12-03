import json
import math
from pathlib import Path

import pytest
from transformers import LlamaConfig, LlamaModel

from staticlm_research.export import flag_values
from staticlm_research.scaling import (
    SIZES,
    SMALL_DIM,
    STATIC_DIM,
    VOCAB,
    Recipe,
    Size,
    best_lr,
    column_grid,
    fit_lr,
    lr_centre,
    lr_sweep_grid,
    main,
    steps,
    warmup_steps,
)
from staticlm_research.sweep import expand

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
    assert warmup_steps(s2, '0.353') == round(s2.trainable_static() / 65536)
    assert warmup_steps(SIZES[7], '0.088') == round(0.2 * 1346)
    assert lr_centre(s2) == pytest.approx(3e-3 * (s2.trainable_static() / 12.85e6) ** -0.36)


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

    assert rate(f'p1_d0.706_{T}_static_S2_s0') == pytest.approx(
        math.exp(-1.0 - 0.36 * math.log(s2.trainable_static())), rel=1e-3
    )
    assert rate(f'p1_d0.706_{T}_twin_S2_s0') == pytest.approx(
        math.exp(-1.0 - 0.36 * math.log(s2.trainable_twin())), rel=1e-3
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
    assert '--validation_blocks data/token_blocks/fineweb_007' in next(iter(expand(column_grid('0.088', fit)))).flags


def test_the_body_and_the_schedule_are_arguments() -> None:
    recipe = Recipe(
        body='llama',
        model_config='configs/other.json',
        size_overrides='hidden_size={d},num_hidden_layers={layers},num_attention_heads={heads}',
        schedule='wsd:0.3',
    )
    run = next(
        run for run in expand(lr_sweep_grid(recipe=recipe)) if run.name == f'p1lr_d0.353_{recipe.tag}_static_S2_x1_s0'
    )
    assert '--config_name configs/other.json' in run.flags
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
        n = size.trainable_static(recipe.body)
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
