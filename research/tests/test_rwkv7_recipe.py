"""The recipe of the RWKV-7 body: its grids name the round-2 configs trained with flash-linear-attention's kernel, and
its trained counts and FLOPs are those of the models the grids build."""

import json
from pathlib import Path

import pytest
import torch
import yaml
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoConfig

from staticlm import StaticLMForCausalLM
from staticlm_research import mixer_body
from staticlm_research.export import flag_values
from staticlm_research.scaling import (
    ARCH2_CONFIG,
    SIZE,
    SIZES,
    STATIC_DIM,
    VOCAB,
    Recipe,
    Size,
    canary_grid,
    column_grid,
    flagship_grid,
    lr_sweep_grid,
    main,
)
from staticlm_research.sweep import expand

ROOT = Path(__file__).resolve().parents[2]
RECIPE = Recipe(body='rwkv7', schedule='cosine:0.1', context=2048, static_input='static')
FIT = {law: {'slope': -0.36, 'intercept': -1.0} for law in ('static', 'twin')}


def _model(flags: str, device: str = 'meta') -> StaticLMForCausalLM:
    """The model of a run's flags, its config read as `staticlm`'s `build_model` reads it, with a random table."""
    values = flag_values(flags)
    config = AutoConfig.from_pretrained(ROOT / values['config_name'].removeprefix('code/'))
    config.update_from_string(values['config_overrides'])
    config.get_text_config().update_from_string(values['text_config_overrides'])
    with torch.device(device):
        return StaticLMForCausalLM(config, torch.randn(VOCAB, STATIC_DIM))


def test_the_kernel_and_the_body_enter_the_tag() -> None:
    assert len({Recipe(body='rwkv7').tag, Recipe(body='llama').tag, Recipe(body='rwkv7', size_overrides='').tag}) == 3


@pytest.mark.parametrize('size', SIZES, ids=lambda size: size.name)
def test_the_trained_counts_are_the_models_the_grid_names(size: Size) -> None:
    runs = {run.name.split('_')[4]: run.flags for run in expand(column_grid('1.41', FIT, recipe=RECIPE, sizes=[size]))}
    assert runs.keys() == {'static', 'twin'}
    for family, flags in runs.items():
        model = _model(flags)
        text = model.config.get_text_config()
        assert (text.rwkv7_kernel, text.max_position_embeddings) == ('fla', 2048)
        assert text.mixers == ['rwkv7'] * size.n_layer
        trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert trained == RECIPE.families[family].trainable(size, 'rwkv7')


def test_a_column_names_the_rwkv7_configs_the_kernel_the_input_and_warms_up_on_the_new_counts() -> None:
    trained = {'S0': 4_235_480, 'S7': 107_854_424}  # StaticLM with the frozen rows: body + 257 d + the output layer
    warmup = {'S0': 16, 'S7': 411}  # steps of 128 x 2,048
    grid = column_grid('1.41', FIT, recipe=RECIPE, sizes=[SIZE[name] for name in trained])
    for run in expand(grid):
        family, size = run.name.split('_')[4:6]
        values = flag_values(run.flags)
        assert values['config_name'] == f'code/research/config/model/arch2/lm_rwkv7_{size}.json'
        assert values['text_config_overrides'] == 'rwkv7_kernel=fla,max_position_embeddings=2048'
        layer = 'static' if family == 'static' else 'learned'
        assert values['config_overrides'] == f'input_embedding={layer},output_embedding=learned'
        assert int(values['warmup_steps']) == warmup[size]
    assert RECIPE.static.trainable(SIZE['S0'], 'rwkv7') == trained['S0']
    assert RECIPE.static.trainable(SIZE['S7'], 'rwkv7') == trained['S7']


def test_every_grid_of_the_recipe_trains_with_the_kernel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    table = {'directories': [{'name': f'flagship_{i:03d}', 'blocks': 1_400_000} for i in range(700)]}
    (tmp_path / 'table.json').write_text(json.dumps(table))
    monkeypatch.setattr('staticlm_research.scaling.FLAGSHIP_TABLE', tmp_path / 'table.json')
    grids = [lr_sweep_grid(recipe=RECIPE), flagship_grid(FIT, RECIPE), canary_grid(['static', 'twin'], recipe=RECIPE)]
    for grid in grids:
        for run in expand(grid):
            assert f'_{RECIPE.tag}_' in run.name
            assert flag_values(run.flags)['text_config_overrides'].startswith('rwkv7_kernel=fla,')


def test_the_command_line_body_reaches_the_recipe(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fit = tmp_path / 'fit.json'
    fit.write_text(json.dumps(FIT))
    recipe = ['--body', 'rwkv7', '--schedule', 'cosine:0.1', '--context', '2048', '--static_input', 'static']
    main(
        ['grid', 'column', '--budget', '1.41', '--lr_fit', str(fit), '--sizes', 'S0', '--families', 'static', *recipe]
    )
    (run,) = expand(yaml.safe_load(capsys.readouterr().out))
    assert run.name == f'p1_d1.41_{RECIPE.tag}_{run.name.split("_")[3]}_static_S0_s0'
    assert '--config_name code/research/config/model/arch2/lm_rwkv7_S0.json ' in run.flags
    main(['table', '--body', 'rwkv7'])
    rows = [line.split('\t') for line in capsys.readouterr().out.splitlines()[1:]]
    widths = [
        json.loads((ROOT / ARCH2_CONFIG.format(body='rwkv7').format(size=size.name)).read_text()) for size in SIZES
    ]
    assert [int(row[4]) for row in rows] == [width['text_config']['intermediate_size'] for width in widths]


@pytest.mark.parametrize('family', ['static', 'twin'])
def test_the_flops_are_the_counted_products_of_a_forward(family: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """FlopCounterMode counts matrix products (2 FLOPs per multiply-add), not elementwise work: the token shifts, the
    decay, the norms, the bonus, nor `solve_triangular` within `dplr_chunked`. The forward's products, the recurrence
    left out, are a third of `flops_per_token` without its recurrence term, exactly; with `dplr_chunked`, the
    recurrence adds its chunked form: per head and token the four head_dim^2 products of the step form and 9 x 16 x
    head_dim more within the chunk."""
    size, tokens = SIZE['S0'], 32  # whole chunks of 16, nothing padded
    # StaticLM's input: the 256-wide rows and the 64-wide ones, whose projection flops_per_token counts.
    recipe = Recipe(body='rwkv7')
    (run,) = expand(column_grid('0.706', FIT, recipe=recipe, families=[family], sizes=[size]))
    model = _model(run.flags, 'cpu')
    ids = torch.randint(0, VOCAB, (1, tokens))

    def counted() -> int:
        with FlopCounterMode(display=False) as counter, torch.no_grad():
            model(ids)
        return counter.get_total_flops()

    full = counted()
    monkeypatch.setattr(mixer_body, 'dplr_chunked', lambda q, k, v, log_w, a, b: v)
    products = counted()
    recurrence = 6 * size.n_layer * 4 * 64 * size.d_model
    assert 3 * products == tokens * (size.flops_per_token('rwkv7', family) - recurrence)
    assert full - products == tokens * size.n_layer * size.heads * 2 * (4 * 64 * 64 + 9 * 16 * 64)
