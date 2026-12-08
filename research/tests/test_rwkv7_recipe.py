"""The recipe of the RWKV-7 body: its grids name the round-2 configs trained with flash-linear-attention's kernel, and
its trained counts and FLOPs are those of the models the grids build."""

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoConfig

from staticlms import StaticLMForCausalLM
from staticlms.models.mixer_body import modeling_mixer_body
from staticlms.optimization import parameter_components
from staticlms_research.export import flag_values
from staticlms_research.scaling import (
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
from staticlms_research.sweep import expand

ROOT = Path(__file__).resolve().parents[2]
RECIPE = Recipe(body='rwkv7', schedule='cosine:0.1', context=2048, static_input='static')
FIT = {law: {'slope': -0.36, 'intercept': -1.0} for law in ('static', 'twin')}


def _model(flags: str, device: str = 'meta') -> StaticLMForCausalLM:
    """The model of a run's flags, its config read as `staticlms`'s `build_model` reads it, with a random table."""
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
    monkeypatch.setattr('staticlms_research.scaling.FLAGSHIP_TABLE', tmp_path / 'table.json')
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
    monkeypatch.setattr(modeling_mixer_body, 'dplr_chunked', lambda q, k, v, log_w, a, b: v)
    products = counted()
    recurrence = 6 * size.n_layer * 4 * 64 * size.d_model
    assert 3 * products == tokens * (size.flops_per_token('rwkv7', family) - recurrence)
    assert full - products == tokens * size.n_layer * size.heads * 2 * (4 * 64 * 64 + 9 * 16 * 64)


def _values(grid: dict[str, Any]) -> dict[tuple[str, str], dict[str, str]]:
    """(family, size) -> the flags of each run of `grid`, the last value of each."""
    runs = {}
    for run in expand(grid):
        family, size = run.name.split('_')[4:6]
        runs[family, size] = dict(re.findall(r'--(\w+) (\S+)', run.flags))
    return runs


@pytest.mark.parametrize(('processes', 'accumulated'), [(1, 4), (2, 2)])
def test_every_size_and_family_takes_32_sequences_a_pass(processes: int, accumulated: int) -> None:
    gpus = {size.name: processes for size in SIZES}
    runs = _values(column_grid('1.41', FIT, recipe=RECIPE, processes=gpus))
    assert len(runs) == 2 * len(SIZES)
    for values in runs.values():
        assert values['per_device_train_batch_size'] == '32'
        assert values['gradient_accumulation_steps'] == str(accumulated)


def test_the_first_downstream_step_follows_the_body_s_own_speeds() -> None:
    """At 5.65B, RWKV-7's own costs move the first step from the one the lfm2 throughput gives the Llama body: its
    dearer points and setup afford fewer points (later) at S0, at S3 (an interpolated size) and at S4."""
    sizes = [SIZE[name] for name in ('S0', 'S3', 'S4', 'S7')]
    first = {}
    for body in ('rwkv7', 'llama'):
        recipe = replace(RECIPE, body=body, model_config='', size_overrides=None)
        runs = _values(column_grid('5.65', FIT, recipe=recipe, families=['static'], sizes=sizes))
        first[body] = {size: int(values['downstream_eval_first_step']) for (_, size), values in runs.items()}
    assert first == {
        'rwkv7': {'S0': 16384, 'S3': 2048, 'S4': 512, 'S7': 64},
        'llama': {'S0': 8192, 'S3': 1024, 'S4': 256, 'S7': 64},
    }


def test_a_warmup_in_optimizer_steps_replaces_the_token_rule_under_another_tag() -> None:
    steps = replace(RECIPE, warmup='200')
    assert steps.tag != RECIPE.tag
    for values in _values(column_grid('1.41', FIT, recipe=steps, sizes=[SIZE['S0'], SIZE['S7']])).values():
        assert values['warmup_steps'] == '200'
    for bad in ('0', '-5', '1.5', 'updates'):
        with pytest.raises(ValueError, match='warmup'):
            replace(RECIPE, warmup=bad)
    with pytest.raises(ValueError, match='does not end within the 75 steps'):
        canary_grid(['static'], 300, replace(RECIPE, warmup='75'))


def test_the_command_line_warmup_reaches_the_recipe(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fit = tmp_path / 'fit.json'
    fit.write_text(json.dumps(FIT))
    recipe = ['--body', 'rwkv7', '--schedule', 'cosine:0.1', '--context', '2048', '--static_input', 'static']
    command = ['grid', 'column', '--budget', '1.41', '--lr_fit', str(fit), '--sizes', 'S0', '--families', 'static']
    main([*command, *recipe, '--warmup', '200'])
    (run,) = expand(yaml.safe_load(capsys.readouterr().out))
    assert f'_{replace(RECIPE, warmup="200").tag}_' in run.name
    assert ' --warmup_steps 200 ' in run.flags


def test_a_multiple_of_the_token_rule_warms_up_longer_under_the_same_cap_and_another_tag() -> None:
    longer = replace(RECIPE, warmup='tokens:4')
    assert len({longer.tag, RECIPE.tag, replace(RECIPE, warmup='4').tag}) == 3
    assert replace(RECIPE, warmup='tokens:1') == RECIPE and replace(RECIPE, warmup='tokens:04') == longer
    sizes = [SIZE['S0'], SIZE['S7']]
    for budget, warmup in (('1.41', {'S0': 64, 'S7': 1076}), ('5.65', {'S0': 64, 'S7': 1645})):
        # At 1.41B, 4 x 411 steps of S7 pass 20% of its 5,383: the cap binds, as it would for the token rule.
        runs = _values(column_grid(budget, FIT, recipe=longer, sizes=sizes))
        assert {key: int(values['warmup_steps']) for key, values in runs.items()} == {
            (family, size): steps for family in ('static', 'twin') for size, steps in warmup.items()
        }
    for bad in ('tokens:0', 'tokens:-4', 'tokens:1.5', 'tokens:', 'tokens:4:2', 'updates:4', 'TOKENS:4'):
        with pytest.raises(ValueError, match='warmup'):
            replace(RECIPE, warmup=bad)


def test_a_fixed_warmup_ends_within_the_run_and_before_a_decay() -> None:
    """A canary of 300 steps of 128 x 512 runs 75 steps at 2,048 tokens."""
    (run,) = expand(canary_grid(['static'], 300, replace(RECIPE, warmup='74')))
    assert ' --warmup_steps 74 ' in run.flags
    with pytest.raises(ValueError, match='does not end within the 75 steps'):
        canary_grid(['static'], 300, replace(RECIPE, warmup='75'))
    wsd = replace(RECIPE, schedule='wsd:0.4')  # a decay of 30 steps
    canary_grid(['static'], 300, replace(wsd, warmup='45'))
    with pytest.raises(ValueError, match='runs into the decay'):
        canary_grid(['static'], 300, replace(wsd, warmup='46'))
    with pytest.raises(ValueError, match='runs into the decay'):  # tokens:4 gives 15 steps, the cap's
        canary_grid(['static'], 300, replace(wsd, schedule='wsd:0.85', warmup='tokens:4'))
    canary_grid(['static'], 300, wsd)  # the token rule's 16 steps (20% of the run at most) are not checked


def test_the_static_input_rate_trains_the_projection_of_static_only_under_another_tag() -> None:
    faster = replace(RECIPE, static_input_lr=2)
    assert faster.tag != RECIPE.tag and replace(RECIPE, static_input_lr=1.0) == RECIPE
    assert replace(RECIPE, static_input_lr=2.0).tag == faster.tag
    for recipe, expected in ((RECIPE, None), (faster, '2.0')):
        runs = _values(column_grid('1.41', FIT, recipe=recipe, sizes=[SIZE['S0']]))
        assert runs['static', 'S0'].get('input_lr_multiplier') == expected
        assert 'input_lr_multiplier' not in runs['twin', 'S0']
    (run,) = expand(column_grid('1.41', FIT, recipe=faster, families=['static'], sizes=[SIZE['S0']]))
    model = _model(run.flags)
    groups = parameter_components(model, {'input': 2.0})
    assert sorted(name for name, group in groups.items() if group == 'input') == [
        'model.input_embedding.proj.bias',
        'model.input_embedding.proj.weight',
    ]
    for bad in (0, -1, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='static_input_lr'):
            replace(RECIPE, static_input_lr=bad)
    with pytest.raises(ValueError, match='inlr axis'):
        column_grid('1.41', FIT, recipe=faster, sizes=[SIZE['S0']], input_lr_multipliers=[4])
    for families, donor in ((['twin'], None), (['init-table'], None), (['transplant-frozen'], 'runs/donor')):
        with pytest.raises(ValueError, match='which the grid lacks'):
            column_grid('1.41', FIT, recipe=faster, families=families, sizes=[SIZE['S0']], donor=donor)
    with pytest.raises(ValueError, match='another input rate'):
        column_grid('1.41', FIT, recipe=faster, families=['static', 'init-table'], sizes=[SIZE['S0']])
    with pytest.raises(ValueError, match='another input rate'):
        Recipe(static_input_lr=2).require_default_input('ablation')


def test_the_command_line_takes_the_warmup_multiple_and_the_static_input_rate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fit = tmp_path / 'fit.json'
    fit.write_text(json.dumps(FIT))
    recipe = ['--body', 'rwkv7', '--schedule', 'cosine:0.1', '--context', '2048', '--static_input', 'static']
    command = ['grid', 'column', '--budget', '1.41', '--lr_fit', str(fit), '--sizes', 'S7']
    main([*command, *recipe, '--warmup', 'tokens:4', '--static_input_lr', '2'])
    runs = {run.name.split('_')[4]: run for run in expand(yaml.safe_load(capsys.readouterr().out))}
    tag = replace(RECIPE, warmup='tokens:4', static_input_lr=2).tag
    assert all(f'_{tag}_' in run.name for run in runs.values())
    assert all(' --warmup_steps 1076 ' in run.flags for run in runs.values())
    assert '--input_lr_multiplier 2.0' in runs['static'].flags and '--input_lr_multiplier' not in runs['twin'].flags
    for bad, refusal in (
        (['--warmup', 'tokens:0'], 'warmup must be'),
        (['--static_input_lr', '0'], 'static_input_lr'),
    ):
        with pytest.raises(SystemExit):
            main([*command, *recipe, *bad])
        assert refusal in capsys.readouterr().err
    with pytest.raises(ValueError, match='inlr axis'):
        main([*command, *recipe, '--static_input_lr', '2', '--input_lr_multipliers', '4'])


def test_the_ordinary_model_at_half_a_trillion_reads_every_flagship_directory_on_one_or_two_gpus(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fit = tmp_path / 'fit.json'
    fit.write_text(json.dumps({law: {'slope': 0.0, 'intercept': -5.809142990314028} for law in ('static', 'twin')}))
    recipe = ['--body', 'rwkv7', '--schedule', 'cosine:0.1', '--context', '2048', '--static_input', 'static']
    recipe += ['--warmup', 'tokens:4']
    flags: dict[str, str] = {}
    for gpus in ('1', '2'):
        main(
            ['grid', 'flagship', '--lr_fit', str(fit), '--families', 'twin', '--sizes', 'S2', '--gpus', gpus, *recipe]
        )
        out = capsys.readouterr().out
        assert out.startswith(f'# Written by python -m staticlms_research.scaling grid flagship --gpus {gpus} ')
        (run,) = expand(yaml.safe_load(out))
        flags[gpus] = run.flags
    blocks = flags['2'].split('--train_blocks ')[1].split(' --')[0].split()
    assert blocks == [f'data/token_blocks/fineweb_flagship_{i:03d}' for i in range(756)]  # the committed table, whole
    values = dict(re.findall(r'--(\w+) (\S+)', flags['2']))
    assert (values['max_train_samples'], values['warmup_steps'], values['learning_rate']) == (
        '244140672',  # 1,907,349 steps of 128
        '164',  # tokens:4 at 256 x 4, as in the main experiment
        '3.000e-03',
    )
    assert values['config_overrides'] == 'input_embedding=learned,output_embedding=learned'
    assert '--per_device_train_batch_size 32 --gradient_accumulation_steps 2' in flags['2']
    assert flags['1'] == flags['2'].replace('--gradient_accumulation_steps 2', '--gradient_accumulation_steps 4')
    with pytest.raises(SystemExit):
        main(['grid', 'column', '--budget', '1.41', '--lr_fit', str(fit), '--gpus', '1', *recipe])
    assert 'does not take --gpus' in capsys.readouterr().err


def test_the_committed_flagship_table_names_only_relative_directories_and_counts() -> None:
    table = json.loads((ROOT / 'research/config/grid/token_blocks_flagship.json').read_text())
    assert set(table) == {'manifest_sha256', 'directories'}  # the repository is public: nothing else rides along
    for entry in table['directories']:
        assert set(entry) == {'name', 'source', 'excluded', 'blocks', 'directory'}
        for path in (entry['source'], entry['directory']):
            assert not Path(path).is_absolute() and '..' not in Path(path).parts and '~' not in path
