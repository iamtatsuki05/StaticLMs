"""StaticLM's static table as a recipe choice (`scaling.TABLES`): counts, FLOPs, flags, token directories, the rates
grid, and the default left as it was."""

from pathlib import Path

import pytest
import yaml

from staticlms_research import block_grid, scaling
from staticlms_research.scaling import (
    FAMILIES,
    SIZE,
    STATIC_REVISION,
    TABLES,
    TOKENISATIONS,
    Recipe,
    Tokenisation,
    ablation_grid,
    column_grid,
    main,
    rate_grid,
)
from staticlms_research.sweep import expand


def llama(table: str = '8m') -> Recipe:
    """The main experiment's recipe at 2,048 tokens on `table`."""
    return Recipe(body='llama', schedule='cosine:0.1', context=2048, static_input='static', table=table)


FIT = {law: {'slope': -0.36, 'intercept': -1.0} for law in ('static', 'twin')}


def test_the_default_table_is_potion_8m_and_leaves_the_recipe_as_it_was() -> None:
    assert Recipe().table == '8m' and llama().tag == llama('8m').tag
    assert TABLES['8m'].flags() == STATIC_REVISION
    assert llama().static == llama('8m').static
    assert len({llama(table).tag for table in TABLES}) == len(TABLES)


@pytest.mark.parametrize(
    ('table', 'trained'),
    # Llama body: S0 0.39M, S4 10.62M, S7 84.95M; map (w + 1) d; output d V + V.
    [('8m', (4_235_608, 22_088_792, 107_858_264)), ('2m', (4_211_032, 22_015_064, 107_710_808))],
)
def test_staticlms_counts_the_map_of_its_tables_width(table: str, trained: tuple[int, ...]) -> None:
    static = llama(table).static
    for size, count in zip(('S0', 'S4', 'S7'), trained, strict=True):
        d = SIZE[size].d_model
        assert static.trainable(SIZE[size], 'llama') == SIZE[size].body('llama') + (TABLES[table].width + 1) * d + (
            d * 29528 + 29528
        )
        assert static.trainable(SIZE[size], 'llama') == count


def test_the_whole_32m_vocabulary_widens_the_output_layer_and_the_flops() -> None:
    s4, d = SIZE['S4'], SIZE['S4'].d_model
    whole, cut = llama('32m').static, llama('32m-cut').static
    assert whole.trainable(s4, 'llama') - cut.trainable(s4, 'llama') == (63091 - 29528) * (d + 1)
    assert s4.flops_per_token('llama', 'static', 63091, 512, 0) - s4.flops_per_token(
        'llama', 'static', 29528, 512, 0
    ) == 6 * d * (63091 - 29528)
    assert s4.flops_per_token() == s4.flops_per_token('lfm2', 'static', 29528, 256, 64)  # the default as it was


def test_the_cut_table_reads_potion_32m_with_the_8m_tokenizer_and_data() -> None:
    (run,) = expand(column_grid('1.41', FIT, recipe=llama('32m-cut'), families=['static'], sizes=[SIZE['S0']]))
    assert (
        '--static_model_name_or_path minishlab/potion-base-32M --static_model_revision '
        '1e5a03f8eeb2c98b928fbbd846f22f816360919f --tokenizer_name_or_path minishlab/potion-base-8M '
        f'--tokenizer_revision {STATIC_REVISION.split()[-1]}'
    ) in run.flags
    assert '--train_blocks data/token_blocks/fineweb_000 data/token_blocks/fineweb_001 ' in run.flags
    assert '--validation_blocks data/token_blocks/fineweb_007 ' in run.flags


def test_the_whole_32m_table_reads_only_its_own_tokens() -> None:
    (run,) = expand(column_grid('1.41', FIT, recipe=llama('32m'), families=['static'], sizes=[SIZE['S0']]))
    assert '--static_model_name_or_path minishlab/potion-base-32M ' in run.flags
    assert '--tokenizer_name_or_path' not in run.flags
    train = run.flags.split('--train_blocks ')[1].split(' --')[0].split()
    # 1.41B at 2,048 is 689,024 sequences; two directories of about 330,000 joined blocks hold fewer, so a third is read.
    assert train == [f'data/token_blocks_potion32m/fineweb_{name}' for name in ('000', '001', '002')]
    # The dev set is the first 3,000 documents of the held-out file in both tokenisations: 966 sequences here.
    assert '--validation_blocks data/token_blocks_potion32m/fineweb_007 ' in run.flags
    assert '--max_eval_samples 966 --per_device_eval_batch_size 46 ' in run.flags
    assert 'data/token_blocks/' not in run.flags


def test_the_32m_manifest_holds_the_data_workers_counts() -> None:
    table = TOKENISATIONS['32m'].directories()
    assert table['vocab_sha256'].startswith('c1a93758')
    assert [(entry['name'], entry['blocks']) for entry in table['directories']] == [
        ('000', 1_321_109),
        ('001', 1_321_514),
        ('002', 1_322_456),
    ]


def test_the_whole_32m_table_waits_for_its_token_directories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(scaling.TOKENISATIONS, '32m', Tokenisation('x/{}', tmp_path / 'missing.json', 4))
    with pytest.raises(FileNotFoundError, match='not listed yet'):
        column_grid('1.41', FIT, recipe=llama('32m'), families=['static'])
    with pytest.raises(ValueError, match='the longest run has tokens of potion-base-8M only'):
        scaling.directory_table('500', scaling.TOKENISATIONS['32m'])


def test_a_family_with_a_table_of_its_own_refuses_another_table() -> None:
    families = llama('2m').families
    for name in ('normperm', 'out-init2m'):
        with pytest.raises(ValueError, match='reads a table of potion-base-8M'):
            families[name].flags()
    assert '--static_model_name_or_path minishlab/potion-base-2M' in families['twin'].flags()
    assert FAMILIES['normperm'].flags()  # on the default table, as before


def test_the_grids_that_compare_with_potion_8m_refuse_another_table() -> None:
    with pytest.raises(ValueError, match='another table \\(here 2m\\)'):
        ablation_grid(FIT, recipe=Recipe(table='2m'))


def test_the_rates_grid_runs_each_size_at_its_rate_and_its_multiples() -> None:
    recipe = llama('2m')
    runs = {run.name: run.flags for run in expand(rate_grid('1.41', {'S0': 3e-3, 'S7': 1e-3}, recipe))}
    names = sorted(runs)
    assert len(names) == 2 and all(name.startswith(f'p1rate_d1.41_{recipe.tag}_q') for name in names)
    rates = {
        name.split('_static_')[1][:2]: float(flags.split('--learning_rate ')[1].split()[0])
        for name, flags in runs.items()
    }
    assert rates == {'S0': 3e-3, 'S7': 1e-3}
    neighbour = expand(rate_grid('1.41', {'S4': 2e-3}, recipe, lr_multipliers=['x0.71', 'x1']))
    assert sorted(float(run.flags.split('--learning_rate ')[1].split()[0]) for run in neighbour) == [1.42e-3, 2e-3]
    with pytest.raises(ValueError, match='rates need known sizes'):
        rate_grid('1.41', {'S9': 1e-3}, recipe)


def test_the_command_line_writes_the_rates_grid_of_a_table(capsys: pytest.CaptureFixture[str]) -> None:
    common = ['--body', 'llama', '--schedule', 'cosine:0.1', '--context', '2048', '--static_input', 'static']
    main(['grid', 'rates', '--budget', '1.41', '--rates', 'S0=3e-3', '--table', '32m-cut', *common])
    (run,) = expand(yaml.safe_load(capsys.readouterr().out))
    assert '--tokenizer_name_or_path minishlab/potion-base-8M' in run.flags
    with pytest.raises(SystemExit):
        main(['grid', 'rates', '--rates', 'S0:3e-3', *common])
    with pytest.raises(SystemExit):
        main(['grid', 'column', '--rates', 'S0=3e-3', *common])  # a kind that does not take rates


def test_the_size_table_counts_the_chosen_table(capsys: pytest.CaptureFixture[str]) -> None:
    main(['table', '--body', 'llama', '--static_input', 'static', '--table', '32m'])
    rows = {line.split('\t')[0]: line.split('\t') for line in capsys.readouterr().out.splitlines()[1:]}
    assert int(rows['S4'][6]) == llama('32m').static.trainable(SIZE['S4'], 'llama')
    assert int(rows['S4'][6]) == SIZE['S4'].body('llama') + 513 * 384 + 384 * 63091 + 63091


def test_the_twin_on_the_whole_32m_vocabulary_learns_both_tables_of_63091_rows() -> None:
    s4, d = SIZE['S4'], SIZE['S4'].d_model
    twin = llama('32m').families['twin']
    assert twin.trainable(s4, 'llama') == s4.body('llama') + 63091 * d + d * 63091 + 63091


@pytest.mark.parametrize('kind', ['objective', 'arch2', 'arch3', 'block_grid'])
def test_every_grid_that_compares_with_potion_8m_refuses_another_table(kind: str) -> None:
    recipe = Recipe(table='32m-cut')
    build = {
        'objective': lambda: scaling.objective_grid(recipe=recipe),
        'arch2': lambda: scaling.arch2_grid(['static', 'twin'], recipe=recipe),
        'arch3': lambda: scaling.arch3_grid(['static', 'twin'], recipe=recipe),
        'block_grid': lambda: block_grid.grid('q1', FIT, recipe),
    }[kind]
    with pytest.raises(ValueError, match='another table'):
        build()


def test_a_canary_of_a_family_with_a_table_of_its_own_refuses_another_table() -> None:
    with pytest.raises(ValueError, match='reads a table of potion-base-8M'):
        scaling.canary_grid(['normperm'], recipe=Recipe(table='2m'))


def test_a_run_refuses_a_family_of_another_tokenisation_than_the_recipes() -> None:
    with pytest.raises(ValueError, match='the family reads minishlab/potion-base-8M, the recipe the tokens of'):
        scaling.run_flags(SIZE['S0'], '1.41', 1e-3, llama('32m'), FAMILIES['twin'])


def test_the_32m_dev_set_is_the_manifests() -> None:
    dev = TOKENISATIONS['32m'].directories()['dev']
    assert (
        TOKENISATIONS['32m'].dev_blocks == dev['stored_blocks_512']
        and dev['stored_blocks_512'] // 4 == dev['sequences_2048']
    )


def test_the_rates_grid_refuses_a_size_given_twice(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(['grid', 'rates', '--rates', 'S0=1e-3', 'S0=2e-3'])
    assert 'gives a size twice' in capsys.readouterr().err


def test_the_table_choice_holds_on_the_rwkv7_body() -> None:
    recipe = Recipe(body='rwkv7', schedule='cosine:0.1', context=2048, static_input='static', table='32m')
    s4, d = SIZE['S4'], SIZE['S4'].d_model
    assert recipe.static.trainable(s4, 'rwkv7') == s4.body('rwkv7') + 513 * d + d * 63091 + 63091
    (run,) = expand(rate_grid('1.41', {'S4': 2e-3}, recipe))
    assert 'lm_rwkv7_S4.json' in run.flags and '--train_blocks data/token_blocks_potion32m/fineweb_000 ' in run.flags
    assert 'rwkv7_kernel=fla' in run.flags
    assert '--validation_blocks data/token_blocks_potion32m/fineweb_007 ' in run.flags
    assert '--max_eval_samples 966 ' in run.flags
    # The warmup is the 32M StaticLM's trained count in tokens: more than the 8M table's at this size.
    eight = Recipe(body='rwkv7', schedule='cosine:0.1', context=2048, static_input='static')
    (small,) = expand(rate_grid('1.41', {'S4': 2e-3}, eight))
    warmup = {
        name: int(flags.split('--warmup_steps ')[1].split()[0]) for name, flags in ((0, run.flags), (1, small.flags))
    }
    assert warmup[0] == round(recipe.static.trainable(s4, 'rwkv7') / (128 * 2048)) > warmup[1]
