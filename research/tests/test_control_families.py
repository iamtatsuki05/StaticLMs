"""The control and ablation families of the scaling paper: what each trains and freezes, its trained-parameter count
against the real model the grid's flags build, saving and reloading, the norm-stratified table, the input layer's
rate and the data-order seed."""

import itertools
import shlex
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.numpy import load_file, save_file
from transformers import AutoConfig

from staticlms import StaticLMConfig, StaticLMForCausalLM
from staticlms.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS
from staticlms.static_table import read_static_table
from staticlms.trainer import StaticLMTrainer
from staticlms_research import input_variants
from staticlms_research.export import RUN_FAMILY, parameters_by_part
from staticlms_research.input_variants import INPUT_NORM_GAIN
from staticlms_research.scaling import (
    ARCH2_FAMILIES,
    ARCH2_PROBES,
    FAMILIES,
    INIT_FAMILIES,
    NORMPERM_TABLE,
    SIZE,
    VOCAB,
    Recipe,
    canary_grid,
    column_grid,
)
from staticlms_research.stratified_table import strata, stratified_permutation, write
from staticlms_research.sweep import expand
from staticlms_research.train import build_trainer
from tests.cli.conftest import Parse
from tests.text_configs import SMALL_GPT2, small_gpt2_overrides
from tests.text_data import save_tokenizer

REPOSITORY = Path(__file__).parents[2]
FIT = {law: {'slope': -0.36, 'intercept': -1.0} for law in ('static', 'twin', 'tied')}
DEFAULT_RECIPE = Recipe()
STATIC_INPUT_RECIPE = Recipe(static_input='static')


@pytest.fixture
def registered() -> Iterator[None]:
    saved = dict(INPUT_EMBEDDINGS)
    input_variants.register()
    yield
    INPUT_EMBEDDINGS.clear()
    INPUT_EMBEDDINGS.update(saved)


def _flag(flags: list[str], name: str) -> str | None:
    """The last value of `--name` in a run's flags."""
    values = [flags[i + 1] for i, flag in enumerate(flags) if flag == f'--{name}']
    return values[-1] if values else None


def _grid_model(family: str, size: str, recipe: Recipe) -> StaticLMForCausalLM:
    """The model the grid's flags of `family` at `size` under `recipe` build, on the meta device, as `build_model`
    builds it from the run's config file and overrides (tables of zeros in place of the static models)."""
    grid = column_grid('0.706', FIT, recipe=recipe, families=[family])
    run = next(run for run in expand(grid) if f'_{size}_' in run.name)
    flags = shlex.split(run.flags)
    config_name = _flag(flags, 'config_name')
    assert config_name is not None and config_name.startswith('code/')
    config = AutoConfig.from_pretrained(REPOSITORY / config_name.removeprefix('code/'))
    config.update_from_string(_flag(flags, 'config_overrides'))
    if text := _flag(flags, 'text_config_overrides'):
        config.get_text_config().update_from_string(text)
    tables: dict[str, torch.Tensor] = {}
    if _flag(flags, 'output_static_model_name_or_path') is not None:
        config.output_embedding_size = 64  # potion-base-2M
        tables['output_static_table'] = torch.zeros(VOCAB, 64)
    with torch.device('meta'):
        return StaticLMForCausalLM(config, torch.zeros(VOCAB, 256), **tables)


FROZEN = {
    'static': {'model.static_table'},
    'twin': set(),
    'trained': set(),
    'factored': set(),
    'tied': set(),
    'normperm': {'model.static_table'},
    'static-normperm': {'model.static_table'},
    'static-init': set(),
    'small-only': set(),
    'static-frozen': {'model.static_table'},
    'static-unit': {'model.static_table'},
    'static-norm': {'model.static_table'},
    'out-small64': {'model.static_table'},
    'out-init2m': {'model.static_table'},
    'out-small2m': {'model.static_table', 'output_static_table'},
    'out-unit2m': {'model.static_table', 'output_static_table'},
    'lfm2-nope': {'model.static_table'},
    'lfm2-sinus': {'model.static_table'},
    'llama': {'model.static_table'},
    'llama-nope': {'model.static_table'},
    'lstm': {'model.static_table'},
    # A training-only objective leaves StaticLM's model.
    'nextchunk': {'model.static_table'},
    'meap': {'model.static_table'},
    # The round-2 bodies and probes, and the Llama body's twin.
    'llama-twin': set(),
    **{name: set() if name.endswith('-twin') else {'model.static_table'} for name in ARCH2_FAMILIES + ARCH2_PROBES},
    # The round-3 pilots: the frozen N-gram table is a static table too.
    'ngram-learned': {'model.static_table'},
    'ngram-frozen': {'model.static_table', 'model.input_embedding.ngram_static_table'},
    'llama-loop2': {'model.static_table'},
    'llama-loop2-twin': set(),
    'llama-deep2': {'model.static_table'},
}
"""The frozen tables each family holds, from its definition in the review's experiments."""
TRAINED_INPUT = {
    'trained': {'proj.weight', 'proj.bias', 'small.weight', 'rows_table'},
    'factored': {'proj.weight', 'proj.bias', 'small.weight', 'norm.weight', 'norm.bias'},
    'static-norm': {'proj.weight', 'proj.bias', 'norm.weight', 'norm.bias'},
    'normperm': {'proj.weight', 'proj.bias', 'small.weight'},
    'static-normperm': {'proj.weight', 'proj.bias'},
    'tied': {'embedding.weight'},
}
"""The trained parameters of the new input layers: E trainable in `trained`, no static rows in `factored`."""


@pytest.mark.usefixtures('registered')
@pytest.mark.parametrize('size', ['S0', 'S2'])
# The start families (INIT_FAMILIES) need StaticLM's static input: tests/test_init_transplant.py counts them;
# static-normperm is built under STATIC_INPUT_RECIPE.
@pytest.mark.parametrize('family', sorted(set(FAMILIES) - set(INIT_FAMILIES)))
def test_a_familys_count_and_frozen_tables_are_those_of_the_model_its_flags_build(family: str, size: str) -> None:
    model = _grid_model(family, size, STATIC_INPUT_RECIPE if family == 'static-normperm' else DEFAULT_RECIPE)

    trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert FAMILIES[family].trainable(SIZE[size]) == trained
    assert {name for name, _ in model.named_buffers() if name.endswith('static_table')} == FROZEN[family]
    if family in TRAINED_INPUT:
        assert {n for n, p in model.model.input_embedding.named_parameters() if p.requires_grad} == TRAINED_INPUT[
            family
        ]


@pytest.mark.usefixtures('registered')
def test_the_controls_differ_from_static_lm_by_their_definitions() -> None:
    s2, static = SIZE['S2'], FAMILIES['static'].trainable(SIZE['S2'])
    # E1 trains the 256-d static rows on top of StaticLM; E2a drops them and the projection's 256 inputs, and adds
    # the norm's gain and bias; E2b is the twin without its output matrix; E3 trains what StaticLM trains.
    assert FAMILIES['trained'].trainable(s2) - static == VOCAB * 256
    assert static - FAMILIES['factored'].trainable(s2) == 256 * 256 - 2 * 256
    assert FAMILIES['twin'].trainable(s2) - FAMILIES['tied'].trainable(s2) == VOCAB * 256
    assert FAMILIES['normperm'].trainable(s2) == static
    assert FAMILIES['static-normperm'].trainable(s2) == FAMILIES['static-frozen'].trainable(s2)


def test_static_normperm_is_the_static_input_recipes_static_lm_but_for_the_table_it_reads() -> None:
    grid = column_grid('0.706', FIT, recipe=STATIC_INPUT_RECIPE, families=['static', 'static-normperm'])
    runs = {tuple(run.name.split('_')[4:6]): shlex.split(run.flags) for run in expand(grid)}

    for size in ('S0', 'S2', 'S7'):
        static, normperm = runs[('static', size)], runs[('static-normperm', size)]
        revision = static.index('--static_model_revision')
        # The recipe's StaticLM reads potion-base-8M at its revision; the control reads the permuted copy of it.
        assert static[:revision] + static[revision + 2 :] == [
            flag for flag in normperm if flag not in ('--static_model_name_or_path', NORMPERM_TABLE)
        ]
        assert _flag(normperm, 'static_model_name_or_path') == NORMPERM_TABLE
        assert _flag(normperm, 'config_overrides') == 'input_embedding=static,output_embedding=learned'


@pytest.mark.parametrize('static_input', ['static_small', 'static_norm'])
def test_static_normperm_is_refused_beside_another_input_of_static_lm(static_input: str) -> None:
    recipe = Recipe(static_input=static_input)
    with pytest.raises(ValueError, match='--static_input static'):
        column_grid('0.706', FIT, recipe=recipe, families=['static-normperm'])
    with pytest.raises(ValueError, match='--static_input static'):
        canary_grid(['static-normperm'], recipe=recipe)


def test_static_normperm_is_refused_beside_another_input_rate_of_static_lm() -> None:
    recipe = Recipe(static_input='static', static_input_lr=4)
    with pytest.raises(ValueError, match='another input rate'):
        column_grid('0.706', FIT, recipe=recipe, families=['static', 'static-normperm'])


def _tiny(input_embedding: str, output_embedding: str = 'learned', text_type: str = 'llama') -> StaticLMForCausalLM:
    torch.manual_seed(0)
    text: dict[str, Any] = {
        'model_type': text_type,
        'hidden_size': 16,
        'num_hidden_layers': 2,
        'num_attention_heads': 2,
        'num_key_value_heads': 2,
        'intermediate_size': 32,
        'max_position_embeddings': 32,
        'vocab_size': 1,
        'bos_token_id': None,
        'eos_token_id': None,
        'pad_token_id': None,
    }
    if text_type.startswith('lfm2'):
        text |= {'layer_types': ['conv', 'full_attention'], 'conv_L_cache': 3, 'block_auto_adjust_ff_dim': False}
    else:
        text['attention_dropout'] = 0.0
    config = StaticLMConfig(
        vocab_size=40,
        embedding_size=8,
        input_embedding=input_embedding,
        output_embedding=output_embedding,
        text_config=text,
    )
    return StaticLMForCausalLM(config, torch.randn(40, 8)).eval()


@pytest.mark.usefixtures('registered')
@pytest.mark.parametrize(
    ('input_embedding', 'output_embedding', 'text_type'),
    [
        ('static_small_trained', 'learned', 'llama'),
        ('small_only_norm', 'learned', 'llama'),
        ('static_norm', 'learned', 'llama'),
        ('learned', 'tied', 'lfm2'),
        ('static_small', 'learned', 'lfm2_norope'),
        ('static_small', 'learned', 'lfm2_sinusoidal'),
        ('static_small', 'learned', 'llama_norope'),
    ],
)
def test_a_trained_control_reloads_from_its_directory(
    tmp_path: Path, input_embedding: str, output_embedding: str, text_type: str
) -> None:
    model = _tiny(input_embedding, output_embedding, text_type).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)
    x = torch.randint(0, 40, (2, 12))
    for _ in range(2):
        optimizer.zero_grad()
        model(x, labels=x).loss.backward()
        optimizer.step()
    model.eval().save_pretrained(tmp_path)

    loaded = StaticLMForCausalLM.from_pretrained(tmp_path).eval()

    assert type(loaded.model.text_model) is type(model.model.text_model)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x).logits, model(x).logits, rtol=0, atol=0)


@pytest.mark.usefixtures('registered')
def test_trained_rows_start_from_the_table_and_move_while_the_table_is_not_held() -> None:
    table = torch.randn(40, 8)
    torch.manual_seed(0)
    config = _tiny('static_small_trained').config
    assert isinstance(config, StaticLMConfig)
    model = StaticLMForCausalLM(config, table).train()
    rows = model.model.input_embedding.rows_table
    assert rows is not None and torch.equal(rows, table) and model.static_table is None
    x = torch.randint(0, 40, (2, 12))
    model(x, labels=x).loss.backward()
    assert rows.grad is not None and rows.grad.abs().sum() > 0


@pytest.mark.usefixtures('registered')
@pytest.mark.parametrize('name', ['small_only_norm', 'static_norm'])
def test_the_norm_after_the_projection_gives_inputs_at_its_gain(name: str) -> None:
    model = _tiny(name)
    embedding = model.model.input_embedding
    with torch.no_grad():
        # Projected inputs whose variance is far above the norm's epsilon.
        embedding.get_parameter('proj.weight').mul_(100)
        inputs = embedding(torch.arange(40)[None], model.model.input_table)
    # A LayerNorm with gain 0.02 and bias 0: every input has mean 0 and RMS 0.02 over the model width.
    torch.testing.assert_close(inputs.mean(-1), torch.zeros(1, 40), atol=1e-6, rtol=0)
    torch.testing.assert_close(inputs.pow(2).mean(-1).sqrt(), torch.full((1, 40), INPUT_NORM_GAIN), rtol=1e-3, atol=0)


def test_the_stratified_permutation_moves_rows_only_within_their_stratum() -> None:
    lengths = np.random.default_rng(1).lognormal(size=1003)
    permutation = stratified_permutation(lengths, 20, seed=0)

    assert sorted(permutation) == list(range(1003))  # every row read by exactly one token
    stratum = np.empty(1003, dtype=int)
    for index, tokens in enumerate(strata(lengths, 20)):
        stratum[tokens] = index
    assert (stratum[permutation] == stratum).all()
    assert sorted(np.bincount(stratum)) == [50] * 17 + [51] * 3  # 20 strata of equal token count
    # Shorter rows come first: each stratum's longest row is shorter than the next one's shortest.
    order = [lengths[stratum == i] for i in range(20)]
    assert all(a.max() < b.min() for a, b in itertools.pairwise(order))
    assert (permutation != np.arange(1003)).mean() > 0.9  # the rows do move
    assert (stratified_permutation(lengths, 20, seed=0) == permutation).all()
    assert (stratified_permutation(lengths, 20, seed=1) != permutation).any()


def test_the_written_table_is_a_static_model_of_the_permuted_rows(tmp_path: Path) -> None:
    source = tmp_path / 'potion'
    source.mkdir()
    rows = np.random.default_rng(0).standard_normal((40, 8)).astype(np.float32)
    save_file({'embeddings': rows}, str(source / 'model.safetensors'))
    save_tokenizer(source, 40)

    permutation = write(str(source), None, 4, 0, tmp_path / 'table')

    table = read_static_table(source / 'model.safetensors')
    written = load_file(str(tmp_path / 'table' / 'model.safetensors'))['embeddings']
    assert written.shape == rows.shape  # token and row counts unchanged
    np.testing.assert_array_equal(written, table.numpy()[permutation])
    model = StaticLMForCausalLM.from_model2vec(
        str(tmp_path / 'table'), input_embedding='static_small', text_config=SMALL_GPT2
    )
    assert model.static_table is not None
    # The model holds the permuted table (scaled to median length 1 again, which the permutation keeps).
    torch.testing.assert_close(model.static_table, read_static_table(tmp_path / 'table' / 'model.safetensors'))
    torch.testing.assert_close(model.static_table, table[torch.from_numpy(permutation)])


def _static_lm_run(train_config: dict[str, Any], **training: Any) -> dict[str, Any]:
    for key in ('custom_lr_scheduler', 'decay_all_parameters'):
        train_config.pop(key)
    return train_config | {
        'model_type': 'static_lm',
        'config_overrides': 'input_embedding=learned,output_embedding=learned',
        'text_config_overrides': small_gpt2_overrides(n_embd=32, n_positions=8),
        **training,
    }


def test_the_input_layers_rate_reaches_the_optimizer_and_the_schedule(
    train_config: dict[str, Any], parse: Parse
) -> None:
    trainer = build_trainer(parse(_static_lm_run(train_config, input_lr_multiplier=4.0)))
    trainer.create_optimizer_and_scheduler(num_training_steps=40)
    assert trainer.optimizer is not None and trainer.lr_scheduler is not None
    assert trainer.model is not None
    names = {id(p): name for name, p in trainer.model.named_parameters()}

    # The peak rates; the schedule starts each group at 0 in the warmup.
    rates = {names[id(p)]: group['initial_lr'] for group in trainer.optimizer.param_groups for p in group['params']}
    assert len(rates) == len(names)  # every parameter in one group
    inputs = {name for name in rates if name.startswith('model.input_embedding.')}
    assert inputs == {'model.input_embedding.embedding.weight'}
    assert [rates[name] for name in inputs] == [pytest.approx(4 * 3e-3)]
    assert all(rates[name] == pytest.approx(3e-3) for name in rates if name not in inputs)
    for _ in range(10):
        trainer.lr_scheduler.step()
    by_group = [group['lr'] for group in trainer.optimizer.param_groups]
    assert max(by_group) == pytest.approx(4 * min(by_group))  # the schedule scales both alike


def test_the_input_layers_rate_is_refused_with_muon(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ValueError, match='not with use_muon'):
        parse(_static_lm_run(train_config, input_lr_multiplier=4.0, use_muon=True))


def _named_groups(trainer: StaticLMTrainer, optimizer: torch.optim.Optimizer) -> list[dict[str, Any]]:
    assert trainer.model is not None
    names = {id(p): name for name, p in trainer.model.named_parameters()}
    return [{**g, 'params': [names[id(p)] for p in g['params']]} for g in optimizer.param_groups]


def _optimizer_before_the_library_took_the_flag(trainer: StaticLMTrainer, multiplier: float) -> torch.optim.Optimizer:
    """The optimizer `input_lr_multiplier` gave before `learning_rate_multipliers` existed: the algorithm of
    `ResearchTrainer._create_model_optimizer` at caa6678, frozen here as the reference."""
    assert trainer.model is not None
    names = {id(p): name for name, p in trainer.model.named_parameters()}
    optimizer = StaticLMTrainer.create_optimizer(trainer)
    for group in list(optimizer.param_groups):
        inputs = [p for p in group['params'] if names[id(p)].startswith('model.input_embedding.')]
        if not inputs:
            continue
        group['params'] = [p for p in group['params'] if not names[id(p)].startswith('model.input_embedding.')]
        optimizer.add_param_group({**group, 'params': inputs, 'lr': group['lr'] * multiplier})
    optimizer.param_groups[:] = [group for group in optimizer.param_groups if group['params']]
    return optimizer


@pytest.mark.parametrize('decay_all', [False, True])
@pytest.mark.parametrize('multiplier', [4.0, 16.0])
@pytest.mark.parametrize(
    'layers',
    [
        'input_embedding=static_small,output_embedding=learned',
        'input_embedding=learned,output_embedding=learned',
        'input_embedding=learned,output_embedding=tied',
        'input_embedding=static_small_trained,output_embedding=learned',
        'input_embedding=small_only_norm,output_embedding=learned',
    ],
)
def test_the_input_layers_rate_gives_the_optimizer_it_always_gave(
    train_config: dict[str, Any], parse: Parse, registered: None, layers: str, multiplier: float, decay_all: bool
) -> None:
    run = _static_lm_run(train_config, config_overrides=layers, weight_decay=0.1, decay_all_parameters=decay_all)
    trainer = build_trainer(parse(run | {'input_lr_multiplier': multiplier}))
    assert trainer.args.learning_rate_multipliers == {'input': multiplier}
    reference = build_trainer(parse(run))
    expected = _named_groups(reference, _optimizer_before_the_library_took_the_flag(reference, multiplier))
    # Parameters, their order, rates, decay and every other setting of every group, in the same group order.
    assert _named_groups(trainer, trainer.create_optimizer()) == expected
    assert sorted({g['lr'] for g in expected}) == [3e-3, 3e-3 * multiplier]  # the split did happen


def test_the_input_layers_rate_and_learning_rate_multipliers_are_not_both_set(
    train_config: dict[str, Any], parse: Parse
) -> None:
    with pytest.raises(ValueError, match='not both'):
        parse(_static_lm_run(train_config, input_lr_multiplier=4.0, learning_rate_multipliers={'input': 2.0}))


def _first_batch_and_weights(
    train_config: dict[str, Any], parse: Parse, seed: int, data_seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    trainer = build_trainer(parse(_static_lm_run(dict(train_config), seed=seed, data_seed=data_seed)))
    batch = next(iter(trainer.get_train_dataloader()))['input_ids']
    weights = dict(trainer.model.named_parameters()) if trainer.model is not None else {}
    return batch, weights['model.input_embedding.embedding.weight'].detach().clone()


def test_the_data_order_seed_and_the_initialisation_seed_act_independently(
    train_config: dict[str, Any], parse: Parse
) -> None:
    batch, weights = _first_batch_and_weights(train_config, parse, seed=0, data_seed=0)
    other_order, same_init = _first_batch_and_weights(train_config, parse, seed=0, data_seed=1)
    same_order, other_init = _first_batch_and_weights(train_config, parse, seed=1, data_seed=0)

    assert not torch.equal(other_order, batch) and torch.equal(same_init, weights)
    assert torch.equal(same_order, batch) and not torch.equal(other_init, weights)


def test_a_familys_flags_name_its_layers_and_tables() -> None:
    families = [f for f in FAMILIES if f not in INIT_FAMILIES and f != 'static-normperm']
    grid = column_grid('0.706', FIT, families=families, sizes=[SIZE['S0']])
    runs = {run.name.split('_')[4]: run.flags for run in expand(grid)}
    assert '--config_overrides input_embedding=static_small_trained,output_embedding=learned ' in runs['trained']
    assert '--config_overrides input_embedding=learned,output_embedding=tied ' in runs['tied']
    assert '--static_model_name_or_path data/static_tables/potion-base-8M-normperm20-s0 ' in runs['normperm']
    assert '--output_static_model_name_or_path minishlab/potion-base-2M' in runs['out-unit2m']
    assert 'output_static_unit=true' in runs['out-unit2m']
    assert '--config_name code/research/config/model/lfm2/lm_lfm2_norope_S0.json ' in runs['lfm2-nope']
    assert '--config_name code/research/config/model/lm_llama_norope.json ' in runs['llama-nope']
    assert 'intermediate_size=341' in runs['llama-nope']  # the Llama body's overrides at S0
    assert '--text_config_overrides' not in runs['lfm2-sinus']
    recipe = Recipe(model_config='code-x/research/config/model/lfm2/lm_lfm2_{size}.json')
    flags = next(
        run.flags
        for run in expand(column_grid('0.706', FIT | {'recipe_tag': recipe.tag}, recipe=recipe, families=['llama']))
    )
    assert '--config_name code-x/research/config/model/lm_llama.json ' in flags  # the recipe's checkout
    train_config = column_grid('0.706', FIT | {'recipe_tag': recipe.tag}, recipe=recipe)['train_config']
    assert train_config == 'code-x/research/config/grid/base.yaml'


@pytest.mark.usefixtures('registered')
@pytest.mark.parametrize('text_type', ['lfm2_sinusoidal', 'lfm2_norope'])
def test_the_export_counts_what_a_position_variant_trains(tmp_path: Path, text_type: str) -> None:
    model = _tiny('static_small', text_type=text_type)
    model.save_pretrained(tmp_path)

    counts = parameters_by_part(tmp_path / 'model.safetensors')

    assert counts['params_trainable'] == model.num_parameters(only_trainable=True)
    assert counts['params_frozen'] == 40 * 8  # the static table alone, not the sinusoids


def test_the_export_names_a_runs_family_and_its_note() -> None:
    for name, family in (
        ('p1_d0.706_r78fb0b_factored_S2_s0', 'factored'),
        ('p1lr_d0.353_r78fb0b_lfm2-nope_S0_x1_s0', 'lfm2-nope'),
    ):
        match = RUN_FAMILY.search(name)
        assert match is not None and match['family'] == family
    assert '0.51% at S2' in FAMILIES['factored'].note
    s2 = SIZE['S2']
    assert FAMILIES['static'].trainable(s2) - FAMILIES['factored'].trainable(s2) == 254 * 256


def test_a_data_seed_equal_to_the_seed_keeps_the_order_the_seed_gave(
    train_config: dict[str, Any], parse: Parse
) -> None:
    for seed in (0, 1):
        stated, _ = _first_batch_and_weights(train_config, parse, seed=seed, data_seed=seed)
        trainer = build_trainer(parse(_static_lm_run(dict(train_config), seed=seed)))
        assert torch.equal(next(iter(trainer.get_train_dataloader()))['input_ids'], stated)
