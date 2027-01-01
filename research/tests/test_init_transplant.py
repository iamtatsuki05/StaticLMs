"""Paper 1's added experiments: the static table as the start of a trained table (and its Gaussian control), and the
input map and first body layer taken from a donor run, frozen or trained; and the grid families that write them at
StaticLM's settings."""

import copy
import json
import shlex
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.numpy import save_file
from transformers import AutoConfig

from staticlms import StaticLMConfig, StaticLMForCausalLM
from staticlms_research.export import RUN_FAMILY
from staticlms_research.scaling import (
    ABLATION_FAMILIES,
    INIT_FAMILIES,
    SIZE,
    TABLES,
    Recipe,
    column_grid,
)
from staticlms_research.sweep import expand
from staticlms_research.train import IDENTITY, build_trainer, run_identity, train
from staticlms_research.training_args import ResearchTrainingArguments
from staticlms_research.transplant import transplant_first_layer
from tests.cli.conftest import Parse
from tests.models.static_lm.test_modeling_static_lm import H, V, gpt2

ROOT = Path(__file__).resolve().parents[2]
LAYER0 = ('model.input_embedding.', 'model.text_model.layers.0.')
RECIPE = Recipe(body='rwkv7', schedule='cosine:0.1', context=2048, static_input='static')
FIT = {law: {'slope': -0.36, 'intercept': -1.0} for law in ('static', 'twin')}


@pytest.fixture
def rwkv_config(train_config: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """`train_config` for a tiny StaticLM with the `static` input and an RWKV-7 body of three layers."""
    for key in ('custom_lr_scheduler', 'decay_all_parameters', 'config_overrides'):
        train_config.pop(key)
    text = {
        'model_type': 'mixer_body',
        'mixers': ['rwkv7'] * 3,
        'hidden_size': 32,
        'head_dim': 16,
        'intermediate_size': 24,
        'ffn': 'rwkv',
        'lora_rank': 4,
    }
    config = tmp_path / 'rwkv7.json'
    config.write_text(json.dumps({'model_type': 'static_lm', 'input_embedding': 'static', 'text_config': text}))
    train_config.update(model_type='static_lm', config_name=str(config), block_size=16, max_steps=4)
    return train_config


def _model(config: dict[str, Any], parse: Parse, *flags: str) -> StaticLMForCausalLM:
    model = build_trainer(parse(config, *flags)).model
    assert isinstance(model, StaticLMForCausalLM)
    return model


def _save_donor(config: dict[str, Any], parse: Parse, directory: Path, *flags: str) -> StaticLMForCausalLM:
    """A model of seed 1 (other weights than the receivers' seed 0) saved in `directory` with its run's record."""
    arguments = parse(config, '--seed', '1', *flags)
    donor = build_trainer(arguments).model
    assert isinstance(donor, StaticLMForCausalLM)
    donor.save_pretrained(directory)
    (directory / IDENTITY).write_text(json.dumps(run_identity(arguments)))
    return donor


def _logits(model: StaticLMForCausalLM) -> torch.Tensor:
    with torch.no_grad():
        return model.eval()(torch.arange(4, 20).view(1, 16)).logits


def test_static_init_is_the_static_input_with_its_table_trained(rwkv_config: dict[str, Any], parse: Parse) -> None:
    frozen = _model(rwkv_config, parse)
    trained = _model(rwkv_config, parse, '--config_overrides', 'input_embedding=static_init')

    rows = trained.model.input_embedding.get_parameter('rows_table')
    assert rows.requires_grad
    assert frozen.model.static_table is not None and torch.equal(rows, frozen.model.static_table)
    # The same initial values for everything else: the copy of the table draws no random numbers.
    others = {name: p for name, p in trained.named_parameters() if not name.endswith('rows_table')}
    assert others.keys() == dict(frozen.named_parameters()).keys()
    assert all(torch.equal(p, dict(frozen.named_parameters())[name]) for name, p in others.items())
    assert torch.equal(_logits(frozen), _logits(trained))
    added = sum(p.numel() for p in trained.parameters()) - sum(p.numel() for p in frozen.parameters())
    assert added == rows.numel() == 40 * 8


def test_the_random_control_differs_from_static_init_in_the_table_alone(
    rwkv_config: dict[str, Any], parse: Parse
) -> None:
    flags = ('--config_overrides', 'input_embedding=static_init')
    table = _model(rwkv_config, parse, *flags).state_dict()
    random = _model(rwkv_config, parse, *flags, '--static_table_random_seed', '0').state_dict()

    assert table.keys() == random.keys()
    assert [name for name in table if not torch.equal(table[name], random[name])] == [
        'model.input_embedding.rows_table'
    ]
    rows = random['model.input_embedding.rows_table']
    # Gaussian rows scaled as the static table is: median row length 1.
    assert rows.norm(dim=1).median().item() == pytest.approx(1.0)


def test_the_receiver_takes_the_donors_map_and_first_layer_and_starts_the_rest_afresh(
    rwkv_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    donor = _save_donor(rwkv_config, parse, tmp_path / 'donor').state_dict()
    fresh = _model(rwkv_config, parse).state_dict()

    receiver = _model(rwkv_config, parse, '--transplant_from', str(tmp_path / 'donor')).state_dict()

    taken = [name for name in receiver if name.startswith(LAYER0)]
    assert taken and all(torch.equal(receiver[name], donor[name]) for name in taken)
    assert any(not torch.equal(donor[name], fresh[name]) for name in taken)
    assert all(torch.equal(receiver[name], fresh[name]) for name in receiver if name not in taken)


def test_direct_input_transplant_requires_the_same_table_and_freezes_only_the_first_layer(tmp_path: Path) -> None:
    config = StaticLMConfig(vocab_size=V, embedding_size=H, input_embedding='static_direct', text_config=gpt2())
    table = torch.randn(V, H)
    donor = StaticLMForCausalLM(config, table)
    donor.save_pretrained(tmp_path)
    receiver = StaticLMForCausalLM(config, table.clone())
    taken = transplant_first_layer(receiver, str(tmp_path), freeze=True)
    assert taken and all(name.startswith('model.text_model.h.0.') for name in taken)
    for name, param in receiver.named_parameters():
        assert param.requires_grad == (name not in taken)
        if name in taken:
            assert torch.equal(param, donor.get_parameter(name))
    with pytest.raises(ValueError, match='another static table'):
        transplant_first_layer(StaticLMForCausalLM(config, table + 1), str(tmp_path), freeze=False)


def test_a_frozen_transplant_gets_no_gradient_and_is_not_in_the_optimizer(
    rwkv_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    _save_donor(rwkv_config, parse, tmp_path / 'donor')
    trainer = build_trainer(
        parse(rwkv_config, '--transplant_from', str(tmp_path / 'donor'), '--freeze_transplant', 'true')
    )
    model = trainer.model
    assert isinstance(model, StaticLMForCausalLM)
    frozen = {name: p for name, p in model.named_parameters() if name.startswith(LAYER0)}
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    in_optimizer = {id(p) for group in trainer.create_optimizer().param_groups for p in group['params']}

    trainer.train()

    assert frozen and not any(p.requires_grad for p in frozen.values())
    assert not in_optimizer & {id(p) for p in frozen.values()}
    assert all(p.grad is None and torch.equal(p, before[name]) for name, p in frozen.items())
    moved = [name for name, p in model.named_parameters() if not torch.equal(p, before[name])]
    assert moved and all(not name.startswith(LAYER0) for name in moved)


def test_a_frozen_receiver_saves_and_loads_to_the_same_logits(
    rwkv_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    _save_donor(rwkv_config, parse, tmp_path / 'donor')
    trainer = build_trainer(
        parse(rwkv_config, '--transplant_from', str(tmp_path / 'donor'), '--freeze_transplant', 'true')
    )
    trainer.train()
    model = trainer.model
    assert isinstance(model, StaticLMForCausalLM)
    model.save_pretrained(tmp_path / 'saved')

    assert torch.equal(_logits(model), _logits(StaticLMForCausalLM.from_pretrained(tmp_path / 'saved')))


def test_a_donor_of_another_table_or_shape_is_refused(
    rwkv_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    other_table = tmp_path / 'other_static'
    other_table.mkdir()
    static_model = Path(rwkv_config['static_model_name_or_path'])
    for file in static_model.iterdir():
        (other_table / file.name).write_bytes(file.read_bytes())
    rows = torch.randn(40, 8, generator=torch.Generator().manual_seed(5)).numpy()
    save_file({'embeddings': rows}, other_table / 'model.safetensors')
    _save_donor(rwkv_config, parse, tmp_path / 'table', '--static_model_name_or_path', str(other_table))
    _save_donor(rwkv_config, parse, tmp_path / 'wide', '--text_config_overrides', 'hidden_size=48')
    _save_donor(rwkv_config, parse, tmp_path / 'unit', '--config_overrides', 'input_embedding=static_unit')
    _save_donor(rwkv_config, parse, tmp_path / 'config', '--text_config_overrides', 'conv_kernel=5')
    # Written by training, which records the tokenizer's token ids in the body config.
    trained = train(
        parse(
            rwkv_config,
            '--seed',
            '1',
            '--output_dir',
            str(tmp_path / 'kernel'),
            '--max_steps',
            '1',
            '--text_config_overrides',
            'rwkv7_kernel=fla',
        )
    )

    with pytest.raises(ValueError, match='reads another static table'):
        _model(rwkv_config, parse, '--transplant_from', str(tmp_path / 'table'))
    with pytest.raises(ValueError, match='not a model of the same shape'):
        _model(rwkv_config, parse, '--transplant_from', str(tmp_path / 'wide'))
    with pytest.raises(ValueError, match='has the input static_unit, not static'):
        _model(rwkv_config, parse, '--transplant_from', str(tmp_path / 'unit'))
    with pytest.raises(ValueError, match="another body config: \\['conv_kernel'\\]"):
        _model(rwkv_config, parse, '--transplant_from', str(tmp_path / 'config'))
    # The same layer computed by another kernel is the same layer.
    assert StaticLMForCausalLM.from_pretrained(trained).config.text_config.pad_token_id is not None
    _model(rwkv_config, parse, '--transplant_from', str(trained))


def test_transplant_arguments_are_checked() -> None:
    with pytest.raises(
        ValueError, match='freeze_transplant and transplant_layer_only apply only with transplant_from'
    ):
        ResearchTrainingArguments(output_dir='out', freeze_transplant=True)
    with pytest.raises(ValueError, match='transplant_layer_only apply only with transplant_from'):
        ResearchTrainingArguments(output_dir='out', transplant_layer_only=True)
    with pytest.raises(ValueError, match='init_from .* or transplant_from'):
        ResearchTrainingArguments(output_dir='out', transplant_from='a', init_from='b')


def _values(flags: str) -> dict[str, str]:
    """Each flag of a run's flags with the words after it, up to the next flag."""
    values: dict[str, list[str]] = {}
    for word in shlex.split(flags):
        if word.startswith('--'):
            current = values[word[2:]] = []
        else:
            current.append(word)
    return {name: ' '.join(words) for name, words in values.items()}


def _grid(
    families: list[str], sizes: tuple[str, ...] = ('S0', 'S2', 'S7'), table: str = '8m', **options: Any
) -> dict[str, Any]:
    """A 1.41B column of the RWKV-7 recipe on `table` with `families` at `sizes`."""
    chosen = [SIZE[name] for name in sizes]
    return column_grid('1.41', FIT, recipe=replace(RECIPE, table=table), families=families, sizes=chosen, **options)


def _runs(
    families: list[str], sizes: tuple[str, ...] = ('S0', 'S2', 'S7'), table: str = '8m', **options: Any
) -> dict[str, dict[str, str]]:
    """The flags of the runs of `_grid`, by family and size."""
    runs: dict[str, dict[str, str]] = {}
    for run in expand(_grid(families, sizes, table, **options)):
        match = RUN_FAMILY.search(run.name)
        assert match is not None
        size = run.name.split(f'_{match["family"]}_')[1].split('_')[0]
        runs.setdefault(match['family'], {})[size] = run.flags
    return runs


SIZES_AND_TABLES = [('S0', '8m'), ('S2', '8m'), ('S7', '8m'), ('S2', '2m'), ('S2', '32m-cut'), ('S2', '32m')]
"""Every size of the RWKV-7 recipe on the default table, and every other table at one size."""


@pytest.mark.parametrize(('size', 'table'), SIZES_AND_TABLES)
def test_the_init_families_are_staticlms_with_another_start(size: str, table: str) -> None:
    # They follow the recipe's table as StaticLM does: its model, revision, tokenizer and token directories.
    runs = _runs(['static', 'init-table', 'init-random'], (size,), table)
    runs |= _runs(['transplant-frozen', 'transplant-trained'], (size,), table, donor='outputs/p1_d5.65_S2')
    runs |= _runs(['foreign-frozen', 'foreign-trained'], (size,), table, donor='outputs/p1_d5.65_twin_S2')
    static = _values(runs['static'][size])
    expected = {
        'init-table': {'config_overrides': 'input_embedding=static_init,output_embedding=learned'},
        'init-random': {
            'config_overrides': 'input_embedding=static_init,output_embedding=learned',
            'static_table_random_seed': '0',
        },
        'transplant-frozen': {'transplant_from': 'outputs/p1_d5.65_S2', 'freeze_transplant': 'true'},
        'transplant-trained': {'transplant_from': 'outputs/p1_d5.65_S2'},
        'foreign-frozen': {
            'transplant_from': 'outputs/p1_d5.65_twin_S2',
            'transplant_layer_only': 'true',
            'freeze_transplant': 'true',
        },
        'foreign-trained': {'transplant_from': 'outputs/p1_d5.65_twin_S2', 'transplant_layer_only': 'true'},
    }
    for family, changed in expected.items():
        values = _values(runs[family][size])
        # Every other flag, the rate and the warmup among them, is StaticLM's.
        assert {key: value for key, value in values.items() if static.get(key) != value} == changed, family
        assert static.keys() - values.keys() == set()


def test_a_donor_names_its_runs_and_a_grid_without_one_keeps_the_main_names() -> None:
    main = {run.name for run in expand(_grid(['static']))}
    plain = {run.name for run in expand(_grid(['static', 'init-table', 'init-random']))}
    one, other = ({run.name for run in expand(_grid(['transplant-frozen'], ('S2',), donor=d))} for d in ('a', 'b'))

    assert main <= plain and not one & other and not one & main


def test_the_start_families_need_a_donor_inside_the_run_root_and_the_static_input() -> None:
    with pytest.raises(ValueError, match='start from a donor run'):
        _runs(['transplant-frozen'])
    with pytest.raises(ValueError, match='inside the run root'):
        _runs(['transplant-frozen'], ('S2',), donor='/abs/outputs/p1')
    with pytest.raises(ValueError, match=r"takes only families that start from one .*\['static'\]"):
        _runs(['static', 'transplant-frozen'], ('S2',), donor='outputs/p1')
    with pytest.raises(ValueError, match='a donor run has one size'):
        _runs(['transplant-frozen'], donor='outputs/p1')
    with pytest.raises(ValueError, match='one word without braces'):
        _runs(['transplant-frozen'], ('S2',), donor='outputs/p1 {x}')
    with pytest.raises(ValueError, match='--static_input static'):
        column_grid('1.41', FIT, recipe=Recipe(body='rwkv7', context=2048), families=['init-table'])


def test_the_init_families_stay_out_of_the_ablation_table() -> None:
    assert not set(INIT_FAMILIES) & set(ABLATION_FAMILIES)


@pytest.mark.parametrize(
    ('size', 'table'), [('S0', '8m'), ('S2', '8m'), ('S2', '2m'), ('S2', '32m-cut'), ('S2', '32m')]
)
def test_a_start_familys_count_is_that_of_the_model_its_flags_build(size: str, table: str) -> None:
    # Built from the flags alone: the frozen receiver trains fewer than this (its family's note says so).
    runs = _runs(['init-table', 'init-random'], (size,), table)
    runs |= _runs(['transplant-frozen', 'transplant-trained'], (size,), table, donor='outputs/p1_d5.65_S2')
    runs |= _runs(['foreign-frozen', 'foreign-trained'], (size,), table, donor='outputs/p1_d5.65_twin_S2')
    rows = TABLES[table]
    for family in INIT_FAMILIES:
        values = _values(runs[family][size])
        config = AutoConfig.from_pretrained(ROOT / values['config_name'].removeprefix('code/'))
        config.update_from_string(values['config_overrides'])
        config.get_text_config().update_from_string(values['text_config_overrides'])
        config.vocab_size, config.embedding_size = rows.vocab, rows.width  # as reading the table sets them
        with torch.device('meta'):
            model = StaticLMForCausalLM(config, torch.zeros(rows.vocab, rows.width))
        trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert replace(RECIPE, table=table).families[family].trainable(SIZE[size], 'rwkv7') == trained, family


def test_the_trained_table_and_the_donor_check_read_the_chosen_table(
    rwkv_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    narrow = tmp_path / 'narrow_static'
    narrow.mkdir()
    for file in Path(rwkv_config['static_model_name_or_path']).iterdir():
        (narrow / file.name).write_bytes(file.read_bytes())
    rows = torch.randn(40, 4, generator=torch.Generator().manual_seed(7)).numpy()
    save_file({'embeddings': rows}, narrow / 'model.safetensors')
    on_narrow = ('--static_model_name_or_path', str(narrow))
    init = ('--config_overrides', 'input_embedding=static_init')

    frozen = _model(rwkv_config, parse, *on_narrow)
    trained = _model(rwkv_config, parse, *on_narrow, *init)
    random = _model(rwkv_config, parse, *on_narrow, *init, '--static_table_random_seed', '0')

    table = frozen.model.static_table
    assert table is not None and table.shape == (40, 4)
    assert torch.equal(trained.model.input_embedding.get_parameter('rows_table'), table)
    random_rows = random.model.input_embedding.get_parameter('rows_table')
    assert random_rows.shape == (40, 4) and not torch.equal(random_rows, table)
    _save_donor(rwkv_config, parse, tmp_path / 'narrow_donor', *on_narrow)
    receiver = _model(rwkv_config, parse, *on_narrow, '--transplant_from', str(tmp_path / 'narrow_donor'))
    assert receiver.model.input_embedding.get_parameter('proj.weight').shape == (32, 4)
    _save_donor(rwkv_config, parse, tmp_path / 'default_donor')
    with pytest.raises(ValueError, match='not a model of the same shape'):
        _model(rwkv_config, parse, *on_narrow, '--transplant_from', str(tmp_path / 'default_donor'))


def test_a_foreign_donor_gives_its_first_layer_alone_and_the_map_starts_afresh(
    rwkv_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    learned = ('--config_overrides', 'input_embedding=learned')
    donor = _save_donor(rwkv_config, parse, tmp_path / 'twin', *learned).state_dict()
    fresh = _model(rwkv_config, parse).state_dict()
    foreign = ('--transplant_from', str(tmp_path / 'twin'), '--transplant_layer_only', 'true')

    with pytest.raises(ValueError, match='not a model of the same shape'):
        _model(rwkv_config, parse, '--transplant_from', str(tmp_path / 'twin'))
    _save_donor(rwkv_config, parse, tmp_path / 'static')
    with pytest.raises(ValueError, match="has this run's input static: take it without layer_only"):
        _model(rwkv_config, parse, '--transplant_from', str(tmp_path / 'static'), '--transplant_layer_only', 'true')
    trainer = build_trainer(parse(rwkv_config, *foreign, '--freeze_transplant', 'true'))
    receiver = trainer.model
    assert isinstance(receiver, StaticLMForCausalLM)
    state = receiver.state_dict()

    layer = [name for name in state if name.startswith('model.text_model.layers.0.')]
    assert layer and all(torch.equal(state[name], donor[name]) for name in layer)
    assert all(torch.equal(state[name], fresh[name]) for name in state if name not in layer)
    trained = {name for name, p in receiver.named_parameters() if p.requires_grad}
    assert not trained & set(layer)
    assert {'model.input_embedding.proj.weight', 'model.input_embedding.proj.bias'} <= trained
    in_optimizer = {id(p) for group in trainer.create_optimizer().param_groups for p in group['params']}
    assert id(receiver.model.input_embedding.get_parameter('proj.weight')) in in_optimizer


def test_a_foreign_donor_must_have_the_same_body(rwkv_config: dict[str, Any], parse: Parse, tmp_path: Path) -> None:
    learned = ('--config_overrides', 'input_embedding=learned')
    _save_donor(rwkv_config, parse, tmp_path / 'wide', *learned, '--text_config_overrides', 'hidden_size=48')
    _save_donor(rwkv_config, parse, tmp_path / 'other', *learned, '--text_config_overrides', 'conv_kernel=5')

    for donor, message in (
        ('wide', 'not a body of the same shape'),
        ('other', r"another body config: \['conv_kernel'\]"),
    ):
        with pytest.raises(ValueError, match=message):
            _model(rwkv_config, parse, '--transplant_from', str(tmp_path / donor), '--transplant_layer_only', 'true')


def test_a_foreign_donor_must_read_as_many_tokens(rwkv_config: dict[str, Any], parse: Parse, tmp_path: Path) -> None:
    receiver = _model(rwkv_config, parse)
    config = copy.deepcopy(receiver.config)
    assert isinstance(config, StaticLMConfig)
    config.input_embedding, config.vocab_size = 'learned', 41
    StaticLMForCausalLM(config).save_pretrained(tmp_path / 'other_vocab')

    with pytest.raises(ValueError, match='reads 41 tokens, not 40'):
        transplant_first_layer(receiver, str(tmp_path / 'other_vocab'), freeze=False, layer_only=True)


def test_a_donor_grid_holds_one_kind_of_donor() -> None:
    with pytest.raises(ValueError, match='start from different donors'):
        _runs(['transplant-frozen', 'foreign-frozen'], ('S2',), donor='outputs/p1')


@pytest.mark.parametrize(
    ('cls_name', 'text_config', 'layer0_prefix', 'layer1_prefix'),
    [
        (
            'causal',
            {
                'model_type': 'gpt2',
                'n_embd': 16,
                'n_layer': 2,
                'n_head': 2,
                'n_positions': 16,
                'vocab_size': 1,
                'bos_token_id': None,
                'eos_token_id': None,
                'resid_pdrop': 0.0,
                'embd_pdrop': 0.0,
                'attn_pdrop': 0.0,
                'summary_first_dropout': 0.0,
            },
            'model.text_model.h.0.',
            'model.text_model.h.1.',
        ),
        (
            'masked',
            {
                'model_type': 'bert',
                'hidden_size': 16,
                'num_hidden_layers': 2,
                'num_attention_heads': 2,
                'intermediate_size': 32,
                'max_position_embeddings': 16,
                'vocab_size': 1,
                'hidden_dropout_prob': 0.0,
                'attention_probs_dropout_prob': 0.0,
            },
            'model.text_model.encoder.layer.0.',
            'model.text_model.encoder.layer.1.',
        ),
    ],
)
def test_transplant_first_layer_copies_gpt2_and_bert_layer_zero_and_rejects_zero_matches(
    tmp_path: Path,
    cls_name: str,
    text_config: dict[str, Any],
    layer0_prefix: str,
    layer1_prefix: str,
) -> None:
    from staticlms import StaticLMForMaskedLM

    model_cls = StaticLMForCausalLM if cls_name == 'causal' else StaticLMForMaskedLM
    table = torch.randn(40, 8, generator=torch.Generator().manual_seed(1))
    donor_cfg = StaticLMConfig(vocab_size=40, embedding_size=8, input_embedding='learned', text_config=text_config)
    torch.manual_seed(2)
    donor = model_cls(donor_cfg)
    donor.save_pretrained(tmp_path / 'donor')

    recv_cfg = StaticLMConfig(vocab_size=40, embedding_size=8, input_embedding='static', text_config=text_config)
    torch.manual_seed(3)
    receiver = model_cls(recv_cfg, table)
    fresh = {k: v.clone() for k, v in receiver.state_dict().items()}

    copied = transplant_first_layer(receiver, str(tmp_path / 'donor'), freeze=True, layer_only=True)
    state = receiver.state_dict()
    donor_state = donor.state_dict()
    layer0 = [name for name in state if name.startswith(layer0_prefix)]
    layer1 = [name for name in state if name.startswith(layer1_prefix)]
    assert copied == sorted(layer0) and len(layer0) > 0 and len(layer1) > 0
    assert all(torch.equal(state[name], donor_state[name]) for name in layer0)
    assert all(torch.equal(state[name], fresh[name]) for name in layer1)
    assert all(not p.requires_grad for name, p in receiver.named_parameters() if name.startswith(layer0_prefix))

    empty_text = dict(text_config)
    empty_text['n_layer' if cls_name == 'causal' else 'num_hidden_layers'] = 0
    empty_donor = model_cls(
        StaticLMConfig(vocab_size=40, embedding_size=8, input_embedding='learned', text_config=empty_text)
    )
    empty_donor.save_pretrained(tmp_path / 'empty_donor')
    empty_receiver = model_cls(
        StaticLMConfig(vocab_size=40, embedding_size=8, input_embedding='static', text_config=empty_text), table
    )
    with pytest.raises(ValueError, match='could not resolve a unique first body layer'):
        transplant_first_layer(empty_receiver, str(tmp_path / 'empty_donor'), freeze=False, layer_only=True)
