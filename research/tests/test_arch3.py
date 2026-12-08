"""The round-3 pilots (`p1-arch-exploration-3.md`): the N-gram input beside StaticLM's rows (B) and the looped Llama
body (A), their families and grid."""

import json
import shlex
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
import torch
from transformers import AutoModelForCausalLM, DynamicCache

from staticlms import StaticLMConfig, StaticLMForCausalLM
from staticlms.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS
from staticlms_research import input_variants
from staticlms_research.export import parameters_by_part
from staticlms_research.input_variants import NgramInput, ngram_ids
from staticlms_research.loop_body import LlamaLoopModel, unrolled
from staticlms_research.scaling import (
    ABLATION_FAMILIES,
    ARCH3_FAMILIES,
    FAMILIES,
    NGRAM_ROWS,
    NGRAM_WIDTH,
    Recipe,
    arch3_grid,
)
from staticlms_research.sweep import expand
from staticlms_research.train import parse_arguments, train
from tests.text_data import FIRST_WORD_ID

V, D, H = 40, 8, 32
ROOT = Path(__file__).parents[2]
COSINE_LLAMA = Recipe(
    'llama', 'code-main/research/config/model/lm_llama.json', schedule='cosine:0.1', lr_centre=4e-3, lr_exponent=0.0
)
"""The recipe of the cosine Llama sweep whose S2 runs are the round-3 references."""


@pytest.fixture
def registered() -> Iterator[None]:
    saved = dict(INPUT_EMBEDDINGS)
    input_variants.register()
    yield
    INPUT_EMBEDDINGS.clear()
    INPUT_EMBEDDINGS.update(saved)


def _text_config(model_type: str = 'llama', **extra: object) -> dict[str, object]:
    return {
        'model_type': model_type,
        'hidden_size': H,
        'num_hidden_layers': 2,
        'num_attention_heads': 2,
        'num_key_value_heads': 2,
        'intermediate_size': 48,
        'max_position_embeddings': 16,
        'attention_dropout': 0.0,
        'vocab_size': 1,
        'bos_token_id': None,
        'eos_token_id': None,
        **extra,
    }


def _model(input_embedding: str = 'static_small', model_type: str = 'llama', **extra: object) -> StaticLMForCausalLM:
    torch.manual_seed(0)
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=D,
        input_embedding=input_embedding,
        text_config=_text_config(model_type, **extra),
    )
    return StaticLMForCausalLM(config, torch.randn(V, D)).eval()


def _ngram_input(model: StaticLMForCausalLM) -> NgramInput:
    embedding = model.model.input_embedding
    assert isinstance(embedding, NgramInput)
    return embedding


# B: the N-gram input.


def test_the_hash_is_the_stated_formula() -> None:
    ids = torch.tensor([[5, 17, 39, 0]])
    p = V + 1
    expected = []
    for t in range(4):
        a, b = (ids[0, t - 2].item() if t >= 2 else V), (ids[0, t - 1].item() if t >= 1 else V)
        c = ids[0, t].item()
        expected.append([(b * p + c) % NGRAM_ROWS, NGRAM_ROWS + ((a * p + b) * p + c) % NGRAM_ROWS])
    assert ngram_ids(ids, V).tolist() == [expected]
    # The largest trigram of potion-base-8M's vocabulary stays exact in int64.
    big = 29528
    top = torch.full((1, 3), big - 1)
    assert ngram_ids(top, big)[0, 2, 1].item() == NGRAM_ROWS + ((big - 1) * (big + 1) ** 2 + (big - 1) * (big + 2)) % (
        NGRAM_ROWS
    )


def test_a_decode_step_with_its_history_reads_the_rows_of_the_whole_block() -> None:
    ids = torch.randint(0, V, (3, 12), generator=torch.Generator().manual_seed(0))
    whole = ngram_ids(ids, V)
    padded = torch.cat([torch.full((3, 2), V), ids], dim=1)
    for t in range(12):
        assert torch.equal(ngram_ids(ids[:, t : t + 1], V, history=padded[:, t : t + 2])[:, 0], whole[:, t])


@pytest.mark.parametrize('name', ['static_small_ngram', 'static_small_ngram_frozen'])
def test_the_ngram_input_is_causal(name: str, registered: None) -> None:
    model = _model(name)
    ids = torch.randint(0, V, (2, 12), generator=torch.Generator().manual_seed(1))
    changed = ids.clone()
    changed[:, 7] = (changed[:, 7] + 1) % V
    with torch.no_grad():
        before, after = model(ids).logits, model(changed).logits
    assert torch.equal(before[:, :7], after[:, :7])
    assert not torch.allclose(before[:, 7:], after[:, 7:])
    # The change reaches positions 8 and 9 through their N-gram rows alone, not only through attention.
    embedding = _ngram_input(model)
    rows_before, rows_after = embedding(ids, model.model.input_table), embedding(changed, model.model.input_table)
    assert torch.equal(rows_before[:, :7], rows_after[:, :7])
    assert torch.equal(rows_before[:, 10:], rows_after[:, 10:])
    assert not torch.allclose(rows_before[:, 7:10], rows_after[:, 7:10])


def test_a_decode_with_a_cache_is_refused(registered: None) -> None:
    model = _model('static_small_ngram_frozen')
    cache = DynamicCache(config=model.config)
    ids = torch.randint(0, V, (1, 4))
    with torch.no_grad():
        model(ids[:, :3], cache=cache, use_cache=True)  # the prompt reads its own N-grams
        with pytest.raises(ValueError, match='two tokens before a one-token step'):
            model(ids[:, 3:], cache=cache, use_cache=True)


def test_the_frozen_table_is_the_trained_tables_start_and_is_never_trained(registered: None) -> None:
    frozen, trained = _model('static_small_ngram_frozen'), _model('static_small_ngram')
    table, start = _ngram_input(frozen).ngram_static_table, _ngram_input(trained).ngram
    assert table is not None and start is not None
    assert torch.equal(table, start.detach())
    assert table.shape == (2 * NGRAM_ROWS, NGRAM_WIDTH)
    assert table.std().item() == pytest.approx(NGRAM_WIDTH**-0.5, rel=0.01)
    assert all('ngram' not in name for name, _ in frozen.named_parameters())
    assert frozen.num_parameters() == _model('static_small').num_parameters() + 2 * NGRAM_WIDTH * H
    assert trained.num_parameters() == frozen.num_parameters() + 2 * NGRAM_ROWS * NGRAM_WIDTH


@pytest.mark.parametrize('name', ['static_small_ngram', 'static_small_ngram_frozen'])
def test_saving_and_loading_reproduce_the_logits(name: str, registered: None, tmp_path: Path) -> None:
    model = _model(name)
    with torch.no_grad():
        for parameter in model.parameters():  # off the initialisation, which a lost tensor would return to
            parameter.add_(0.01 * torch.randn_like(parameter))
    model.save_pretrained(tmp_path)
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    ids = torch.randint(0, V, (2, 12), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        assert torch.equal(model(ids).logits, loaded(ids).logits)
    counts = parameters_by_part(tmp_path / 'model.safetensors')
    assert counts['params_trainable'] == model.num_parameters()
    frozen_rows = 0 if name == 'static_small_ngram' else 2 * NGRAM_ROWS * NGRAM_WIDTH
    assert counts['params_frozen'] == V * D + frozen_rows


def test_training_moves_the_trained_table_and_leaves_the_frozen_one(
    train_config: dict,
    tmp_path: Path,
    registered: None,  # type: ignore[type-arg]
) -> None:
    tables = {}
    for name in ('static_small_ngram', 'static_small_ngram_frozen'):
        config = {
            'model_type': 'static_lm',
            'input_embedding': name,
            'output_embedding': 'learned',
            'text_config': _text_config(max_position_embeddings=8),
        }
        model_file = tmp_path / f'{name}.json'
        model_file.write_text(json.dumps(config))
        run = {key: value for key, value in train_config.items() if key not in ('model_type', 'config_overrides')}
        run |= {
            'config_name': str(model_file),
            'max_steps': 60,
            'logging_steps': 60,
            'custom_lr_scheduler': None,
            'output_dir': str(tmp_path / name),
        }
        flags = [arg for key, value in run.items() if value is not None for arg in (f'--{key}', str(value))]
        model = cast(StaticLMForCausalLM, AutoModelForCausalLM.from_pretrained(train(parse_arguments(flags))))
        blocks = torch.arange(FIRST_WORD_ID, FIRST_WORD_ID + 8)[None]
        assert model(blocks, labels=blocks).loss.item() < 2.0  # well below chance, ln 40 = 3.7
        embedding = _ngram_input(model)
        table = embedding.ngram if embedding.ngram is not None else embedding.ngram_static_table
        assert table is not None
        tables[name] = table.detach()
    start = _ngram_input(_model('static_small_ngram_frozen')).ngram_static_table
    assert start is not None
    assert torch.equal(tables['static_small_ngram_frozen'], start)
    assert not torch.equal(tables['static_small_ngram'], start)


# A: the looped body.


def test_the_loop_shares_the_layers_of_the_llama_body() -> None:
    looped, plain = _model(model_type='llama_loop', num_loops=2), _model()
    assert isinstance(looped.model.text_model, LlamaLoopModel)
    assert looped.num_parameters() == plain.num_parameters()
    assert [name for name, _ in looped.named_parameters()] == [name for name, _ in plain.named_parameters()]
    plain_view = unrolled(looped)
    # staticlms' ONNX export takes it as the Llama body it exports.
    assert plain_view.config.get_text_config().model_type == 'llama'
    assert plain_view.config.get_text_config().num_hidden_layers == 4
    view = plain_view.model.text_model
    assert len(view.layers) == 4
    for i in range(2):
        for (name, tensor), (_, again) in zip(
            view.layers[i].named_parameters(), view.layers[i + 2].named_parameters(), strict=True
        ):
            assert tensor is again, name
    # The view leaves the model as it was.
    assert len(looped.model.text_model.layers) == 2
    assert [layer.self_attn.layer_idx for layer in cast(list[Any], looped.model.text_model.layers)] == [0, 1]


def test_the_loop_applies_the_layer_stack_twice() -> None:
    looped = _model(model_type='llama_loop', num_loops=2)
    ids = torch.randint(0, V, (2, 12), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        logits = looped(ids).logits
        # transformers' own Llama body of 4 layers whose layers 2 and 3 are layers 0 and 1.
        assert torch.equal(logits, unrolled(looped)(ids).logits)
        once = _model()  # the same initialisation, one pass
        assert not torch.allclose(logits, once(ids).logits)


def test_the_loop_decodes_one_token_at_a_time_as_the_whole_sequence() -> None:
    looped = _model(model_type='llama_loop', num_loops=2)
    ids = torch.randint(0, V, (2, 12), generator=torch.Generator().manual_seed(4))
    cache = DynamicCache(config=looped.config)
    with torch.no_grad():
        whole = looped(ids).logits
        steps = [looped(ids[:, :5], cache=cache, use_cache=True).logits]
        steps += [looped(ids[:, t : t + 1], cache=cache, use_cache=True).logits for t in range(5, 12)]
    assert len(cache.layers) == 4  # a slot per layer and pass
    torch.testing.assert_close(torch.cat(steps, dim=1), whole, rtol=0, atol=1e-5)


@pytest.mark.parametrize('compiled', [False, True], ids=['eager', 'compiled'])
@pytest.mark.parametrize('body', ['llama_loop', 'ngram'])
def test_a_full_block_reaches_sdpa_without_a_mask(
    body: str, compiled: bool, registered: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[torch.Tensor | None, bool]] = []
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def spy(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attn_mask: Any = None, is_causal: bool = False,
            **kwargs: Any) -> torch.Tensor:  # fmt: skip
        calls.append((attn_mask, is_causal))
        return sdpa(query, key, value, attn_mask=attn_mask, is_causal=is_causal, **kwargs)

    monkeypatch.setattr(torch.nn.functional, 'scaled_dot_product_attention', spy)
    torch._dynamo.reset()
    if body == 'llama_loop':
        model = _model(model_type='llama_loop', num_loops=2)
    else:
        model = _model('static_small_ngram_frozen')
    model.train()
    run = torch.compile(model, backend='aot_eager') if compiled else model
    ids = torch.randint(0, V, (3, 12), generator=torch.Generator().manual_seed(5))
    run(input_ids=ids, labels=ids).loss.backward()
    torch._dynamo.reset()
    assert all(mask is None and is_causal for mask, is_causal in calls)
    # Two layers, run twice by the loop; under compile the backward replays no SDPA call of its own.
    assert len(calls) == (4 if body == 'llama_loop' else 2)


# The decode steps exported to ONNX (research/tools/arch3_step_onnx.py).


@pytest.fixture
def step_tool() -> ModuleType:
    for module in ('onnx', 'onnxruntime', 'onnxscript'):  # the onnx extra
        pytest.importorskip(module)
    sys.path.insert(0, str(ROOT / 'research' / 'tools'))
    import arch3_step_onnx

    return arch3_step_onnx


def test_the_looped_steps_graph_holds_each_weight_once_and_decodes_as_the_model(
    step_tool: ModuleType, tmp_path: Path
) -> None:
    from staticlms.backend.onnx import _export

    looped, plain = _model(model_type='llama_loop', num_loops=2), _model()
    path = _export(unrolled(looped), tmp_path / 'looped', None)
    step_tool.store_weights_once(path)
    plain_path = _export(plain, tmp_path / 'plain', None)
    step_tool.store_weights_once(plain_path)
    counted, once = step_tool.counts(path), step_tool.counts(plain_path)
    body = sum(p.numel() for p in plain.model.text_model.layers.parameters() if p.dim() == 2)
    assert counted['weight_bytes'] == once['weight_bytes']
    assert counted['matrix_macs'] == once['matrix_macs'] + body
    assert counted['attention_macs_per_position'] == 2 * once['attention_macs_per_position']
    step_tool.quantize(path, tmp_path / 'linear.onnx', 'linear')  # refuses a matrix left in float
    for graph in (path, tmp_path / 'linear.onnx'):
        backend = step_tool.open_backend('llama-loop2', graph, 1, V)
        assert step_tool.check(looped, backend, 16) <= (1e-4 if graph == path else 0.2)


def test_the_ngram_step_reads_its_window_and_decodes_as_the_model(
    step_tool: ModuleType, tmp_path: Path, registered: None
) -> None:
    model = _model('static_small_ngram_frozen')
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    path = tmp_path / 'model.onnx'
    step_tool.export_window_step(model, path)
    assert isinstance(model.model.input_embedding, NgramInput)  # put back
    assert step_tool.check(model, step_tool.open_backend('ngram', path, 1, V), 16) <= 1e-4
    assert step_tool.counts(path)['weight_bytes'] >= 4 * 2 * NGRAM_ROWS * NGRAM_WIDTH  # the N-gram table


# The families and the grid.


def test_the_round3_families_stay_out_of_the_ablation_table() -> None:
    assert not set(ARCH3_FAMILIES) & set(ABLATION_FAMILIES)
    assert set(ARCH3_FAMILIES) <= set(FAMILIES)


def test_the_round3_grid_runs_each_family_at_its_rates_and_the_references_as_the_sweep() -> None:
    runs = {
        run.name.split('_', 3)[3]: run
        for run in expand(arch3_grid([*ARCH3_FAMILIES, 'static', 'twin'], recipe=COSINE_LLAMA))
    }
    assert sorted(runs) == sorted(
        [f'{family}_S2_{rate}_s0' for family in ARCH3_FAMILIES if 'twin' not in family for rate in ('x0.5', 'x0.71')]
        + ['llama-loop2-twin_S2_x0.71_s0', 'static_S2_x0.5_s0', 'static_S2_x0.71_s0', 'twin_S2_x0.71_s0']
    )
    flags = {name: shlex.split(run.flags) for name, run in runs.items()}
    for name, args in flags.items():
        rate = float(args[args.index('--learning_rate') + 1])
        assert rate == pytest.approx(4e-3 * {'x0.5': 0.5, 'x0.71': 0.71}[name.split('_')[2]])
        assert args[args.index('--lr_scheduler_type') + 1] == 'cosine_with_min_lr'
    reference = flags['static_S2_x0.5_s0']

    def differ(name: str) -> list[str]:
        return [arg for arg in flags[name] if arg not in reference]

    assert differ('ngram-frozen_S2_x0.5_s0') == ['input_embedding=static_small_ngram_frozen,output_embedding=learned']
    assert differ('llama-loop2_S2_x0.5_s0') == ['code-main/research/config/model/arch3/lm_llama_loop2.json']
    assert differ('llama-deep2_S2_x0.5_s0') == [
        'hidden_size=256,num_hidden_layers=8,num_attention_heads=4,num_key_value_heads=4,intermediate_size=683'
    ]
