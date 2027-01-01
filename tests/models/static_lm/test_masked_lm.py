import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM, BertTokenizer

from staticlms import StaticLMConfig, StaticLMForCausalLM, StaticLMForMaskedLM, StaticLMModel
from staticlms.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS
from staticlms.optimization import ADAM, MUON, build_muon_optimizer
from tests.models.static_lm.test_modeling_static_lm import frozen_tables, read_rows
from tests.text_configs import SMALL_GPT2

V, D, H, T = 23, 8, 16, 6
S, D_OUT = 5, 4
MASK = 4
BERT = {
    'model_type': 'bert',
    'hidden_size': H,
    'num_hidden_layers': 2,
    'num_attention_heads': 2,
    'intermediate_size': 4 * H,
    'max_position_embeddings': 16,
    'vocab_size': 1,
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
}
MODERNBERT = {
    'model_type': 'modernbert',
    'hidden_size': H,
    'num_hidden_layers': 2,
    'num_attention_heads': 2,
    'intermediate_size': 2 * H,
    'max_position_embeddings': 16,
    # The body's token table is built before staticlms removes it, so its padding row must exist.
    'vocab_size': 1,
    'pad_token_id': 0,
    'bos_token_id': None,
    'eos_token_id': None,
    'cls_token_id': None,
    'sep_token_id': None,
}
BODIES = {'bert': BERT, 'modernbert': MODERNBERT}


OUTPUTS: dict[str, dict[str, Any]] = {
    'learned': {},
    'static': {},
    'static_small': {'output_small_size': S},
    'static_init': {},
    'small_only': {'output_small_size': S},
    'static_small_2nd_table': {'output_small_size': S, 'output_embedding_size': D_OUT},
    'static_unit': {'output_static_unit': True},
    'static_small_unit_2nd_table': {
        'output_small_size': S,
        'output_embedding_size': D_OUT,
        'output_static_unit': True,
    },
}
"""Output layers by test id, with the config fields they need; `_unit` scores against the fixed rows scaled to length 1
(`output_static_unit`), and `_2nd_table` reads a separate output table."""


def make_model(
    body: str = 'bert', input_embedding: str = 'static', output_embedding: str = 'learned'
) -> StaticLMForMaskedLM:
    torch.manual_seed(0)
    output = OUTPUTS[output_embedding]
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=H if input_embedding == 'static_direct' else D,
        input_embedding=input_embedding,
        output_embedding=output_embedding.removesuffix('_2nd_table').removesuffix('_unit'),
        text_config=BODIES[body],
        **output,
    )
    tables = {'output_static_table': torch.randn(V, D_OUT)} if 'output_embedding_size' in output else {}
    return StaticLMForMaskedLM(config, torch.randn(V, config.embedding_size), **tables).eval()


def masked(x: torch.Tensor, positions: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """`x` with `[MASK]` at `positions`, and labels that hold the original ids there and -100 elsewhere."""
    inputs, labels = x.clone(), torch.full_like(x, -100)
    inputs[:, positions], labels[:, positions] = MASK, x[:, positions]
    return inputs, labels


def logits(model: StaticLMForMaskedLM, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    with torch.no_grad():
        out = model(x, **kwargs).logits
    assert out is not None
    return out


@pytest.mark.parametrize('output_embedding', sorted(OUTPUTS))
@pytest.mark.parametrize('body', sorted(BODIES))
def test_loss_is_cross_entropy_over_the_masked_positions(body: str, output_embedding: str) -> None:
    model = make_model(body, output_embedding=output_embedding)
    inputs, labels = masked(torch.randint(5, V, (3, T)), [1, 4])

    with torch.no_grad():
        out = model(inputs, labels=labels)

    assert out.logits is not None and out.loss is not None
    assert out.logits.shape == (3, T, V)
    expected = F.cross_entropy(out.logits[:, [1, 4]].reshape(-1, V), labels[:, [1, 4]].reshape(-1))
    torch.testing.assert_close(out.loss, expected)


@pytest.mark.parametrize('output_embedding', sorted(OUTPUTS))
def test_scoring_the_masked_positions_only_keeps_the_loss_and_the_gradients(output_embedding: str) -> None:
    dense = make_model('bert', 'static_small', output_embedding).train()
    sparse = make_model('bert', 'static_small', output_embedding).train()
    sparse.config.score_masked_only = True
    inputs, labels = masked(torch.randint(5, V, (3, T)), [1, 4])
    labels[0, 4] = -100

    dense_out, sparse_out = dense(inputs, labels=labels), sparse(inputs, labels=labels)
    assert dense_out.loss is not None and sparse_out.loss is not None
    dense_out.loss.backward()
    sparse_out.loss.backward()

    scored = labels != -100
    assert sparse_out.logits is not None and sparse_out.logits.shape == (int(scored.sum()), V)
    torch.testing.assert_close(sparse_out.logits, dense_out.logits[scored])
    torch.testing.assert_close(sparse_out.loss, dense_out.loss)
    sparse_grads = dict(sparse.named_parameters())
    for name, p in dense.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(sparse_grads[name].grad, p.grad)
    # Without labels, and in eval mode, every position is scored.
    with torch.no_grad():
        assert sparse(inputs).logits.shape == (3, T, V)
        assert sparse.eval()(inputs, labels=labels).logits.shape == (3, T, V)


@pytest.mark.parametrize('body', sorted(BODIES))
def test_masked_lm_attends_both_ways_and_ignores_padding(body: str) -> None:
    model = make_model(body)
    x = torch.randint(5, V, (2, T))
    later_changed = x.clone()
    later_changed[:, 4:] = (later_changed[:, 4:] + 1) % V
    mask = torch.tensor([[1, 1, 1, 1, 0, 0]] * 2)

    # Every position, the first included, reads the later tokens.
    assert not torch.allclose(logits(model, x)[:, 0], logits(model, later_changed)[:, 0])
    # Behind the attention mask, the later tokens are padding and change nothing.
    torch.testing.assert_close(
        logits(model, x, attention_mask=mask)[:, :4], logits(model, later_changed, attention_mask=mask)[:, :4]
    )


@pytest.mark.parametrize('checkpointing', [False, True])
@pytest.mark.parametrize('input_embedding', sorted(INPUT_EMBEDDINGS))
@pytest.mark.parametrize('body', sorted(BODIES))
def test_every_trained_parameter_gets_a_gradient(body: str, input_embedding: str, checkpointing: bool) -> None:
    # With activation checkpointing the Trainer runs DDP with find_unused_parameters=False, which fails on a
    # trained parameter without a gradient (BERT's pooler, before staticlms left it out).
    model = make_model(body, input_embedding).train()
    if checkpointing:
        model.gradient_checkpointing_enable()
    inputs, labels = masked(torch.randint(5, V, (2, T)), [0, 3])

    loss = model(inputs, labels=labels, attention_mask=torch.ones_like(inputs)).loss
    assert loss is not None
    loss.backward()

    assert [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None] == []
    assert not any('pooler' in name for name, _ in model.named_parameters())


@pytest.mark.parametrize('output_embedding', sorted(OUTPUTS))
def test_muon_split_covers_every_trained_parameter_once(output_embedding: str) -> None:
    model = make_model(output_embedding=output_embedding)

    optimizer = build_muon_optimizer(model, torch.optim.AdamW, {'lr': 1e-3}, [], 0.0, 0.02, 0.95)

    members = {
        name: [id(p) for group in member.param_groups for p in group['params']]
        for name, member in optimizer.optimizers.items()
    }
    together = members[ADAM] + members[MUON]
    assert len(together) == len(set(together))
    assert set(together) == {id(p) for p in model.parameters() if p.requires_grad}
    assert not any(name.endswith('static_table') for name, _ in model.named_parameters())
    # A matrix over the vocabulary stays with AdamW; the map of the other output layers to the width of their rows
    # goes to Muon.
    head = dict(model.lm_head.named_parameters())
    vocabulary_sized = [p for p in head.values() if p.shape[0] == V]
    assert vocabulary_sized and all(id(p) in members[ADAM] for p in vocabulary_sized)
    assert all(name in ('weight', 'bias', 'small', 'rows_table', 'proj.weight', 'proj.bias') for name in head)
    if output_embedding != 'learned':
        assert id(model.lm_head.proj.weight) in members[MUON]


@pytest.mark.parametrize(
    ('input_embedding', 'output_embedding'),
    [('static', 'learned'), ('static_init', 'learned'), ('learned', 'learned'), ('static', 'static_small_2nd_table')],
)
def test_save_and_load_keep_logits_and_auto_classes_give_the_models(
    tmp_path: Path, input_embedding: str, output_embedding: str
) -> None:
    model = make_model('bert', input_embedding, output_embedding)
    x = torch.randint(0, V, (2, T))
    model.save_pretrained(tmp_path)

    loaded = AutoModelForMaskedLM.from_pretrained(tmp_path).eval()
    body = AutoModel.from_pretrained(tmp_path).eval()

    assert type(loaded) is StaticLMForMaskedLM and type(body) is StaticLMModel
    saved = frozen_tables(model)
    assert frozen_tables(loaded).keys() == saved.keys()
    assert all(torch.equal(t, saved[name]) for name, t in frozen_tables(loaded).items())
    assert frozen_tables(body).keys() == {name.removeprefix('model.') for name in saved if name.startswith('model.')}
    torch.testing.assert_close(logits(loaded, x), logits(model, x), rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(body(x).last_hidden_state, model.model(x).last_hidden_state, rtol=0, atol=0)


GPT2 = SMALL_GPT2 | {'n_embd': H, 'n_layer': 1, 'n_head': 2, 'n_positions': 16}
OUTPUT_MODES = ['learned', 'static', 'static_small', 'static_init', 'small_only', 'static_small_2nd_table']


def make_causal_model(output_embedding: str = 'learned') -> StaticLMForCausalLM:
    """`make_model`'s config and tables under the causal head, with a GPT-2 body."""
    torch.manual_seed(0)
    output = OUTPUTS[output_embedding]
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=D,
        output_embedding=output_embedding.removesuffix('_2nd_table').removesuffix('_unit'),
        text_config=GPT2,
        **output,
    )
    tables = {'output_static_table': torch.randn(V, D_OUT)} if 'output_embedding_size' in output else {}
    return StaticLMForCausalLM(config, torch.randn(V, D), **tables).eval()


def _set_architectures(path: Path, architectures: list[str] | None) -> None:
    config = json.loads((path / 'config.json').read_text())
    (path / 'config.json').write_text(json.dumps(config | {'architectures': architectures}))


MASKED_REFUSAL = (
    r'is of a StaticLMForMaskedLM.*not a {}: it holds \[.transform\.0\.bias.*'
    r'Load it with StaticLMForMaskedLM\.from_pretrained, or StaticLMModel\.from_pretrained'
)
CAUSAL_REFUSAL = (
    r'is of a StaticLMForCausalLM.*not a {}: it holds a trained lm_head but no \[.transform\.0\.bias.*'
    r'Load it with StaticLMForCausalLM\.from_pretrained, or StaticLMModel\.from_pretrained'
)


def test_the_masked_head_modules_are_what_the_causal_head_lacks() -> None:
    config = StaticLMConfig(vocab_size=V, embedding_size=D, text_config=BERT)
    masked, causal = StaticLMForMaskedLM(config, torch.randn(V, D)), StaticLMForCausalLM(config, torch.randn(V, D))
    only_masked = masked.state_dict().keys() - causal.state_dict().keys()

    prefixes = tuple(f'{name}.' for name in StaticLMForMaskedLM.masked_head_modules)
    assert only_masked and all(key.startswith(prefixes) for key in only_masked)


@pytest.mark.parametrize('output_embedding', OUTPUT_MODES)
def test_a_checkpoint_of_the_other_head_is_refused(tmp_path: Path, output_embedding: str) -> None:
    make_model(output_embedding=output_embedding).save_pretrained(tmp_path / 'masked')
    make_causal_model(output_embedding).save_pretrained(tmp_path / 'causal')

    for load in (StaticLMForCausalLM.from_pretrained, AutoModelForCausalLM.from_pretrained):
        with pytest.raises(ValueError, match=MASKED_REFUSAL.format('StaticLMForCausalLM')):
            load(tmp_path / 'masked')
    for load in (StaticLMForMaskedLM.from_pretrained, AutoModelForMaskedLM.from_pretrained):
        with pytest.raises(ValueError, match=CAUSAL_REFUSAL.format('StaticLMForMaskedLM')):
            load(tmp_path / 'causal')


@pytest.mark.parametrize('architectures', [None, ['MyMaskedLM']])
def test_a_masked_checkpoint_is_refused_whatever_its_architectures(
    tmp_path: Path, architectures: list[str] | None
) -> None:
    make_model().save_pretrained(tmp_path)
    _set_architectures(tmp_path, architectures)
    config = StaticLMConfig.from_pretrained(tmp_path)
    config.architectures = None

    loads: list[dict[str, Any]] = [{}, {'config': config}]
    for kwargs in loads:
        with pytest.raises(ValueError, match=MASKED_REFUSAL.format('StaticLMForCausalLM')) as error:
            StaticLMForCausalLM.from_pretrained(tmp_path, **kwargs)
        assert ('config.architectures' in str(error.value)) is (architectures is not None and not kwargs)


@pytest.mark.parametrize('architectures', [None, ['MyCausalLM']])
def test_a_causal_checkpoint_is_refused_whatever_its_architectures(
    tmp_path: Path, architectures: list[str] | None
) -> None:
    make_causal_model().save_pretrained(tmp_path)
    _set_architectures(tmp_path, architectures)
    config = StaticLMConfig.from_pretrained(tmp_path)
    config.architectures = None

    loads: list[dict[str, Any]] = [{}, {'config': config}]
    for kwargs in loads:
        with pytest.raises(ValueError, match=CAUSAL_REFUSAL.format('StaticLMForMaskedLM')):
            StaticLMForMaskedLM.from_pretrained(tmp_path, **kwargs)


# A body checkpoint has no rows_table or separate output table, without which static_init and _2nd_table refuse
# to start.
@pytest.mark.parametrize('output_embedding', ['learned', 'static', 'static_small', 'small_only'])
def test_either_head_reads_a_checkpoint_of_the_body_alone(tmp_path: Path, output_embedding: str) -> None:
    masked = make_model(output_embedding=output_embedding)
    causal = make_causal_model(output_embedding)
    masked.model.save_pretrained(tmp_path / 'masked')
    causal.model.save_pretrained(tmp_path / 'causal')
    x = torch.randint(0, V, (2, T))

    for loaded, saved in (
        (StaticLMForMaskedLM.from_pretrained(tmp_path / 'masked'), masked),
        (StaticLMForCausalLM.from_pretrained(tmp_path / 'causal'), causal),
    ):
        with torch.no_grad():
            torch.testing.assert_close(
                loaded.model(x).last_hidden_state, saved.model(x).last_hidden_state, rtol=0, atol=0
            )


@pytest.mark.parametrize('save', [make_causal_model, make_model])
def test_the_bare_model_reads_a_checkpoint_of_either_head(tmp_path: Path, save: Any) -> None:
    saved = save()
    saved.save_pretrained(tmp_path)
    x = torch.randint(0, V, (2, T))

    for body in (StaticLMModel.from_pretrained(tmp_path).eval(), AutoModel.from_pretrained(tmp_path).eval()):
        assert type(body) is StaticLMModel
        with torch.no_grad():
            torch.testing.assert_close(body(x).last_hidden_state, saved.model(x).last_hidden_state, rtol=0, atol=0)


class ThirdPartyMaskedLM(StaticLMForMaskedLM):
    pass


def test_a_subclass_of_a_head_loads_its_own_head_and_refuses_the_other(tmp_path: Path) -> None:
    saved = make_model()
    saved.save_pretrained(tmp_path / 'masked')
    config = StaticLMConfig(vocab_size=V, embedding_size=D, text_config=BERT)
    ThirdPartyMaskedLM(config, torch.randn(V, D)).save_pretrained(tmp_path / 'subclass')
    make_causal_model().save_pretrained(tmp_path / 'causal')

    assert type(StaticLMForMaskedLM.from_pretrained(tmp_path / 'subclass')) is StaticLMForMaskedLM
    loaded = ThirdPartyMaskedLM.from_pretrained(tmp_path / 'masked').eval()
    x = torch.randint(0, V, (2, T))
    torch.testing.assert_close(logits(loaded, x), logits(saved, x), rtol=0, atol=0)
    with pytest.raises(ValueError, match=CAUSAL_REFUSAL.format('ThirdPartyMaskedLM')):
        ThirdPartyMaskedLM.from_pretrained(tmp_path / 'causal')


def test_token_type_ids_are_not_read() -> None:
    model = make_model()
    x = torch.randint(0, V, (2, T))
    torch.testing.assert_close(logits(model, x, token_type_ids=torch.ones_like(x)), logits(model, x), rtol=0, atol=0)


@pytest.mark.parametrize('output_embedding', ['learned', 'small_only', 'static_small_2nd_table'])
def test_a_seeded_masked_lm_lowers_the_loss(output_embedding: str) -> None:
    model = make_model('bert', 'static_small', output_embedding).train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    # A repeating pattern: every masked token follows from its neighbours.
    x = torch.arange(T).repeat(8, 1) + 5
    inputs, labels = masked(x, [2, 3])
    losses = []
    for _ in range(30):
        optimizer.zero_grad()
        loss = model(inputs, labels=labels).loss
        assert loss is not None
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


def test_causal_model_warns_about_a_bidirectional_transformer(caplog: pytest.LogCaptureFixture) -> None:
    def build(text_config: dict[str, Any]) -> None:
        StaticLMForCausalLM(StaticLMConfig(vocab_size=V, embedding_size=D, text_config=text_config))

    with caplog.at_level(logging.WARNING, logger='staticlms'):
        build(SMALL_GPT2 | {'n_embd': H, 'n_head': 2, 'n_positions': 16})
        build(BERT | {'is_decoder': True})
        assert caplog.messages == []
        build(BERT)
    assert len(caplog.messages) == 1 and 'use StaticLMForMaskedLM' in caplog.messages[0]


@pytest.mark.parametrize('saved', ['masked_lm', 'body'])
def test_sentence_transformers_encodes_a_masked_lm_checkpoint_independent_of_padding(
    tmp_path: Path, saved: str
) -> None:
    modules = pytest.importorskip('sentence_transformers.sentence_transformer.modules')
    from sentence_transformers import SentenceTransformer

    vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'the', 'cat', 'sat', 'on', 'a', 'mat']
    tokenizer = BertTokenizer(vocab={token: i for i, token in enumerate(vocab)})
    model = make_model('bert', 'static_small')
    (model if saved == 'masked_lm' else model.model).save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    body = modules.Transformer(str(tmp_path))
    encoder = SentenceTransformer(modules=[body, modules.Pooling(body.get_embedding_dimension(), 'mean')])
    short, long = 'a cat', 'the cat sat on a mat'

    alone = encoder.encode([short])
    batched = encoder.encode([short, long])  # `short` is padded to the length of `long`

    with torch.no_grad():
        states = model.model(tokenizer(short, return_tensors='pt')['input_ids']).last_hidden_state
    assert batched.shape == (2, H)
    # The encoder is the trained body: the mean of its hidden states, wherever the checkpoint came from.
    np.testing.assert_allclose(alone[0], states.mean(1)[0].numpy(), rtol=0, atol=1e-6)
    np.testing.assert_allclose(batched[0], alone[0], rtol=0, atol=1e-6)
    assert not np.allclose(batched[0], batched[1])


@pytest.mark.parametrize('output_embedding', ['static_unit', 'static_small_unit_2nd_table'])
def test_masked_lm_scores_against_unit_rows_and_keeps_them_through_loading(
    tmp_path: Path, output_embedding: str
) -> None:
    model = make_model(output_embedding=output_embedding)
    stored = frozen_tables(model)['output_static_table' if '2nd_table' in output_embedding else 'model.static_table']
    x = torch.randint(5, V, (2, T))
    model.save_pretrained(tmp_path)

    loaded = AutoModelForMaskedLM.from_pretrained(tmp_path).eval()

    for other in (model, loaded):
        assert torch.equal(read_rows(other), F.normalize(stored, dim=-1))
    torch.testing.assert_close(logits(loaded, x), logits(model, x), rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16], ids=str)
@pytest.mark.parametrize('output_embedding', sorted(OUTPUTS))
@pytest.mark.parametrize('body', sorted(BODIES))
def test_a_masked_lm_loaded_in_half_precision_holds_and_runs_every_tensor_in_it(
    tmp_path: Path, body: str, output_embedding: str, dtype: torch.dtype
) -> None:
    model = make_model(body, output_embedding=output_embedding)
    x = torch.randint(5, V, (2, T))
    model.save_pretrained(tmp_path)

    for loaded in (
        StaticLMForMaskedLM.from_pretrained(tmp_path, dtype=dtype),
        AutoModelForMaskedLM.from_pretrained(tmp_path, dtype=dtype),
    ):
        # Parameters, the static tables and the table the output layer reads; a Transformer keeps buffers such as
        # RoPE's in float32.
        read = [t for t in [loaded.output_table] if t is not None]
        assert {t.dtype for t in [*loaded.parameters(), *frozen_tables(loaded).values(), *read]} == {dtype}
        torch.testing.assert_close(logits(loaded.eval(), x).float(), logits(model, x), rtol=0.1, atol=0.1)
