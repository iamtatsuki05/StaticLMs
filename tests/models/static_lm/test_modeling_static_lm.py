from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from huggingface_hub.errors import StrictDataclassClassValidationError
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer, BertTokenizer, GPT2Config

from staticlms import StaticLMConfig, StaticLMForCausalLM, StaticLMModel
from staticlms.models.static_lm.modeling_static_lm import (
    INPUT_EMBEDDINGS,
    OUTPUT_EMBEDDINGS,
    ProjectedOutput,
    StaticLMHeadModel,
    TableUse,
)
from tests.text_configs import SMALL_GPT2

V, D, H, T = 23, 8, 16, 6
S, D_OUT = 5, 4
STATIC_INPUTS = ['static', 'static_small', 'static_unit']
OUTPUTS: dict[str, dict[str, Any]] = {
    'learned': {},
    'static': {},
    'static_small': {'output_small_size': S},
    'static_init': {},
    'small_only': {'output_small_size': S},
    'static_2nd_table': {'output_embedding_size': D_OUT},
    'static_small_2nd_table': {'output_small_size': S, 'output_embedding_size': D_OUT},
    'static_init_2nd_table': {'output_embedding_size': D_OUT},
    'static_unit': {'output_static_unit': True},
    'static_small_unit': {'output_small_size': S, 'output_static_unit': True},
    'static_unit_2nd_table': {'output_embedding_size': D_OUT, 'output_static_unit': True},
    'static_small_unit_2nd_table': {
        'output_small_size': S,
        'output_embedding_size': D_OUT,
        'output_static_unit': True,
    },
}
"""Output layers by test id, with the config fields they need; `_unit` scores against the fixed rows scaled to length 1
(`output_static_unit`), and `_2nd_table` reads a separate output table."""
NEW_OUTPUTS = [name for name in OUTPUTS if name not in ('learned', 'static')]
UNIT_OUTPUTS = [name for name in OUTPUTS if OUTPUTS[name].get('output_static_unit')]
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


def gpt2(num_hidden_layers: int = 1) -> dict[str, Any]:
    return SMALL_GPT2 | {'n_embd': H, 'n_layer': num_hidden_layers, 'n_head': 2, 'n_positions': 16}


def make_config(
    input_embedding: str = 'learned', output_embedding: str = 'learned', text_config: dict[str, Any] | None = None
) -> StaticLMConfig:
    return StaticLMConfig(
        vocab_size=V,
        embedding_size=H if input_embedding == 'static_direct' else D,
        input_embedding=input_embedding,
        output_embedding=output_embedding,
        text_config=gpt2() if text_config is None else text_config,
    )


def make_model(
    input_embedding: str = 'learned',
    num_hidden_layers: int = 1,
    table: torch.Tensor | None = None,
    output_embedding: str = 'learned',
) -> StaticLMForCausalLM:
    torch.manual_seed(0)
    config = make_config(input_embedding, output_embedding, gpt2(num_hidden_layers))
    return StaticLMForCausalLM(config, torch.randn(V, config.embedding_size) if table is None else table).eval()


def make_output_model(
    output_embedding: str, num_hidden_layers: int = 1, table: torch.Tensor | None = None
) -> StaticLMForCausalLM:
    """A model with the output layer `OUTPUTS[output_embedding]` over a `static_small` input."""
    torch.manual_seed(0)
    output = OUTPUTS[output_embedding]
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=D,
        input_embedding='static_small',
        output_embedding=output_embedding.removesuffix('_2nd_table').removesuffix('_unit'),
        text_config=gpt2(num_hidden_layers),
        **output,
    )
    tables = {'output_static_table': torch.randn(V, D_OUT)} if 'output_embedding_size' in output else {}
    return StaticLMForCausalLM(config, torch.randn(V, D) if table is None else table, **tables).eval()


def logits(model: StaticLMForCausalLM, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    with torch.no_grad():
        out = model(x, **kwargs).logits
    assert out is not None
    return out


def train_steps(model: StaticLMForCausalLM, steps: int = 3, lr: float = 0.1) -> list[float]:
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.1)
    x = torch.randint(0, V, (4, T), generator=torch.Generator().manual_seed(1))
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = model.train()(x, labels=x).loss
        assert loss is not None
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    model.eval()
    return losses


def frozen_tables(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The static tables a model holds, by buffer name. None is a parameter, so no optimizer trains one."""
    assert not any(name.endswith('static_table') for name, _ in model.named_parameters())
    return {name: t for name, t in model.named_buffers() if name.endswith('static_table')}


def read_rows(model: StaticLMHeadModel) -> torch.Tensor:
    """The table the output layer reads, for a mode that reads one."""
    table = model.output_table
    assert table is not None
    return table


MODES = [
    (input_embedding, output_embedding, fields)
    for input_embedding in sorted(INPUT_EMBEDDINGS)
    for output_embedding, spec in sorted(OUTPUT_EMBEDDINGS.items())
    if not spec.tied or input_embedding in ('learned', 'learned_proj')
    for fields in [{'output_small_size': S} if spec.small else {}]
    for fields in [fields, fields | {'output_embedding_size': D_OUT}][: 1 if spec.table is TableUse.NONE else 2]
]
"""Every pair of registered input and output modes, and each output mode that uses static rows once more with a
separate output table."""
MODE_IDS = [f'{i}-{o}{"-2nd_table" if "output_embedding_size" in f else ""}' for i, o, f in MODES]


def make_mode_model(input_embedding: str, output_embedding: str, fields: dict[str, Any]) -> StaticLMForCausalLM:
    torch.manual_seed(0)
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=H if input_embedding == 'static_direct' else D,
        input_embedding=input_embedding,
        output_embedding=output_embedding,
        text_config=gpt2(),
        **fields,
    )
    tables = {'output_static_table': torch.randn(V, D_OUT)} if 'output_embedding_size' in fields else {}
    return StaticLMForCausalLM(config, torch.randn(V, config.embedding_size), **tables).eval()


@pytest.mark.parametrize(('input_embedding', 'output_embedding', 'fields'), MODES, ids=MODE_IDS)
def test_a_model_saves_the_tables_its_modes_read_and_reads_every_table_it_saves(
    tmp_path: Path, input_embedding: str, output_embedding: str, fields: dict[str, Any]
) -> None:
    model = make_mode_model(input_embedding, output_embedding, fields)
    x = torch.randint(0, V, (2, T))
    output_reads = OUTPUT_EMBEDDINGS[output_embedding].table is TableUse.READ
    separate = 'output_embedding_size' in fields
    expected = set()
    if INPUT_EMBEDDINGS[input_embedding].table is TableUse.READ or (output_reads and not separate):
        expected.add('model.static_table')
    if output_reads and separate:
        expected.add('output_static_table')
    model.save_pretrained(tmp_path)

    assert {key for key in load_file(tmp_path / 'model.safetensors') if key.endswith('static_table')} == expected
    assert frozen_tables(model).keys() == expected
    # A table the model does not hold is None, on the body and on the head.
    assert (model.static_table is None) == (model.model.static_table is None) == ('model.static_table' not in expected)
    assert (model.output_static_table is None) == ('output_static_table' not in expected)
    for name, table in frozen_tables(model).items():
        kept = table.detach().clone()
        with torch.no_grad():
            table.fill_(float('nan'))
        assert not logits(model, x).isfinite().all(), f'{name} is saved but not read'
        with torch.no_grad():
            table.copy_(kept)


CAST_MODES = MODES + [
    (input_embedding, output_embedding, fields | {'output_static_unit': True})
    for input_embedding, output_embedding, fields in MODES
    if OUTPUT_EMBEDDINGS[output_embedding].table is TableUse.READ
]
"""`MODES`, and each output mode that reads a table once more with `output_static_unit`."""


@pytest.mark.parametrize(
    ('input_embedding', 'output_embedding', 'fields'),
    CAST_MODES,
    ids=MODE_IDS
    + [f'{name}-unit' for name, (_, o, _) in zip(MODE_IDS, MODES) if OUTPUT_EMBEDDINGS[o].table is TableUse.READ],
)
def test_a_model_trains_with_its_parameters_alone_in_bf16(
    input_embedding: str, output_embedding: str, fields: dict[str, Any]
) -> None:
    # DeepSpeed's bf16 casts the parameters and leaves the buffers, the static tables among them, in float32.
    model = make_mode_model(input_embedding, output_embedding, fields).train()
    for parameter in model.parameters():
        parameter.data = parameter.data.to(torch.bfloat16)
    x = torch.randint(0, V, (2, T))

    out = model(x, labels=x)
    assert out.loss is not None and out.logits is not None
    out.loss.backward()

    assert out.logits.dtype == torch.bfloat16 and torch.isfinite(out.loss)
    assert all(t.dtype == torch.float32 for t in frozen_tables(model).values())
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


@pytest.mark.parametrize(
    ('input_embedding', 'output_embedding', 'expected'),
    [
        ('learned', 'learned', 16_069_208),
        ('static', 'learned', 8_575_832),
        ('static_init', 'learned', 16_135_000),
        ('learned', 'static', 8_575_832),
        ('static', 'static', 1_082_456),
        ('static_init', 'static', 8_641_624),
    ],
)
def test_num_parameters_counts_the_trained_parameters_and_not_the_static_tables(
    input_embedding: str, output_embedding: str, expected: int
) -> None:
    # The Transformer of examples/config/model/lm_*.json and the 29,528 x 256 table of potion-base-8M, as in
    # docs/en/conceptual/architecture.md.
    config = StaticLMConfig(
        vocab_size=29_528,
        embedding_size=256,
        input_embedding=input_embedding,
        output_embedding=output_embedding,
        text_config=SMALL_GPT2,
    )
    model = StaticLMForCausalLM(config)
    assert model.num_parameters() == model.num_parameters(only_trainable=True) == expected


@pytest.mark.parametrize(('input_embedding', 'output_embedding', 'fields'), MODES, ids=MODE_IDS)
def test_every_mode_keeps_its_logits_through_saving_and_loading(
    tmp_path: Path, input_embedding: str, output_embedding: str, fields: dict[str, Any]
) -> None:
    model = make_mode_model(input_embedding, output_embedding, fields)
    x = torch.randint(0, V, (2, T))
    model.save_pretrained(tmp_path)

    loaded = StaticLMForCausalLM.from_pretrained(tmp_path).eval()
    half = StaticLMForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16).eval()

    torch.testing.assert_close(logits(loaded, x), logits(model, x), rtol=0, atol=0)
    assert frozen_tables(loaded).keys() == frozen_tables(model).keys()
    assert {t.dtype for t in [*half.parameters(), *frozen_tables(half).values()]} == {torch.bfloat16}
    assert frozen_tables(half).keys() == frozen_tables(model).keys()
    torch.testing.assert_close(logits(half, x).float(), logits(model, x), rtol=0.1, atol=0.1)


@pytest.mark.parametrize(('input_embedding', 'output_embedding', 'fields'), MODES, ids=MODE_IDS)
def test_trained_copies_start_from_their_table_and_training_leaves_the_read_tables_fixed(
    input_embedding: str, output_embedding: str, fields: dict[str, Any]
) -> None:
    torch.manual_seed(0)
    table, output_table = torch.randn(V, H if input_embedding == 'static_direct' else D), torch.randn(V, D_OUT)
    separate = 'output_embedding_size' in fields
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=H if input_embedding == 'static_direct' else D,
        input_embedding=input_embedding,
        output_embedding=output_embedding,
        text_config=gpt2(),
        **fields,
    )
    model = StaticLMForCausalLM(config, table, **({'output_static_table': output_table} if separate else {}))

    if INPUT_EMBEDDINGS[input_embedding].table is TableUse.INIT:
        assert torch.equal(model.model.input_embedding.get_parameter('rows_table'), table)
    if OUTPUT_EMBEDDINGS[output_embedding].table is TableUse.INIT:
        assert torch.equal(model.lm_head.rows_table, output_table if separate else table)
    held = {name: t.detach().clone() for name, t in frozen_tables(model).items()}
    train_steps(model, steps=1)
    assert all(torch.equal(t, held[name]) for name, t in frozen_tables(model).items())


def test_default_transformer_is_gpt2s_own_without_its_token_table() -> None:
    text = StaticLMConfig().get_text_config()
    assert isinstance(text, GPT2Config)
    assert text.to_dict() == GPT2Config(vocab_size=1, bos_token_id=None, eos_token_id=None).to_dict()


@pytest.mark.parametrize('input_embedding', sorted(INPUT_EMBEDDINGS))
def test_loss_is_mean_cross_entropy_of_the_next_token(input_embedding: str) -> None:
    model = make_model(input_embedding)
    x = torch.randint(0, V, (3, T))
    with torch.no_grad():
        out = model(x, labels=x)
    assert out.logits is not None and out.loss is not None
    assert out.logits.shape == (3, T, V)
    torch.testing.assert_close(out.loss, F.cross_entropy(out.logits[:, :-1].reshape(-1, V), x[:, 1:].reshape(-1)))


@pytest.mark.parametrize('input_embedding', sorted(INPUT_EMBEDDINGS))
@pytest.mark.parametrize('num_hidden_layers', [0, 2])
def test_logits_do_not_depend_on_later_tokens(input_embedding: str, num_hidden_layers: int) -> None:
    model = make_model(input_embedding, num_hidden_layers)
    x = torch.randint(0, V, (2, T))
    changed = x.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % V

    a, b = logits(model, x), logits(model, changed)

    torch.testing.assert_close(a[:, :3], b[:, :3])
    assert not torch.allclose(a[:, 3:], b[:, 3:])


@pytest.mark.parametrize('input_embedding', STATIC_INPUTS)
def test_static_inputs_read_the_table(input_embedding: str) -> None:
    table = torch.randn(V, D)
    x = torch.randint(0, V, (2, T))
    shuffled = table.flip(0)  # same rows, given to other tokens
    assert not torch.allclose(
        logits(make_model(input_embedding, table=table), x), logits(make_model(input_embedding, table=shuffled), x)
    )


@pytest.mark.parametrize('input_embedding', ['learned', 'small_only'])
def test_learned_inputs_ignore_the_table(input_embedding: str) -> None:
    x = torch.randint(0, V, (2, T))
    table = torch.randn(V, D)
    torch.testing.assert_close(
        logits(make_model(input_embedding, table=table), x), logits(make_model(input_embedding, table=-table), x)
    )


def test_static_unit_is_static_on_rows_of_length_one() -> None:
    table = torch.randn(V, D)
    x = torch.randint(0, V, (2, T))
    unit = make_model('static_unit', table=table)
    scaled = make_model('static', table=F.normalize(table, dim=1))
    scaled.load_state_dict(unit.state_dict() | {'model.static_table': scaled.static_table})
    torch.testing.assert_close(logits(unit, x), logits(scaled, x))


def test_token_type_ids_are_not_read() -> None:
    model = make_model('static')
    x = torch.randint(0, V, (2, T))
    torch.testing.assert_close(logits(model, x, token_type_ids=torch.ones_like(x)), logits(model, x), rtol=0, atol=0)


@pytest.mark.parametrize('input_embedding', STATIC_INPUTS)
def test_training_leaves_the_static_table_fixed(input_embedding: str) -> None:
    model = make_model(input_embedding)
    stored = frozen_tables(model)['model.static_table']
    table = stored.detach().clone()
    train_steps(model)

    assert not stored.requires_grad and stored.grad is None
    assert torch.equal(stored, table)


def test_a_seeded_training_run_lowers_the_loss() -> None:
    losses = train_steps(make_model('static_small', num_hidden_layers=2), steps=30, lr=1e-2)
    assert losses[-1] < 0.5 * losses[0]


@pytest.mark.parametrize('input_embedding', sorted(INPUT_EMBEDDINGS))
def test_save_and_load_keep_logits(tmp_path: Path, input_embedding: str) -> None:
    model = make_model(input_embedding)
    x = torch.randint(0, V, (2, T))
    model.save_pretrained(tmp_path)

    loaded = StaticLMForCausalLM.from_pretrained(tmp_path).eval()
    auto_lm = AutoModelForCausalLM.from_pretrained(tmp_path).eval()

    assert isinstance(AutoConfig.from_pretrained(tmp_path), StaticLMConfig)
    assert isinstance(auto_lm, StaticLMForCausalLM)
    expected = logits(model, x)
    for other in (loaded, auto_lm):
        assert frozen_tables(other).keys() == frozen_tables(model).keys()
        assert all(torch.equal(t, model.get_buffer(name)) for name, t in frozen_tables(other).items())
        torch.testing.assert_close(logits(other, x), expected, rtol=0, atol=0)


def test_auto_model_gives_the_headless_model_of_a_language_model_checkpoint(tmp_path: Path) -> None:
    model = make_model('static_small', num_hidden_layers=2)
    x = torch.randint(0, V, (2, T))
    model.save_pretrained(tmp_path)

    body = AutoModel.from_pretrained(tmp_path).eval()

    assert type(body) is StaticLMModel
    table = frozen_tables(body)['static_table']
    assert torch.equal(table, frozen_tables(model)['model.static_table'])
    with torch.no_grad():
        states = body(x).last_hidden_state
        torch.testing.assert_close(model.lm_head(states, table), logits(model, x), rtol=0, atol=0)


def test_tokenizer_saved_with_the_model_loads_with_its_special_tokens(tmp_path: Path) -> None:
    # The layout of the minishlab/potion-base-8M vocabulary: [PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3, [MASK]=4.
    vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'the', 'cat', 'sat']
    tokenizer = BertTokenizer(vocab={token: i for i, token in enumerate(vocab)})
    StaticLMForCausalLM(make_config('static'), torch.randn(V, D)).save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)

    loaded = AutoTokenizer.from_pretrained(tmp_path)

    assert isinstance(AutoConfig.from_pretrained(tmp_path), StaticLMConfig)
    ids = {name: getattr(loaded, f'{name}_token_id') for name in ('pad', 'unk', 'cls', 'sep', 'mask')}
    assert ids == {'pad': 0, 'unk': 1, 'cls': 2, 'sep': 3, 'mask': 4}
    assert loaded('the cat sat')['input_ids'] == tokenizer('the cat sat')['input_ids'] == [2, 5, 6, 7, 3]
    model = AutoModelForCausalLM.from_pretrained(tmp_path)
    assert isinstance(model, StaticLMForCausalLM)
    # The tokenizer's output includes token_type_ids, which generate must accept.
    prompt = loaded('the cat sat', add_special_tokens=False, return_tensors='pt')
    assert 'token_type_ids' in prompt
    assert model.generate(**prompt, max_new_tokens=2, do_sample=False).shape == (1, 5)


def test_cache_gives_the_logits_of_a_full_pass() -> None:
    model = make_model('static_small', num_hidden_layers=2)
    x = torch.randint(0, V, (2, T))
    with torch.no_grad():
        prefix = model(x[:, :-1], use_cache=True)
        assert prefix.cache is not None
        step = model(x[:, -1:], cache=prefix.cache).logits
    assert step is not None
    torch.testing.assert_close(step[:, -1], logits(model, x)[:, -1])


def test_a_forward_with_labels_builds_no_cache_unless_asked() -> None:
    model = make_model(num_hidden_layers=2).train()
    x = torch.randint(0, V, (2, T))
    assert model.config.get_text_config().use_cache

    trained, cached = model(x, labels=x), model(x, labels=x, use_cache=True)

    assert trained.cache is None and cached.cache is not None and model(x).cache is not None
    assert torch.equal(trained.logits, cached.logits) and torch.equal(trained.loss, cached.loss)
    params = [p for p in model.parameters() if p.requires_grad]
    assert all(map(torch.equal, torch.autograd.grad(trained.loss, params), torch.autograd.grad(cached.loss, params)))


@pytest.mark.parametrize('output_embedding', sorted(OUTPUTS))
@pytest.mark.parametrize('do_sample', [False, True])
def test_generate_gives_the_same_tokens_with_and_without_the_cache(do_sample: bool, output_embedding: str) -> None:
    model = make_output_model(output_embedding, num_hidden_layers=2)
    prompt = torch.randint(0, V, (3, 2))

    tokens = {}
    for use_cache in (True, False):
        torch.manual_seed(0)
        tokens[use_cache] = model.generate(prompt, max_new_tokens=10, do_sample=do_sample, use_cache=use_cache)

    assert tokens[True].shape == (3, 12) and torch.equal(tokens[True], tokens[False])


def test_inputs_beyond_the_transformers_positions_are_refused() -> None:
    model = make_model()  # n_positions=16
    x = torch.randint(0, V, (2, 17))
    logits(model, x[:, :16])
    with pytest.raises(ValueError, match='needs 17 positions, but the Transformer has max_position_embeddings=16'):
        logits(model, x)
    with torch.no_grad():
        cache = model(x[:, :16], use_cache=True).cache
        with pytest.raises(ValueError, match='needs 17 positions'):
            model(x[:, 16:], cache=cache)


@pytest.mark.parametrize('use_cache', [True, False])
def test_generate_stops_at_the_transformers_positions(use_cache: bool) -> None:
    model = make_model()  # n_positions=16
    prompt = torch.randint(0, V, (1, 1))
    # The last token is drawn from position 15 and never read back, so 17 tokens fit.
    assert model.generate(prompt, max_new_tokens=16, do_sample=False, use_cache=use_cache).shape == (1, 17)
    with pytest.raises(ValueError, match='needs 17 positions'):
        model.generate(prompt, max_new_tokens=17, do_sample=False, use_cache=use_cache)


def test_generate_from_a_left_padded_prompt_ignores_the_padding() -> None:
    model = make_model('static', num_hidden_layers=2)
    prompt = torch.randint(1, V, (1, 4))
    padded = torch.cat([torch.zeros(1, 3, dtype=torch.long), prompt], dim=1)
    mask = torch.cat([torch.zeros(1, 3, dtype=torch.long), torch.ones(1, 4, dtype=torch.long)], dim=1)

    alone = model.generate(prompt, max_new_tokens=6, do_sample=False)
    batched = model.generate(padded, attention_mask=mask, max_new_tokens=6, do_sample=False)

    assert torch.equal(batched[:, 3:], alone)


def test_greedy_generate_equals_a_manual_argmax_loop() -> None:
    model = make_model(num_hidden_layers=2)
    prompt = torch.randint(0, V, (3, 2))

    tokens = model.generate(prompt, max_new_tokens=T - 2, do_sample=False)

    expected = prompt
    for _ in range(T - 2):
        scores = logits(model, expected)[:, -1]
        expected = torch.cat([expected, scores.argmax(dim=-1, keepdim=True)], dim=1)
    assert torch.equal(tokens, expected)


@pytest.mark.parametrize('temperature', [1.0, 0.7])
def test_sampling_generate_draws_each_token_from_the_full_softmax_at_the_temperature(temperature: float) -> None:
    # More tokens than transformers' default top_k=50, so a truncated distribution would draw other tokens.
    vocab_size = 97
    torch.manual_seed(0)
    config = StaticLMConfig(vocab_size=vocab_size, embedding_size=D, text_config=gpt2(num_hidden_layers=2))
    model = StaticLMForCausalLM(config, torch.randn(vocab_size, D)).eval()
    prompt = torch.randint(0, vocab_size, (3, 2))

    torch.manual_seed(0)
    tokens = model.generate(prompt, max_new_tokens=T - 2, do_sample=True, temperature=temperature, top_k=0)

    torch.manual_seed(0)
    expected = prompt
    for _ in range(T - 2):
        scores = logits(model, expected)[:, -1]
        drawn = torch.multinomial(torch.softmax(scores / temperature, dim=-1), 1)
        expected = torch.cat([expected, drawn], dim=1)
    assert torch.equal(tokens, expected)


@pytest.mark.parametrize('output_embedding', sorted(OUTPUTS))
def test_activation_checkpointing_keeps_loss_and_gradients(output_embedding: str) -> None:
    x = torch.randint(0, V, (2, T))
    grads = []
    for checkpointing in (False, True):
        model = make_output_model(output_embedding, num_hidden_layers=2).train()
        if checkpointing:
            model.activation_checkpointing_enable()
        loss = model(x, labels=x).loss
        assert loss is not None
        loss.backward()
        grads.append({name: p.grad for name, p in model.named_parameters() if p.requires_grad})
    for name, grad in grads[0].items():
        torch.testing.assert_close(grads[1][name], grad, msg=name)


def _saved_for_backward(model: StaticLMForCausalLM, x: torch.Tensor) -> int:
    """Bytes of the tensors the forward pass keeps for backward, each storage counted once."""
    storages: dict[int, int] = {}

    def keep(tensor: torch.Tensor) -> torch.Tensor:
        storages[tensor.untyped_storage().data_ptr()] = tensor.untyped_storage().nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(keep, lambda tensor: tensor):
        model.model(x).last_hidden_state.sum().backward()
    return sum(storages.values())


def test_checkpointing_every_other_block_keeps_about_half_the_bodys_activations() -> None:
    x = torch.randint(0, V, (2, 16))
    saved = {}
    for every in (None, 2, 1):
        model = make_model('static_small', num_hidden_layers=4).train()
        if every is not None:
            model.activation_checkpointing_enable(every_n_layers=every)
            assert [block.gradient_checkpointing for block in model.model.text_model.h] == [
                i % every == 0 for i in range(4)
            ]
        saved[every] = _saved_for_backward(model, x)
    # A checkpointed block keeps only its input, which the block before it keeps anyway when it is not
    # checkpointed, so every other block saves a little over half of what every block saves (0.55 at 4 x 256 and
    # 8 x 512 with blocks of 512 tokens).
    assert saved[None] > saved[2] > saved[1]
    assert 0.45 < (saved[None] - saved[2]) / (saved[None] - saved[1]) < 0.6


def test_bert_body_ignores_padding_and_attends_both_ways() -> None:
    torch.manual_seed(0)
    model = StaticLMModel(make_config('static', text_config=BERT), torch.randn(V, D)).eval()
    x = torch.randint(0, V, (2, T))
    padded = x.clone()
    padded[:, 4:] = (padded[:, 4:] + 1) % V
    mask = torch.tensor([[1, 1, 1, 1, 0, 0]] * 2)

    with torch.no_grad():
        a = model(x, attention_mask=mask).last_hidden_state
        b = model(padded, attention_mask=mask).last_hidden_state
        full = model(x).last_hidden_state
        later_changed = model(padded).last_hidden_state

    torch.testing.assert_close(a[:, :4], b[:, :4])
    assert not torch.allclose(full[:, 0], later_changed[:, 0])


def test_static_init_starts_as_static_and_then_trains_its_own_rows() -> None:
    table = torch.randn(V, D)
    x = torch.randint(0, V, (2, T))
    fixed = make_model('static', table=table)
    trained = make_model('static_init', table=table)
    trained.load_state_dict(fixed.state_dict(), strict=False)

    # Same computation before any update: the two differ only in whether the rows receive gradients.
    torch.testing.assert_close(logits(trained, x), logits(fixed, x), rtol=0, atol=0)

    train_steps(trained)
    rows = trained.model.input_embedding.rows_table
    assert isinstance(rows, torch.nn.Parameter)
    assert rows.requires_grad and not torch.equal(rows, table)
    assert not frozen_tables(trained)


def test_static_output_scores_against_the_fixed_rows() -> None:
    table = torch.randn(V, D)
    x = torch.randint(0, V, (2, T))
    model = make_model('learned', table=table, output_embedding='static')
    head = model.lm_head
    assert isinstance(head, ProjectedOutput)
    with torch.no_grad():
        head.bias.normal_()
        expected = head.proj(model.model(x).last_hidden_state) @ table.T + head.bias

    torch.testing.assert_close(logits(model, x), expected)

    train_steps(model)
    assert torch.equal(frozen_tables(model)['model.static_table'], table)
    assert not torch.allclose(logits(model, x), expected)


@pytest.mark.parametrize(
    ('input_embedding', 'output_embedding', 'trained'),
    [
        # W_e VH, lm_head VH + V
        ('learned', 'learned', V * H + V * H + V),
        # P (DH + H); lm_head
        ('static', 'learned', D * H + H + V * H + V),
        ('static_init', 'learned', V * D + D * H + H + V * H + V),
        # proj (HD + D), bias V
        ('learned', 'static', V * H + H * D + D + V),
        ('static', 'static', D * H + H + H * D + D + V),
        ('static_init', 'static', V * D + D * H + H + H * D + D + V),
    ],
)
def test_trained_parameter_counts(input_embedding: str, output_embedding: str, trained: int) -> None:
    model = make_model(input_embedding, output_embedding=output_embedding)
    text_model = sum(p.numel() for p in model.model.text_model.parameters())
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) - text_model == trained


@pytest.mark.parametrize(
    ('output_embedding', 'trained', 'frozen', 'macs'),
    [
        # lm_head VH + V; H x V multiply-accumulates per token
        ('learned', V * H + V, 0, H * V),
        # proj (H x width + width), bias V, learned rows; the projection, then a width x V product
        ('static', H * D + D + V, V * D, H * D + D * V),
        ('static_small', H * (D + S) + D + S + V + V * S, V * D, H * (D + S) + (D + S) * V),
        ('static_init', H * D + D + V + V * D, 0, H * D + D * V),
        ('small_only', H * S + S + V + V * S, 0, H * S + S * V),
        ('static_2nd_table', H * D_OUT + D_OUT + V, V * D_OUT, H * D_OUT + D_OUT * V),
        (
            'static_small_2nd_table',
            H * (D_OUT + S) + D_OUT + S + V + V * S,
            V * D_OUT,
            H * (D_OUT + S) + (D_OUT + S) * V,
        ),
        ('static_init_2nd_table', H * D_OUT + D_OUT + V + V * D_OUT, 0, H * D_OUT + D_OUT * V),
        # Rows scaled to length 1 cost what the stored rows cost.
        ('static_unit', H * D + D + V, V * D, H * D + D * V),
        (
            'static_small_unit_2nd_table',
            H * (D_OUT + S) + D_OUT + S + V + V * S,
            V * D_OUT,
            H * (D_OUT + S) + (D_OUT + S) * V,
        ),
    ],
)
def test_output_cost_counts_the_output_layer(output_embedding: str, trained: int, frozen: int, macs: int) -> None:
    model = make_output_model(output_embedding)
    body = sum(p.numel() for p in model.model.parameters() if p.requires_grad)

    assert sum(p.numel() for p in model.parameters() if p.requires_grad) - body == trained
    assert tuple(model.output_cost()) == (trained, frozen, macs)
    table = model.output_table
    assert (table is not None) == (OUTPUT_EMBEDDINGS[model.config.output_embedding].table is TableUse.READ)
    assert table is None or table.shape == (V, D_OUT if 'output_embedding_size' in OUTPUTS[output_embedding] else D)


@pytest.mark.parametrize('input_embedding', ['static', 'static_init'])
def test_loaded_static_output_model_keeps_logits_and_which_rows_train(tmp_path: Path, input_embedding: str) -> None:
    model = make_model(input_embedding, output_embedding='static')
    train_steps(model)
    x = torch.randint(0, V, (2, T))
    model.save_pretrained(tmp_path)

    loaded = AutoModelForCausalLM.from_pretrained(tmp_path).eval()

    torch.testing.assert_close(logits(loaded, x), logits(model, x), rtol=0, atol=0)
    assert not loaded.static_table.requires_grad
    assert (input_embedding == 'static_init') == (loaded.model.input_embedding.rows_table is not None)
    if input_embedding == 'static_init':
        assert loaded.model.input_embedding.rows_table.requires_grad


def test_config_rejects_unknown_embeddings() -> None:
    with pytest.raises(StrictDataclassClassValidationError):
        StaticLMConfig(input_embedding='frozen')
    with pytest.raises(StrictDataclassClassValidationError):
        StaticLMConfig(output_embedding='frozen')


def test_config_rejects_transformer_fields_outside_text_config() -> None:
    with pytest.raises(StrictDataclassClassValidationError, match='belong in text_config'):
        AutoConfig.for_model('static_lm', num_hidden_layers=4)


def test_config_needs_the_model_type_of_a_text_config_dict() -> None:
    text_config = {name: value for name, value in gpt2().items() if name != 'model_type'}
    with pytest.raises(ValueError, match='text_config needs a model_type'):
        StaticLMConfig(text_config=text_config)


@pytest.mark.parametrize(
    ('text_config', 'unstated'),
    [
        ({'model_type': 'gpt2', 'n_embd': H, 'n_head': 2}, ['resid_pdrop', 'embd_pdrop', 'attn_pdrop']),
        ({name: value for name, value in gpt2().items() if name != 'attn_pdrop'}, ['attn_pdrop']),
        ({name: value for name, value in BERT.items() if name != 'hidden_dropout_prob'}, ['hidden_dropout_prob']),
    ],
)
def test_config_refuses_a_text_config_dict_that_leaves_dropout_to_the_library(
    text_config: dict[str, Any], unstated: list[str]
) -> None:
    with pytest.raises(ValueError, match='leaves out dropout fields') as error:
        StaticLMConfig(text_config=text_config)
    assert all(f"'{name}': 0.1" in str(error.value) for name in unstated)


def test_config_takes_the_dropout_a_text_config_dict_states() -> None:
    config = StaticLMConfig(text_config=gpt2() | {'resid_pdrop': 0.2})
    text_config = config.get_text_config()
    assert (text_config.resid_pdrop, text_config.embd_pdrop, text_config.attn_pdrop) == (0.2, 0.0, 0.0)


def test_sentence_transformers_encodes_with_mean_pooling(tmp_path: Path) -> None:
    modules = pytest.importorskip('sentence_transformers.sentence_transformer.modules')
    from sentence_transformers import SentenceTransformer

    vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'the', 'cat', 'sat', 'a', 'dog']
    tokenizer = BertTokenizer(vocab={token: i for i, token in enumerate(vocab)})
    torch.manual_seed(0)
    model = StaticLMModel(make_config('static', text_config=BERT), torch.randn(V, D)).eval()
    model.save_pretrained(tmp_path / 'm')
    tokenizer.save_pretrained(tmp_path / 'm')
    encoder = SentenceTransformer(modules=[modules.Transformer(str(tmp_path / 'm')), modules.Pooling(H, 'mean')])
    sentences = ['the cat sat', 'a dog']

    embeddings = encoder.encode(sentences)
    encoder.save(str(tmp_path / 'st'))
    reloaded = SentenceTransformer(str(tmp_path / 'st')).encode(sentences)

    batch = tokenizer(sentences, padding=True, return_tensors='pt')
    mask = batch['attention_mask'][..., None]
    with torch.no_grad():
        states = model(batch['input_ids'], attention_mask=batch['attention_mask']).last_hidden_state
    np.testing.assert_allclose(embeddings, ((states * mask).sum(1) / mask.sum(1)).numpy(), rtol=0, atol=1e-6)
    np.testing.assert_allclose(reloaded, embeddings, rtol=0, atol=1e-6)


@pytest.mark.parametrize('output_embedding', sorted(OUTPUTS))
def test_every_output_layer_scores_the_next_token(output_embedding: str) -> None:
    model = make_output_model(output_embedding)
    x = torch.randint(0, V, (3, T))
    with torch.no_grad():
        out = model(x, labels=x)
    assert out.logits is not None and out.loss is not None
    assert out.logits.shape == (3, T, V)
    torch.testing.assert_close(out.loss, F.cross_entropy(out.logits[:, :-1].reshape(-1, V), x[:, 1:].reshape(-1)))


@pytest.mark.parametrize('output_embedding', NEW_OUTPUTS)
def test_a_seeded_training_run_lowers_the_loss_with_each_output_layer(output_embedding: str) -> None:
    losses = train_steps(make_output_model(output_embedding, num_hidden_layers=2), steps=30, lr=1e-2)
    assert losses[-1] < 0.5 * losses[0]


@pytest.mark.parametrize('output_embedding', sorted(OUTPUTS))
def test_output_layers_keep_the_tables_frozen_through_init_training_and_loading(
    tmp_path: Path, output_embedding: str
) -> None:
    model = make_output_model(output_embedding)
    frozen = {name: t.detach().clone() for name, t in frozen_tables(model).items()}
    # Initialization leaves the given tables alone: make_output_model draws the output table, then the input one.
    torch.manual_seed(0)
    if 'output_embedding_size' in OUTPUTS[output_embedding]:
        output_table = torch.randn(V, D_OUT)
        assert 'output_static_table' not in frozen or frozen['output_static_table'].equal(output_table)
    assert frozen['model.static_table'].equal(torch.randn(V, D))
    train_steps(model)
    x = torch.randint(0, V, (2, T))
    model.save_pretrained(tmp_path)

    loaded = AutoModelForCausalLM.from_pretrained(tmp_path).eval()

    torch.testing.assert_close(logits(loaded, x), logits(model, x), rtol=0, atol=0)
    assert loaded.state_dict().keys() == model.state_dict().keys()
    for other in (model, loaded):
        tables = frozen_tables(other)
        assert tables.keys() == frozen.keys()
        assert all(t.equal(frozen[name]) for name, t in tables.items())
    train_steps(loaded)
    assert all(t.equal(frozen[name]) for name, t in frozen_tables(loaded).items())


def test_without_a_separate_table_the_output_reads_the_input_table_and_adds_no_key() -> None:
    model = make_output_model('static')
    assert 'output_static_table' not in model.state_dict()
    assert sorted(name for name in model.state_dict() if name.startswith('lm_head.')) == [
        'lm_head.bias',
        'lm_head.proj.bias',
        'lm_head.proj.weight',
    ]
    assert model.output_table is model.static_table


@pytest.mark.parametrize('output_embedding', ['static_2nd_table', 'static_small_2nd_table', 'static_init_2nd_table'])
def test_a_separate_output_table_serves_the_output_and_not_the_input(output_embedding: str) -> None:
    model = make_output_model(output_embedding)
    x = torch.randint(0, V, (2, T))
    before = logits(model, x)
    head = model.lm_head
    assert isinstance(head, ProjectedOutput)
    # static_init reads its copy of the rows, made when the model was built, and holds no separate table.
    rows = frozen_tables(model)['output_static_table'] if head.rows_table is None else head.rows_table
    with torch.no_grad():
        states = model.model(x).last_hidden_state
        rows.copy_(rows.flip(0))

    assert rows.shape == (V, D_OUT)
    if head.rows_table is None:
        assert model.output_table is model.output_static_table
    with torch.no_grad():
        torch.testing.assert_close(model.model(x).last_hidden_state, states, rtol=0, atol=0)
    assert not torch.allclose(logits(model, x), before)


def test_auto_model_reads_the_body_of_a_checkpoint_with_a_separate_output_table(tmp_path: Path) -> None:
    model = make_output_model('static_small_2nd_table')
    x = torch.randint(0, V, (2, T))
    model.save_pretrained(tmp_path)

    body = AutoModel.from_pretrained(tmp_path).eval()

    assert type(body) is StaticLMModel and not hasattr(body, 'output_static_table')
    with torch.no_grad():
        torch.testing.assert_close(body(x).last_hidden_state, model.model(x).last_hidden_state, rtol=0, atol=0)


@pytest.mark.parametrize('output_loading_info', [False, True])
def test_a_body_checkpoint_does_not_load_into_a_model_with_a_separate_output_table(
    tmp_path: Path, output_loading_info: bool
) -> None:
    # The body's config states output_embedding_size, but its weights hold no output table to score against.
    make_output_model('static_2nd_table').model.save_pretrained(tmp_path)

    with pytest.raises(ValueError, match=r"has no \['output_static_table'\].*save_pretrained of the whole model"):
        StaticLMForCausalLM.from_pretrained(tmp_path, output_loading_info=output_loading_info)


def test_a_checkpoint_without_the_input_table_is_refused_without_the_hint_for_a_body(tmp_path: Path) -> None:
    model = make_output_model('static')
    model.save_pretrained(tmp_path)
    weights = load_file(tmp_path / 'model.safetensors')
    del weights['model.static_table']
    save_file(weights, tmp_path / 'model.safetensors', metadata={'format': 'pt'})

    with pytest.raises(ValueError, match=r"has no \['model.static_table'\]") as error:
        StaticLMForCausalLM.from_pretrained(tmp_path)
    assert 'output_static_table' not in str(error.value)


def test_a_table_of_another_shape_is_refused_even_when_mismatched_sizes_are_ignored(tmp_path: Path) -> None:
    make_output_model('static').save_pretrained(tmp_path)
    wider = make_config(input_embedding='static_small', output_embedding='static')
    wider.embedding_size = D + 1

    # transformers would leave the table at zero and report it as reinitialized.
    with pytest.raises(ValueError, match=r"has no \['model.static_table'\] of the shape"):
        StaticLMForCausalLM.from_pretrained(tmp_path, config=wider, ignore_mismatched_sizes=True)


@pytest.mark.parametrize('output_loading_info', [False, True])
def test_from_pretrained_returns_what_transformers_returns(tmp_path: Path, output_loading_info: bool) -> None:
    make_output_model('static_2nd_table').save_pretrained(tmp_path)

    loaded = StaticLMForCausalLM.from_pretrained(tmp_path, output_loading_info=output_loading_info)

    if output_loading_info:
        model, info = loaded
        assert isinstance(model, StaticLMForCausalLM) and info['missing_keys'] == set()
    else:
        assert isinstance(loaded, StaticLMForCausalLM)


def test_small_only_is_the_product_of_two_learned_matrices() -> None:
    model = make_output_model('small_only')
    x = torch.randint(0, V, (2, T))
    head = model.lm_head
    assert isinstance(head, ProjectedOutput) and head.small is not None
    with torch.no_grad():
        head.bias.normal_()
        h = model.model(x).last_hidden_state
        expected = (h @ head.proj.weight.T + head.proj.bias) @ head.small.T + head.bias
        # No static table is read: the rows of small_only are learned.
        torch.testing.assert_close(head(h, None), expected)

    torch.testing.assert_close(logits(model, x), expected)
    assert head.proj.weight.shape == (S, H) and head.small.shape == (V, S)


@pytest.mark.parametrize('output_embedding', ['static_small', 'static_small_2nd_table'])
def test_static_small_scores_against_the_fixed_rows_beside_a_learned_table(output_embedding: str) -> None:
    model = make_output_model(output_embedding)
    x = torch.randint(0, V, (2, T))
    head = model.lm_head
    assert isinstance(head, ProjectedOutput) and head.small is not None
    with torch.no_grad():
        head.bias.normal_()
        # Each half of a row carries half of the length of a static row: the static half is scaled by 1 / sqrt(2).
        rows = torch.cat([read_rows(model) / 2**0.5, head.small], dim=1)
        expected = head.proj(model.model(x).last_hidden_state) @ rows.T + head.bias

    torch.testing.assert_close(logits(model, x), expected)
    train_steps(model)
    assert not torch.allclose(rows[:, -S:], head.small)  # the learned table trains


@pytest.mark.parametrize('autocast', [False, True])
def test_static_small_logits_and_gradients_are_those_of_the_two_products_added(autocast: bool) -> None:
    model = make_output_model('static_small').train()
    x = torch.randint(0, V, (4, T))
    head = model.lm_head
    assert isinstance(head, ProjectedOutput) and head.small is not None
    with torch.no_grad():
        head.bias.normal_()
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=autocast):
        hidden = model.model(x).last_hidden_state
        actual = head(hidden, model.output_table)
        z_rows, z_small = head.proj(hidden).split([D, S], dim=-1)
        rows = model.output_table.to(z_rows.dtype)
        expected = F.linear(z_rows * 2**-0.5, rows, head.bias) + F.linear(z_small, head.small)

    params = [p for p in model.parameters() if p.requires_grad]
    gradients = torch.autograd.grad(actual.float().square().mean(), params, retain_graph=True)
    assert torch.equal(actual, expected)
    assert all(map(torch.equal, gradients, torch.autograd.grad(expected.float().square().mean(), params)))


@pytest.mark.parametrize('output_embedding', UNIT_OUTPUTS)
def test_output_static_unit_scores_against_the_fixed_rows_scaled_to_length_one(output_embedding: str) -> None:
    model = make_output_model(output_embedding)
    separate = 'output_embedding_size' in OUTPUTS[output_embedding]
    stored = frozen_tables(model)['output_static_table' if separate else 'model.static_table']
    stored_before = stored.detach().clone()
    x = torch.randint(0, V, (2, T))
    head = model.lm_head
    assert isinstance(head, ProjectedOutput)
    with torch.no_grad():
        head.bias.normal_()
        unit = stored / stored.norm(dim=1, keepdim=True).clamp_min(1e-12)
        z = head.proj(model.model(x).last_hidden_state)
        if head.small is None:
            expected = z @ unit.T + head.bias
        else:
            # static_small scales the static half by 1 / sqrt(2) after the rows are scaled to length 1.
            z_rows, z_small = z.split([unit.shape[1], S], dim=-1)
            expected = z_rows / 2**0.5 @ unit.T + z_small @ head.small.T + head.bias

    torch.testing.assert_close(read_rows(model).norm(dim=1), torch.ones(V))
    torch.testing.assert_close(logits(model, x), expected)
    # The rows are scaled once, when the model is built: the logits are those of scaling them at every forward pass.
    with torch.no_grad():
        states = model.model(x).last_hidden_state
        assert torch.equal(head(states, model.output_table), head(states, F.normalize(stored, dim=-1)))

    train_steps(model)
    assert torch.equal(stored, stored_before)
    assert torch.equal(read_rows(model), F.normalize(stored, dim=-1)) and not read_rows(model).requires_grad


def test_output_static_unit_adds_no_key_so_a_checkpoint_loads_with_or_without_it(tmp_path: Path) -> None:
    model = make_output_model('static_small')
    model.save_pretrained(tmp_path)
    x = torch.randint(0, V, (2, T))

    unit = StaticLMForCausalLM.from_pretrained(tmp_path, output_static_unit=True).eval()

    assert unit.state_dict().keys() == model.state_dict().keys()
    assert torch.equal(unit.output_table, F.normalize(frozen_tables(model)['model.static_table'], dim=-1))
    with torch.no_grad():
        states = model.model(x).last_hidden_state
        torch.testing.assert_close(logits(unit, x), model.lm_head(states, unit.output_table), rtol=0, atol=0)
    unit.save_pretrained(tmp_path / 'unit')
    reloaded = StaticLMForCausalLM.from_pretrained(tmp_path / 'unit').eval()
    assert reloaded.config.output_static_unit
    torch.testing.assert_close(logits(reloaded, x), logits(unit, x), rtol=0, atol=0)


@pytest.mark.parametrize('output_embedding', ['static_unit', 'static_small_unit_2nd_table'])
def test_load_state_dict_scales_the_rows_it_loads(output_embedding: str) -> None:
    model = make_output_model(output_embedding)
    x = torch.randint(0, V, (2, T))
    assert isinstance(model.config, StaticLMConfig)
    # Built without tables, as for loading weights afterwards: the tables and the scaled rows start at zero.
    empty = StaticLMForCausalLM(model.config).eval()

    empty.load_state_dict(model.state_dict())

    stored = empty.output_static_table if '2nd_table' in output_embedding else empty.static_table
    assert torch.equal(empty.output_table, F.normalize(stored, dim=-1))
    torch.testing.assert_close(logits(empty, x), logits(model, x), rtol=0, atol=0)


@pytest.mark.parametrize('output_embedding', ['learned', 'static_init', 'small_only'])
def test_a_model_refuses_output_static_unit_that_bypassed_the_config_check(
    tmp_path: Path, output_embedding: str
) -> None:
    model = make_output_model(output_embedding)
    model.save_pretrained(tmp_path)
    # from_pretrained sets keyword arguments on the loaded config without running its checks.
    with pytest.raises(ValueError, match='output_static_unit scales the fixed'):
        StaticLMForCausalLM.from_pretrained(tmp_path, output_static_unit=True)
    config = model.config
    assert isinstance(config, StaticLMConfig)
    config.output_static_unit = True
    with pytest.raises(ValueError, match='output_static_unit scales the fixed'):
        StaticLMForCausalLM(config, torch.randn(V, D))


def test_a_unit_checkpoint_loads_as_staticlms_eval_loads_it(tmp_path: Path) -> None:
    model = make_output_model('static_small_unit_2nd_table')
    model.save_pretrained(tmp_path)
    x = torch.randint(0, V, (2, T))

    loaded = AutoModelForCausalLM.from_pretrained(
        tmp_path, config=AutoConfig.from_pretrained(tmp_path), device_map='cpu'
    ).eval()

    assert torch.equal(loaded.output_table, F.normalize(loaded.output_static_table, dim=-1))
    torch.testing.assert_close(logits(loaded, x), logits(model, x), rtol=0, atol=0)


def test_a_row_of_length_zero_scores_its_bias_alone() -> None:
    table = torch.randn(V, D)
    table[3] = 0
    model = make_output_model('static_unit', table=table)
    x = torch.randint(0, V, (2, T))
    head = model.lm_head
    assert isinstance(head, ProjectedOutput)
    with torch.no_grad():
        head.bias.normal_()

    assert torch.equal(read_rows(model)[3], torch.zeros(D))
    out = logits(model, x)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[..., 3], head.bias[3].expand(2, T))


@pytest.mark.parametrize('output_embedding', ['static_unit', 'static_unit_2nd_table'])
def test_ddp_does_not_broadcast_the_static_tables(tmp_path: Path, output_embedding: str) -> None:
    model = make_output_model(output_embedding)
    tables = {'model.static_table', 'output_unit_table'} | (
        {'output_static_table'} if '2nd_table' in output_embedding else set()
    )
    torch.distributed.init_process_group('gloo', init_method=f'file://{tmp_path / "store"}', rank=0, world_size=1)
    try:
        # Every rank holds the same frozen tables and fills the unit rows from them; the parameters are synchronized
        # as before.
        for module, held in ((model, tables), (model.model, {'static_table'})):
            ddp = torch.nn.parallel.DistributedDataParallel(module)
            assert held <= dict(module.named_buffers()).keys()
            assert not held & ddp.named_module_buffers.keys()
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize('output_embedding', ['static_init', 'static_init_2nd_table'])
def test_static_init_output_starts_as_static_and_then_trains_its_own_rows(output_embedding: str) -> None:
    trained = make_output_model(output_embedding)
    fixed = make_output_model(output_embedding.replace('static_init', 'static'))
    fixed.load_state_dict(trained.state_dict(), strict=False)
    x = torch.randint(0, V, (2, T))

    # Same computation before any update: the two differ only in whether the rows receive gradients.
    torch.testing.assert_close(logits(trained, x), logits(fixed, x), rtol=0, atol=0)

    table = read_rows(fixed).detach().clone()
    train_steps(trained)
    rows = trained.lm_head.rows_table
    assert isinstance(rows, torch.nn.Parameter) and rows.requires_grad and not torch.equal(rows, table)
    # The model holds the input's table alone: the output layer reads its own rows, not a table.
    assert frozen_tables(trained).keys() == {'model.static_table'} and trained.output_table is None
    assert torch.equal(frozen_tables(trained)['model.static_table'], frozen_tables(fixed)['model.static_table'])


@pytest.mark.parametrize('output_embedding', sorted(OUTPUTS))
def test_logits_at_initialization_have_the_scale_of_the_learned_output(output_embedding: str) -> None:
    # Rows of median length 1, as load_static_table gives them, and hidden states of unit scale, as after LayerNorm.
    model = make_output_model(output_embedding)
    head = model.lm_head
    copies = [head.rows_table] if isinstance(head, ProjectedOutput) and head.rows_table is not None else []
    with torch.no_grad():
        for table in [*frozen_tables(model).values(), *copies]:
            table.copy_(table / table.norm(dim=1).median())
    learned = make_output_model('learned')
    hidden = torch.randn(256, H, generator=torch.Generator().manual_seed(1))

    def scale(m: StaticLMForCausalLM) -> float:
        with torch.no_grad():
            return m.lm_head(hidden, m.output_table).std().item()

    assert 0.5 < scale(model) / scale(learned) < 2


@pytest.mark.parametrize('output_embedding', sorted(OUTPUTS))
def test_output_layers_run_under_bf16_autocast_and_torch_compile(output_embedding: str) -> None:
    model = make_output_model(output_embedding, num_hidden_layers=2)
    x = torch.randint(0, V, (2, T))
    expected = logits(model, x)

    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        low = model(x).logits
    assert low is not None and low.dtype == torch.bfloat16
    torch.testing.assert_close(low.float(), expected, rtol=0.1, atol=0.1)

    compiled = torch.compile(model, backend='aot_eager')
    out = compiled(x, labels=x)
    assert out.loss is not None and out.logits is not None
    out.loss.backward()
    torch.testing.assert_close(out.logits, expected, rtol=1e-5, atol=1e-5)
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16], ids=str)
@pytest.mark.parametrize(
    ('input_embedding', 'output_embedding'),
    [(name, 'learned') for name in sorted(INPUT_EMBEDDINGS)] + [('static_small', name) for name in sorted(OUTPUTS)],
)
def test_a_model_loaded_in_half_precision_holds_and_runs_every_tensor_in_it(
    tmp_path: Path, input_embedding: str, output_embedding: str, dtype: torch.dtype
) -> None:
    model = make_output_model(output_embedding) if input_embedding == 'static_small' else make_model(input_embedding)
    x = torch.randint(0, V, (2, T))
    document_ids = torch.tensor([[0, 0, 0, 1, 1, 1], [0] * T])
    model.save_pretrained(tmp_path)

    for loaded in (
        StaticLMForCausalLM.from_pretrained(tmp_path, dtype=dtype),
        AutoModelForCausalLM.from_pretrained(tmp_path, dtype=dtype),
    ):
        # Parameters, the static tables and the table the output layer reads; a Transformer keeps buffers such as
        # RoPE's in float32.
        read = [t for t in [loaded.output_table] if t is not None]
        assert {t.dtype for t in [*loaded.parameters(), *frozen_tables(loaded).values(), *read]} == {dtype}
        for kwargs in ({}, {'document_ids': document_ids}):
            low = logits(loaded.eval(), x, **kwargs)
            torch.testing.assert_close(low.float(), logits(model, x, **kwargs), rtol=0.1, atol=0.1)


@pytest.mark.parametrize(
    ('fields', 'message'),
    [
        ({'output_embedding': 'static_small'}, 'needs output_small_size'),
        ({'output_embedding': 'small_only', 'output_small_size': -1}, 'needs output_small_size'),
        ({'output_embedding': 'learned', 'output_small_size': 4}, 'output_small_size applies to'),
        ({'output_embedding': 'static', 'output_small_size': 4}, 'output_small_size applies to'),
        ({'output_embedding': 'learned', 'output_embedding_size': 4}, 'reads no static rows'),
        ({'output_embedding': 'small_only', 'output_small_size': 4, 'output_embedding_size': 4}, 'reads no static'),
        ({'output_embedding': 'static', 'output_embedding_size': 0}, 'output_embedding_size must be positive'),
        ({'output_embedding': 'static', 'output_static_model_id': 'm'}, 'output_embedding_size is None'),
        ({'output_embedding': 'static', 'output_static_model_revision': 'v1'}, 'output_embedding_size is None'),
        ({'output_embedding': 'static', 'output_static_model_sha256': '0' * 64}, 'output_embedding_size is None'),
        ({'output_embedding': 'learned', 'output_static_unit': True}, 'output_static_unit scales the fixed'),
        ({'output_embedding': 'static_init', 'output_static_unit': True}, 'output_static_unit scales the fixed'),
        (
            {'output_embedding': 'small_only', 'output_small_size': 4, 'output_static_unit': True},
            'output_static_unit scales the fixed',
        ),
    ],
)
def test_config_rejects_inconsistent_output_fields(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(StrictDataclassClassValidationError, match=message):
        StaticLMConfig(**fields)


def test_config_overrides_set_the_output_layer() -> None:
    config = StaticLMConfig()
    config.update_from_string('output_embedding=small_only,output_small_size=64')
    config.validate()
    assert (config.output_embedding, config.output_small_size) == ('small_only', 64)


def test_an_output_table_must_have_the_width_the_config_states() -> None:
    config = StaticLMConfig(
        vocab_size=V, embedding_size=D, output_embedding='static', output_embedding_size=D_OUT, text_config=gpt2()
    )
    with pytest.raises(ValueError, match=r'output_static_table has shape \(23, 3\), config expects \(23, 4\)'):
        StaticLMForCausalLM(config, torch.randn(V, D), output_static_table=torch.randn(V, 3))
    with pytest.raises(ValueError, match='output_embedding_size is None'):
        StaticLMForCausalLM(make_config(output_embedding='static'), torch.randn(V, D), torch.randn(V, D_OUT))


@pytest.mark.parametrize('output_embedding', ['static_small', 'small_only'])
def test_an_output_layer_put_on_a_saved_body_starts_from_its_own_initialization(
    tmp_path: Path, output_embedding: str
) -> None:
    model = make_output_model(output_embedding)
    model.model.save_pretrained(tmp_path)

    loaded = StaticLMForCausalLM.from_pretrained(tmp_path)

    head = loaded.lm_head
    assert isinstance(head, ProjectedOutput)
    assert torch.equal(head.bias, torch.zeros(V))
    if head.small is not None:
        assert 0.5 < head.small.norm(dim=1).mean().item() < 1.5


@pytest.mark.parametrize(
    ('save', 'fields'),
    [('whole', {'input_embedding': 'static_init'}), ('body', {'output_embedding': 'static_init'})],
)
def test_from_pretrained_refuses_a_checkpoint_without_the_trained_rows_of_static_init(
    tmp_path: Path, save: str, fields: dict[str, Any]
) -> None:
    model = make_model('static')
    (model if save == 'whole' else model.model).save_pretrained(tmp_path)

    with pytest.raises(ValueError, match=r"has no \['(model.input_embedding|lm_head).rows_table'\].*strict=False"):
        StaticLMForCausalLM.from_pretrained(tmp_path, **fields)


def test_from_pretrained_refuses_trained_rows_of_another_shape_even_when_mismatched_sizes_are_ignored(
    tmp_path: Path,
) -> None:
    make_model('static_init').save_pretrained(tmp_path)

    with pytest.raises(ValueError, match=r"has no \['model.input_embedding.rows_table'\] of the shape"):
        StaticLMForCausalLM.from_pretrained(tmp_path, vocab_size=V + 2, ignore_mismatched_sizes=True)


def test_a_static_init_model_built_from_the_table_takes_the_weights_of_a_static_one(tmp_path: Path) -> None:
    # The recipe of docs/en/conceptual/architecture.md: build the static_init model from the table, then load the
    # static one's weights; the trained rows, which the static checkpoint lacks, keep the table they were built from.
    table = torch.randn(V, D)
    static = make_model('static', table=table)
    torch.manual_seed(1)
    model = StaticLMForCausalLM(make_config('static_init'), table)

    model.load_state_dict(static.state_dict(), strict=False)

    rows = model.model.input_embedding.rows_table
    assert isinstance(rows, torch.nn.Parameter) and rows.requires_grad and torch.equal(rows, table)
    x = torch.randint(0, V, (2, T))
    torch.testing.assert_close(logits(model.eval(), x), logits(static, x), rtol=0, atol=0)


def test_a_tied_output_scores_against_the_input_table_before_and_after_training(tmp_path: Path) -> None:
    model = make_model('learned', output_embedding='tied')
    x = torch.randint(0, V, (2, T))

    def by_hand(m: StaticLMForCausalLM) -> torch.Tensor:
        """The logits from the input table, the one tensor both layers use."""
        with torch.no_grad():
            hidden = m.model(x).last_hidden_state
            return F.linear(hidden, input_table(m), m.state_dict()['lm_head.bias'])

    torch.testing.assert_close(logits(model, x), by_hand(model))
    before = input_table(model).detach().clone()
    train_steps(model)
    # The optimizer moved the one table, and the output scores against its new rows.
    assert not torch.equal(input_table(model), before)
    torch.testing.assert_close(logits(model, x), by_hand(model))
    model.save_pretrained(tmp_path)

    loaded = AutoModelForCausalLM.from_pretrained(tmp_path).eval()

    saved = set(load_file(tmp_path / 'model.safetensors'))
    assert {key for key in saved if key.startswith('lm_head.')} == {'lm_head.bias'}
    torch.testing.assert_close(logits(loaded, x), logits(model, x), rtol=0, atol=0)
    torch.testing.assert_close(logits(loaded, x), by_hand(loaded))


def input_table(model: StaticLMForCausalLM) -> torch.Tensor:
    """The `learned` input's table, by its name in the state dict."""
    return dict(model.named_parameters())['model.input_embedding.embedding.weight']


def test_a_tied_model_trains_the_untied_ones_parameters_without_the_output_matrix() -> None:
    untied, tied = make_model('learned'), make_model('learned', output_embedding='tied')

    assert untied.num_parameters(only_trainable=True) - tied.num_parameters(only_trainable=True) == V * H
    assert tuple(tied.output_cost()) == (V, 0, H * V)


@pytest.mark.parametrize('input_embedding', ['static_small', 'static_init', 'small_only'])
def test_a_tied_output_needs_the_learned_input(input_embedding: str) -> None:
    with pytest.raises(StrictDataclassClassValidationError, match='needs input_embedding=learned'):
        make_config(input_embedding, 'tied')


def test_make_cache_dispatches_across_transformer_mixer_and_own_cache_bodies() -> None:
    from transformers.cache_utils import DynamicCache

    from staticlms.models.mixer_body import MixerCache
    from tests.text_configs import SMALL_RWKV7

    gpt_model = make_model('static')
    assert isinstance(gpt_model.model.make_cache(), DynamicCache)

    mixer_model = StaticLMForCausalLM(
        StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7),
        torch.randn(V, D),
    )
    assert isinstance(mixer_model.model.make_cache(), MixerCache)

    rwkv_config = {
        'model_type': 'rwkv',
        'hidden_size': H,
        'num_hidden_layers': 2,
        'intermediate_size': 2 * H,
        'context_length': 16,
        'vocab_size': 1,
        'bos_token_id': None,
        'eos_token_id': None,
    }
    own_cache_model = StaticLMForCausalLM(
        StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=rwkv_config),
        torch.randn(V, D),
    )
    assert own_cache_model.model.make_cache() is None


def test_component_modules_reads_layer_kinds_attr_from_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    from staticlms.models.static_lm.modeling_static_lm import BODY_LAYER_KINDS
    from tests.text_configs import SMALL_RWKV7

    monkeypatch.delitem(BODY_LAYER_KINDS, 'mixer_body', raising=False)
    model = StaticLMForCausalLM(
        StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7),
        torch.randn(V, D),
    )
    assert model.component_modules()['body.rwkv7'] == ('model.text_model.layers.0', 'model.text_model.layers.1')
    assert model.model.component_modules()['body.rwkv7'] == ('text_model.layers.0', 'text_model.layers.1')
