from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from huggingface_hub.errors import StrictDataclassClassValidationError
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer, BertTokenizer, GPT2Config

from staticlm import InputEmbedding, OutputEmbedding, StaticLMConfig, StaticLMForCausalLM, StaticLMModel
from staticlm.models.input_embeddings import INPUT_EMBEDDINGS
from staticlm.models.output_embeddings import OUTPUT_EMBEDDINGS, StaticOutput
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG

V, D, H, T = 23, 8, 16, 6
STATIC_INPUTS = ['static', 'static_small', 'static_unit']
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
    return DEFAULT_TEXT_CONFIG | {'n_embd': H, 'n_layer': num_hidden_layers, 'n_head': 2, 'n_positions': 16}


def make_config(
    input_embedding: str = 'learned', output_embedding: str = 'learned', text_config: dict[str, Any] | None = None
) -> StaticLMConfig:
    return StaticLMConfig(
        vocab_size=V,
        embedding_size=D,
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
    return StaticLMForCausalLM(config, torch.randn(V, D) if table is None else table).eval()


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


def test_registries_cover_every_name() -> None:
    assert set(INPUT_EMBEDDINGS) == set(InputEmbedding)
    assert set(OUTPUT_EMBEDDINGS) == set(OutputEmbedding)


def test_default_config_is_a_one_layer_gpt2_without_dropout() -> None:
    config = StaticLMConfig()
    text = config.text_config
    assert isinstance(text, GPT2Config)
    assert (text.n_embd, text.n_layer, text.n_head, text.n_positions) == (256, 1, 4, 512)
    model = StaticLMForCausalLM(StaticLMConfig(vocab_size=V, embedding_size=D), torch.randn(V, D)).train()
    x = torch.randint(0, V, (2, T))
    # Dropout would make two training-mode passes differ.
    torch.testing.assert_close(model(x).logits, model(x).logits, rtol=0, atol=0)


@pytest.mark.parametrize('input_embedding', [e.value for e in InputEmbedding])
def test_loss_is_mean_cross_entropy_of_the_next_token(input_embedding: str) -> None:
    model = make_model(input_embedding)
    x = torch.randint(0, V, (3, T))
    with torch.no_grad():
        out = model(x, labels=x)
    assert out.logits is not None and out.loss is not None
    assert out.logits.shape == (3, T, V)
    torch.testing.assert_close(out.loss, F.cross_entropy(out.logits[:, :-1].reshape(-1, V), x[:, 1:].reshape(-1)))


@pytest.mark.parametrize('input_embedding', [e.value for e in InputEmbedding])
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
    table = model.static_table.detach().clone()
    train_steps(model)

    assert not model.static_table.requires_grad and model.static_table.grad is None
    assert torch.equal(model.static_table, table)


def test_a_seeded_training_run_lowers_the_loss() -> None:
    losses = train_steps(make_model('static_small', num_hidden_layers=2), steps=30, lr=1e-2)
    assert losses[-1] < 0.5 * losses[0]


@pytest.mark.parametrize('input_embedding', [e.value for e in InputEmbedding])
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
        assert torch.equal(other.static_table, model.static_table) and not other.static_table.requires_grad
        torch.testing.assert_close(logits(other, x), expected, rtol=0, atol=0)


def test_auto_model_gives_the_headless_model_of_a_language_model_checkpoint(tmp_path: Path) -> None:
    model = make_model('static_small', num_hidden_layers=2)
    x = torch.randint(0, V, (2, T))
    model.save_pretrained(tmp_path)

    body = AutoModel.from_pretrained(tmp_path).eval()

    assert type(body) is StaticLMModel
    assert not body.static_table.requires_grad and torch.equal(body.static_table, model.static_table)
    with torch.no_grad():
        states = body(x).last_hidden_state
        torch.testing.assert_close(model.lm_head(states, body.static_table), logits(model, x), rtol=0, atol=0)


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


@pytest.mark.parametrize('do_sample', [False, True])
def test_generate_gives_the_same_tokens_with_and_without_the_cache(do_sample: bool) -> None:
    model = make_model('static', num_hidden_layers=2)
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


def test_activation_checkpointing_keeps_loss_and_gradients() -> None:
    x = torch.randint(0, V, (2, T))
    grads = []
    for checkpointing in (False, True):
        model = make_model('static_small', num_hidden_layers=2).train()
        if checkpointing:
            model.activation_checkpointing_enable()
        loss = model(x, labels=x).loss
        assert loss is not None
        loss.backward()
        grads.append({name: p.grad for name, p in model.named_parameters() if p.requires_grad})
    for name, grad in grads[0].items():
        torch.testing.assert_close(grads[1][name], grad, msg=name)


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
    assert not trained.static_table.requires_grad and torch.equal(trained.static_table, table)


def test_static_output_scores_against_the_fixed_rows() -> None:
    table = torch.randn(V, D)
    x = torch.randint(0, V, (2, T))
    model = make_model('learned', table=table, output_embedding='static')
    head = model.lm_head
    assert isinstance(head, StaticOutput)
    with torch.no_grad():
        head.bias.normal_()
        expected = head.proj(model.model(x).last_hidden_state) @ table.T + head.bias

    torch.testing.assert_close(logits(model, x), expected)

    train_steps(model)
    assert torch.equal(model.static_table, table)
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
        StaticLMConfig(output_embedding='tied')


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
