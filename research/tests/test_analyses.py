import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from safetensors.numpy import save_file
from transformers import AutoTokenizer

from staticlm import StaticLMForCausalLM
from staticlm.data import TokenBlocksInfo, save_token_blocks, vocabulary_sha256
from staticlm.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS, ProjectedInput
from staticlm_research import analyses
from staticlm_research.analyses import (
    BLOCK,
    main,
    profile_shares,
    range_medians,
    table_metrics,
    token_losses,
    tokens_metrics,
)
from tests.text_data import FIRST_WORD_ID, save_tokenizer, write_text

V, D, UNK = 40, 8, 1


@pytest.fixture(autouse=True)
def registry() -> Iterator[None]:
    """Leave `INPUT_EMBEDDINGS` as it was: `main` registers the research inputs, which another test checks unset."""
    saved = dict(INPUT_EMBEDDINGS)
    yield
    INPUT_EMBEDDINGS.clear()
    INPUT_EMBEDDINGS.update(saved)


def make_model(tmp_path: Path, input_embedding: str = 'static_small', positions: int = 32) -> Path:
    static_model = tmp_path / 'static_model'
    if not static_model.exists():
        static_model.mkdir()
        rows = np.random.default_rng(0).standard_normal((V, D)).astype(np.float32)
        save_file({'embeddings': rows}, static_model / 'model.safetensors')
        save_tokenizer(static_model, V)
    gpt2 = {'model_type': 'gpt2', 'n_embd': 16, 'n_layer': 1, 'n_head': 2, 'n_positions': positions, 'vocab_size': 1}
    gpt2 |= {'bos_token_id': None, 'eos_token_id': None}
    gpt2 |= dict.fromkeys(('resid_pdrop', 'embd_pdrop', 'attn_pdrop', 'summary_first_dropout'), 0.0)
    torch.manual_seed(0)
    model = StaticLMForCausalLM.from_model2vec(
        str(static_model), text_config=gpt2, input_embedding=input_embedding, embedding_size=D
    )
    out = tmp_path / f'run_{input_embedding}'
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(static_model).save_pretrained(out)
    return out


def load(run: Path) -> StaticLMForCausalLM:
    return StaticLMForCausalLM.from_pretrained(run).float().eval()


def reference_losses(model: StaticLMForCausalLM, blocks: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        logits = model(blocks).logits
    assert logits is not None
    return F.cross_entropy(logits[:, :-1].transpose(1, 2), blocks[:, 1:], reduction='none')


def test_token_metrics_split_the_loss_by_unk_and_by_frequency_rank(tmp_path: Path) -> None:
    model = load(make_model(tmp_path))
    blocks = torch.randint(0, V, (6, 12), generator=torch.Generator().manual_seed(1))
    blocks[:, 3] = UNK
    counts = np.arange(1000, 1000 - V, -1)  # token id t has rank t + 1
    losses = reference_losses(model, blocks)
    targets = blocks[:, 1:]

    metrics = tokens_metrics(model, blocks, token_losses(model, blocks), counts, UNK)

    assert metrics['ce'] == pytest.approx(losses.mean().item(), rel=1e-5)
    assert metrics['unk_share'] == pytest.approx((targets == UNK).float().mean().item())
    assert metrics['ce_without_unk'] == pytest.approx(losses[targets != UNK].mean().item(), rel=1e-5)
    assert metrics['ce_rank1-10'] == pytest.approx(losses[targets < 10].mean().item(), rel=1e-5)
    assert metrics['ce_rank11-40'] == pytest.approx(losses[targets >= 10].mean().item(), rel=1e-5)
    assert metrics['target_share_rank1-10'] == pytest.approx((targets < 10).float().mean().item())
    assert not any('rank101' in key for key in metrics)


def test_the_static_norm_share_follows_the_projection_of_each_part(tmp_path: Path) -> None:
    model = load(make_model(tmp_path))
    layer = model.model.input_embedding
    assert isinstance(layer, ProjectedInput)
    blocks = torch.randint(0, V, (2, 12), generator=torch.Generator().manual_seed(2))
    counts = np.ones(V, dtype=np.int64)
    with torch.no_grad():
        layer.proj.weight[:, D:] = 0  # the learned rows reach the body through nothing
    assert tokens_metrics(model, blocks, token_losses(model, blocks), counts, UNK)['static_norm_share'] == 1.0
    with torch.no_grad():
        layer.proj.weight[:, D:] = 1
        layer.proj.weight[:, :D] = 0
    assert tokens_metrics(model, blocks, token_losses(model, blocks), counts, UNK)['static_norm_share'] == 0.0

    twin = load(make_model(tmp_path, 'learned'))
    assert 'static_norm_share' not in tokens_metrics(twin, blocks, token_losses(twin, blocks), counts, UNK)


def test_the_table_stored_smaller_shrinks_the_file_and_the_model_reads_it_back(tmp_path: Path) -> None:
    run = make_model(tmp_path)
    model = load(run)
    blocks = torch.randint(0, V, (4, 12), generator=torch.Generator().manual_seed(3))
    reference = token_losses(model, blocks)
    table = model.model.static_table
    assert table is not None
    original = table.clone()

    metrics = table_metrics(model, run / 'model.safetensors', blocks, reference)

    # V x D float32 values become 2 bytes each, or 1 byte each and a float32 scale per row; the header moves a little.
    assert (metrics['file_mb_fp32'] - metrics['file_mb_fp16']) * 1e6 == pytest.approx(V * D * 2, abs=64)
    assert (metrics['file_mb_fp32'] - metrics['file_mb_int8']) * 1e6 == pytest.approx(V * D * 3 - V * 4, abs=160)
    assert torch.equal(table, original)  # put back
    scale = original.abs().amax(dim=1, keepdim=True) / 127
    with torch.no_grad():
        table.copy_(torch.round(original / scale) * scale)
        int8 = reference_losses(model, blocks)
    assert metrics['ce_change_int8'] != 0
    assert metrics['ce_change_int8'] == pytest.approx((int8 - reference).mean().item(), rel=1e-3, abs=1e-7)
    assert metrics['ce_change_int8_ci_low'] <= metrics['ce_change_int8'] <= metrics['ce_change_int8_ci_high']


def test_the_profile_shares_count_the_timed_pass_and_the_vocabulary_wide_nodes() -> None:
    def node(op: str, ts: int, dur: int, width: int) -> dict[str, object]:
        args = {'op_name': op, 'output_type_shape': [{'float': [1, 1, width]}]}
        return {'cat': 'Node', 'name': f'{op}_{ts}_kernel_time', 'ts': ts, 'dur': dur, 'args': args}

    events = [
        {'cat': 'Session', 'name': 'model_run', 'ts': 0, 'dur': 999},  # warm-up, left out
        node('MatMul', 1, 500, V),
        {'cat': 'Session', 'name': 'model_run', 'ts': 10, 'dur': 40},
        node('MatMul', 11, 30, V),
        node('Add', 12, 10, 16),
    ]

    shares = dict(profile_shares(events, steps=1, vocab_size=V))

    assert shares == {
        'step_ms': 0.04,
        'kernel_ms': 0.04,
        'output_layer_share': 0.75,
        'share_MatMul': 0.75,
        'share_Add': 0.25,
    }


def test_each_range_averages_the_steps_of_its_context_lengths() -> None:
    # Step t (0-based) reads a context of t tokens and takes t ms in the first pass, t + 2 in the second, t + 1 in the third.
    passes = [[t / 1000 + extra / 1000 for t in range(BLOCK - 1)] for extra in (0, 2, 1)]

    medians = range_medians(passes)

    assert medians['ctx1-64'] == pytest.approx((32.5 + 1, 2 / 33.5))
    assert medians['ctx65-272'] == pytest.approx((168.5 + 1, 2 / 169.5))
    assert medians['ctx448-510'] == pytest.approx((479 + 1, 2 / 480))


def write_blocks(tmp_path: Path, run: Path, rows: list[list[int]]) -> Path:
    tokenizer = AutoTokenizer.from_pretrained(run)
    directory = tmp_path / 'fineweb_000'
    info = TokenBlocksInfo(
        text_file='000_00000.parquet',
        tokenizer='static_model',
        tokenizer_revision=None,
        vocab_size=len(tokenizer),
        vocab_sha256=vocabulary_sha256(tokenizer),
        block_size=BLOCK,
        add_special_tokens=True,
        keep_linebreaks=True,
        preprocessing_num_workers=None,
        blocks=len(rows),
    )
    save_token_blocks(Dataset.from_dict({'input_ids': rows}), info, directory)
    return directory


def test_tokens_counts_the_training_blocks_and_writes_a_file_the_export_reads(tmp_path: Path) -> None:
    run = make_model(tmp_path, positions=BLOCK)
    valid = write_text(tmp_path / 'valid.txt', [list(range(FIRST_WORD_ID, V)) * 15] * 4)
    # Token 7 is the most frequent of the training blocks, then the rest by id.
    train = write_blocks(tmp_path, run, [[7] * 300 + list(range(V)) * 5 + [0] * 12])

    main(['tokens', str(run), '--validation_file', str(valid), '--train_blocks', str(train)])

    result = json.loads((run / 'analysis_tokens.json').read_text())
    assert result['applies'] and result['conditions']['train_tokens'] == BLOCK
    assert result['conditions']['dev_blocks'] == 4  # 4 texts of 35 x 15 words, [CLS] and [SEP]: 2,108 tokens
    metrics = result['metrics']
    assert metrics['unk_share'] == 0 and metrics['ce'] == metrics['ce_without_unk']
    # Ranks 1-10 of the training blocks: 7, then 0, then the ids tied at 5 occurrences from the smallest.
    targets = analyses.dev_blocks(str(valid), AutoTokenizer.from_pretrained(run))[:, 1:]
    top = torch.isin(targets, torch.tensor([7, 0, 1, 2, 3, 4, 5, 6, 8, 9]))
    assert metrics['target_share_rank1-10'] == pytest.approx(top.float().mean().item())
    assert sum(value for key, value in metrics.items() if key.startswith('target_share_')) == pytest.approx(1)


def test_table_on_a_model_without_a_static_table_does_not_apply(tmp_path: Path) -> None:
    run = make_model(tmp_path, 'learned', positions=BLOCK)
    valid = write_text(tmp_path / 'valid.txt', [list(range(FIRST_WORD_ID, V))] * 4)

    main(['table', str(run), '--validation_file', str(valid), '--output_file', str(tmp_path / 'table.json')])

    result = json.loads((tmp_path / 'table.json').read_text())
    assert (result['applies'], result['metrics']) == (False, {})


def test_latency_and_profile_time_every_graph_of_the_decode_step(tmp_path: Path) -> None:
    pytest.importorskip('onnxruntime')
    pytest.importorskip('onnxscript')
    run = make_model(tmp_path, positions=BLOCK)
    words = list(range(FIRST_WORD_ID, V))
    valid = write_text(tmp_path / 'valid.txt', [words * 15, words])

    main(['latency', str(run), '--validation_file', str(valid)])
    main(['profile', str(run), '--validation_file', str(valid)])

    latency = json.loads((run / 'analysis_latency.json').read_text())['metrics']
    texts = [line for line in valid.read_text().splitlines()]
    expected = sum(len(text) for text in texts) / (len(words) * 16)
    assert latency['bytes_per_token'] == pytest.approx(expected, rel=0.01)
    for graph in analyses.GRAPHS:
        assert latency[f'{graph}_file_mb'] > 0
        for threads in analyses.THREADS:
            step = latency[f'{graph}_t{threads}_ctx448-510_ms_per_token']
            assert step > 0
            assert latency[f'{graph}_t{threads}_ctx448-510_ms_per_byte'] == step / latency['bytes_per_token']
    profile = json.loads((run / 'analysis_profile.json').read_text())['metrics']
    for graph in analyses.PROFILED:
        shares = [value for key, value in profile.items() if key.startswith(f'{graph}_share_')]
        assert sum(shares) == pytest.approx(1)
        assert 0 < profile[f'{graph}_output_layer_share'] < 1
