import json
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from safetensors.numpy import save_file
from transformers import AutoTokenizer

from staticlms import StaticLMForCausalLM
from staticlms.data import TokenBlocksInfo, save_token_blocks, vocabulary_sha256
from staticlms.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS, ProjectedInput
from staticlms_research import analyses, ort_probe
from staticlms_research.analyses import (
    BLOCK,
    CALIBRATION_BLOCKS,
    GRAPHS,
    main,
    pass_medians,
    profile_shares,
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
        'ms_MatMul': 0.03,
        'ms_Add': 0.01,
    }


def test_each_range_averages_the_steps_of_its_context_lengths() -> None:
    # Step t (0-based) reads a context of t tokens and takes t ms in the first pass, t + 2 in the second, t + 1 in the third.
    passes = [[t / 1000 + extra / 1000 for t in range(BLOCK - 1)] for extra in (0, 2, 1)]

    medians = pass_medians(passes)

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


@dataclass(frozen=True)
class Graphs:
    """A GPT-2 model of 512 positions, a dev file of a text of 512 tokens and more for each row of the largest batch
    and a shorter one, training blocks enough to calibrate `int8_static`, and the model's graphs, exported once."""

    run: Path
    valid: Path
    train: Path
    directory: Path
    ids: np.ndarray


@pytest.fixture(scope='module')
def graphs(tmp_path_factory: pytest.TempPathFactory) -> Graphs:
    pytest.importorskip('onnxruntime')
    pytest.importorskip('onnxscript')
    tmp_path = tmp_path_factory.mktemp('graphs')
    run = make_model(tmp_path, positions=BLOCK)
    words = list(range(FIRST_WORD_ID, V))
    valid = write_text(tmp_path / 'valid.txt', [words * 15] * max(analyses.BATCHES) + [words])
    train = write_blocks(tmp_path, run, [[(7 * i + t) % V for t in range(BLOCK)] for i in range(CALIBRATION_BLOCKS)])
    tokenizer = AutoTokenizer.from_pretrained(run)
    directory = tmp_path / 'graphs'
    directory.mkdir()
    analyses.export_graphs(run, directory, calibration=analyses.calibration_blocks(str(train), tokenizer))
    ids = analyses.timing_ids(analyses.dev_texts(str(valid)), tokenizer, rows=max(analyses.BATCHES))
    return Graphs(run, valid, train, directory, ids)


@pytest.fixture
def one_rep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analyses, 'REPS', 1)


def test_latency_and_profile_time_every_graph_of_the_decode_step(graphs: Graphs, one_rep: None) -> None:
    latency = analyses.latency_metrics(graphs.directory, graphs.ids[:1], per_token_bytes=2.0)
    profile = analyses.profile_metrics(graphs.directory, graphs.ids[:1], V)

    for graph in GRAPHS:
        assert latency[f'{graph}_file_mb'] > 0
        for threads in analyses.THREADS:
            step = latency[f'{graph}_t{threads}_ctx448-510_ms_per_token']
            assert step > 0
            assert latency[f'{graph}_t{threads}_ctx448-510_ms_per_byte'] == step / 2
        shares = [value for key, value in profile.items() if key.startswith(f'{graph}_share_')]
        assert sum(shares) == pytest.approx(1)
        assert 0 < profile[f'{graph}_output_layer_share'] < 1
        per_op = [value for key, value in profile.items() if key.startswith(f'{graph}_ms_')]
        assert sum(per_op) == pytest.approx(profile[f'{graph}_kernel_ms'])
    # ONNX Runtime runs the dynamic graph's products as DynamicQuantizeMatMul and the static graph's, whose outputs stay
    # float, as MatMulIntegerToFloat.
    assert profile['int8_linear_share_DynamicQuantizeMatMul'] > 0
    assert profile['int8_static_share_MatMulIntegerToFloat'] > 0 and 'int8_static_share_QLinearMatMul' not in profile
    assert not any('Quantize' in key or 'QLinear' in key for key in profile if key.startswith('fp32_'))


def test_bytes_per_token_counts_the_dev_texts(graphs: Graphs) -> None:
    texts = analyses.dev_texts(str(graphs.valid))
    words = len(range(FIRST_WORD_ID, V))
    expected = sum(len(text) for text in texts) / (words * (15 * max(analyses.BATCHES) + 1))
    assert analyses.bytes_per_token(texts, AutoTokenizer.from_pretrained(graphs.run)) == pytest.approx(expected)


def test_prefill_and_throughput_time_each_prompt_and_batch(graphs: Graphs, one_rep: None) -> None:
    prefill = analyses.prefill_metrics(graphs.directory, graphs.ids[:1])
    throughput = analyses.throughput_metrics(graphs.directory, graphs.ids)

    for graph in GRAPHS:
        for threads in analyses.THREADS:
            for prompt in analyses.PROMPTS:
                assert prefill[f'{graph}_t{threads}_p{prompt}_ttft_ms'] > 0
            # Each step of a prompt fed one token at a time is a step of the longer prompts too.
            stepwise = [prefill[f'{graph}_t{threads}_p{prompt}_stepwise_ms'] for prompt in analyses.PROMPTS]
            assert 0 < stepwise[0] and stepwise == sorted(stepwise)
            for batch in analyses.BATCHES:
                key = f'{graph}_t{threads}_b{batch}_ctx448-510'
                step = throughput[f'{key}_ms_per_step']
                assert throughput[f'{key}_tokens_per_s'] == pytest.approx(1000 * batch / step)


def test_too_few_texts_for_the_largest_batch_is_an_error(graphs: Graphs) -> None:
    rows = max(analyses.BATCHES)
    with pytest.raises(ValueError, match=f'{rows} texts hold 512 tokens, fewer than {rows + 1}'):
        analyses.timing_ids(analyses.dev_texts(str(graphs.valid)), AutoTokenizer.from_pretrained(graphs.run), rows + 1)


def test_the_static_graph_quantizes_the_weights_the_dynamic_graph_quantizes(graphs: Graphs) -> None:
    import onnx

    static = onnx.load(analyses.graph_file(graphs.directory, 'int8_static')).graph
    dynamic = onnx.load(analyses.graph_file(graphs.directory, 'int8_linear')).graph
    int8 = onnx.TensorProto.INT8
    static_weights = sorted(tuple(t.dims) for t in static.initializer if t.data_type == int8 and len(t.dims) == 2)
    dynamic_weights = sorted(tuple(t.dims) for t in dynamic.initializer if t.data_type == int8 and len(t.dims) == 2)
    assert static_weights == dynamic_weights and len(static_weights) > 0
    # The inputs' scales are fixed in the graph, not computed at each call.
    assert not any(n.op_type == 'DynamicQuantizeLinear' for n in static.node)


@pytest.mark.parametrize('body', ['gpt2', 'lfm2'])
def test_the_probe_decodes_as_the_backend_and_counts_the_cache(tmp_path: Path, body: str) -> None:
    pytest.importorskip('onnxruntime')
    pytest.importorskip('onnxscript')
    import onnxruntime as ort

    from staticlms.backend.onnx import OnnxBackend
    from tests.backend.models import V as BACKEND_V
    from tests.backend.models import save_model

    save_model(tmp_path / 'model', body)
    analyses.export_onnx_model(str(tmp_path / 'model'))
    graph = tmp_path / 'model' / 'onnx' / 'model.onnx'
    ids = np.random.default_rng(0).integers(0, BACKEND_V, (3, 40))
    np.save(tmp_path / 'ids.npy', ids)
    command = [sys.executable, '-P', ort_probe.__file__, str(graph), str(tmp_path / 'ids.npy')]

    out = subprocess.run(
        [*command, '--save_logits', str(tmp_path / 'l.npy')], check=True, capture_output=True, text=True
    )

    probe = json.loads(out.stdout.splitlines()[-1])
    backend = OnnxBackend(ort.InferenceSession(str(graph), providers=['CPUExecutionProvider']))
    for t in range(ids.shape[1]):
        expected = backend.logits(ids[:, t : t + 1], np.full((3, 1), t))
    np.testing.assert_allclose(np.load(tmp_path / 'l.npy'), expected, rtol=1e-5, atol=1e-5)
    # Every key and value buffer holds 3 rows x 40 positions; a convolution keeps its last inputs only.
    session = ort.InferenceSession(str(graph), providers=['CPUExecutionProvider'])
    cache = sum(
        3 * np.prod(i.shape[1:]) * 4 if i.name.endswith('.conv') else 3 * i.shape[1] * 40 * i.shape[3] * 4
        for i in session.get_inputs()[4:]
    )
    assert probe['cache_mb'] == cache / 1e6
    # The child's own peak, not the parent's: this process holds torch and the model; numpy and onnxruntime alone
    # take some tens of MB.
    assert 0 < probe['peak_imports_mb'] < 200


def test_memory_runs_the_probe_on_every_graph_and_batch(graphs: Graphs) -> None:
    memory = analyses.memory_metrics(graphs.directory, graphs.ids)

    for graph in GRAPHS:
        assert memory[f'{graph}_weights_mb'] > 0
        for batch in analyses.MEMORY_BATCHES:
            assert memory[f'{graph}_b{batch}_cache_mb'] == batch * 2 * BLOCK * 16 * 4 / 1e6
            assert memory[f'{graph}_b{batch}_peak_decoded_mb'] > 0
    # Weights in int8 take a quarter of the bytes of float32 (the embedding tables stay float32).
    assert memory['int8_linear_weights_mb'] < memory['int8_output_weights_mb'] < memory['fp32_weights_mb']


def test_int8_scores_each_graph_as_a_deployment_decodes_and_fp32_as_the_model(graphs: Graphs) -> None:
    main(['int8', str(graphs.run), '--validation_file', str(graphs.valid), '--train_blocks', str(graphs.train)])

    result = json.loads((graphs.run / 'analysis_int8.json').read_text())
    assert result['conditions']['graphs'] == list(GRAPHS)
    metrics = result['metrics']
    model = load(graphs.run)
    blocks = analyses.dev_blocks(str(graphs.valid), AutoTokenizer.from_pretrained(graphs.run))
    assert metrics['ce_torch'] == pytest.approx(reference_losses(model, blocks).mean().item(), rel=1e-5)
    assert metrics['fp32_ce'] == pytest.approx(metrics['ce_torch'], abs=1e-4)
    for graph in GRAPHS[1:]:
        change = metrics[f'{graph}_ce_change']
        assert change == pytest.approx(metrics[f'{graph}_ce'] - metrics['fp32_ce'], abs=1e-6)
        assert change != 0
        assert metrics[f'{graph}_ce_change_ci_low'] <= change <= metrics[f'{graph}_ce_change_ci_high']


def test_an_analysis_of_the_graphs_needs_the_training_blocks(graphs: Graphs) -> None:
    with pytest.raises(ValueError, match='latency needs --train_blocks'):
        main(['latency', str(graphs.run), '--validation_file', str(graphs.valid)])


def test_the_static_graph_needs_calibration_and_a_subset_of_graphs_exports_only_those(tmp_path: Path) -> None:
    pytest.importorskip('onnxruntime')
    pytest.importorskip('onnxscript')
    run = make_model(tmp_path, positions=BLOCK)
    with pytest.raises(ValueError, match='int8_static needs calibration'):
        analyses.export_graphs(run, tmp_path)
    directory = tmp_path / 'graphs'
    directory.mkdir()

    analyses.export_graphs(run, directory, graphs=('fp32', 'int8_output'))

    assert sorted(path.name for path in (directory / 'onnx').glob('*.onnx')) == [
        'model.onnx',
        'model_qint8_output.onnx',
    ]


def test_tokens_analysis_handles_tokenizer_without_unk_token_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bpe_root = tmp_path / 'bpe_run'
    bpe_root.mkdir()
    run = make_model(bpe_root, positions=BLOCK)
    tok = AutoTokenizer.from_pretrained(run)
    monkeypatch.setattr(type(tok), 'unk_token_id', property(lambda self: None), raising=False)
    assert tok.unk_token_id is None
    valid = write_text(tmp_path / 'valid.txt', [list(range(FIRST_WORD_ID, V)) * 15] * 4)
    train_blocks_dir = write_blocks(tmp_path, run, [list(range(FIRST_WORD_ID, FIRST_WORD_ID + 16)) * 32] * 4)
    monkeypatch.setattr(analyses.AutoTokenizer, 'from_pretrained', lambda *args, **kwargs: tok)

    main(['tokens', str(run), '--validation_file', str(valid), '--train_blocks', str(train_blocks_dir)])
    result = json.loads((run / 'analysis_tokens.json').read_text())
    assert result['applies'] is True
    assert result['metrics']['unk_share'] == 0.0


def test_ort_probe_decodes_recurrent_step_and_hymba_mixer_step_and_rejects_unknown_graphs(tmp_path: Path) -> None:
    ort = pytest.importorskip('onnxruntime')
    onnx = pytest.importorskip('onnx')
    pytest.importorskip('onnxscript')

    from staticlms import StaticLMConfig
    from staticlms.models.mixer_body import MixerStep
    from staticlms_research.recurrent_body import RecurrentStep

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
    import mixer_step_onnx
    import recurrent_step_onnx

    torch.manual_seed(0)
    rnn_cfg = StaticLMConfig(
        vocab_size=24,
        embedding_size=8,
        input_embedding='static_small',
        output_embedding='learned',
        text_config={'model_type': 'recurrent_body', 'cell': 'gru', 'hidden_size': 16, 'num_hidden_layers': 2},
    )
    rnn_model = StaticLMForCausalLM(rnn_cfg, torch.randn(24, 8)).eval()
    rnn_step = RecurrentStep(rnn_model).eval()
    rnn_path = tmp_path / 'rnn_step.onnx'
    recurrent_step_onnx.export(rnn_step, rnn_path)

    ids = np.random.default_rng(0).integers(0, 24, (2, 10), dtype=np.int64)
    last_logits, cache_bytes = ort_probe.decode(
        ort.InferenceSession(str(rnn_path), providers=['CPUExecutionProvider']), ids
    )
    runner = recurrent_step_onnx.RnnStepRunner(
        ort.InferenceSession(str(rnn_path), providers=['CPUExecutionProvider']),
        rnn_step.initial_states(2).numpy(),
    )
    for t in range(ids.shape[1]):
        expected_rnn = runner.logits(ids[:, t : t + 1])
    np.testing.assert_allclose(last_logits, expected_rnn, rtol=1e-5, atol=1e-5)
    assert cache_bytes == 2 * 1 * 2 * 16 * 4

    hymba_cfg = StaticLMConfig(
        vocab_size=24,
        embedding_size=8,
        input_embedding='static_small',
        output_embedding='learned',
        text_config={
            'model_type': 'mixer_body',
            'hidden_size': 16,
            'intermediate_size': 32,
            'head_dim': 8,
            'max_position_embeddings': 32,
            'mixers': ['hymba', 'rwkv7'],
            'conv_kernel': 3,
        },
    )
    hymba_model = StaticLMForCausalLM(hymba_cfg, torch.randn(24, 8)).eval()
    hymba_step = MixerStep(hymba_model).eval()
    hymba_path = tmp_path / 'hymba_step.onnx'
    mixer_step_onnx.export_step(hymba_step, hymba_path)
    hymba_logits, hymba_cache = ort_probe.decode(
        ort.InferenceSession(str(hymba_path), providers=['CPUExecutionProvider']), ids
    )
    mrunner = mixer_step_onnx.MixerRunner(
        ort.InferenceSession(str(hymba_path), providers=['CPUExecutionProvider']), hymba_step, 2
    )
    for t in range(ids.shape[1]):
        expected_hymba = mrunner.logits(ids[:, t : t + 1])
    np.testing.assert_allclose(hymba_logits, expected_hymba, rtol=1e-5, atol=1e-5)
    assert hymba_cache > 0

    bad_graph = onnx.helper.make_graph(
        [onnx.helper.make_node('Identity', ['mystery_in'], ['logits'])],
        'bad',
        [onnx.helper.make_tensor_value_info('mystery_in', onnx.TensorProto.INT64, [1, 1])],
        [onnx.helper.make_tensor_value_info('logits', onnx.TensorProto.INT64, [1, 1])],
    )
    bad_model = onnx.helper.make_model(bad_graph, opset_imports=[onnx.helper.make_opsetid('', 18)])
    bad_path = tmp_path / 'bad.onnx'
    onnx.save(bad_model, bad_path)
    with pytest.raises(ValueError, match='unrecognized ONNX step graph inputs'):
        ort_probe.decode(ort.InferenceSession(str(bad_path), providers=['CPUExecutionProvider']), ids)
