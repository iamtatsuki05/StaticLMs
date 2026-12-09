"""Regression tests for shared ONNX step helpers, research tool entry points, and harness EOT fallback."""

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from staticlms import StaticLMConfig, StaticLMForCausalLM
from staticlms.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS
from staticlms_research.export import data_input_kind, job_segments
from staticlms_research.input_variants import INPUT_VARIANTS
from staticlms_research.onnx_step import check_finite_scores, node_count, ort_session, quantize_output_onnx
from tests import tokenizer_families
from tests.text_data import save_tokenizer

TOOLS_DIR = Path(__file__).resolve().parents[1] / 'tools'


def _load_tool(name: str) -> ModuleType:
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    return importlib.import_module(name)


def test_onnx_step_utilities_and_rnn_step_runner_and_arch3_check_tokens(tmp_path: Path) -> None:
    pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    pytest.importorskip('onnxscript')

    from staticlms_research.recurrent_body import RecurrentStep

    recurrent_tool = _load_tool('recurrent_step_onnx')
    arch3_tool = _load_tool('arch3_step_onnx')

    assert arch3_tool.CHECK_TOKENS == 66

    check_finite_scores(np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(ValueError, match='not finite'):
        check_finite_scores(np.array([[0.0, np.nan]], dtype=np.float32))

    torch.manual_seed(0)
    cfg = StaticLMConfig(
        vocab_size=20,
        embedding_size=8,
        input_embedding='static_small',
        output_embedding='learned',
        text_config={'model_type': 'recurrent_body', 'cell': 'lstm', 'hidden_size': 16, 'num_hidden_layers': 1},
    )
    model = StaticLMForCausalLM(cfg, torch.randn(20, 8)).eval()
    step = RecurrentStep(model).eval()
    fp32 = tmp_path / 'step.onnx'
    int8 = tmp_path / 'step_int8.onnx'
    recurrent_tool.export(step, fp32)
    node_name, shape = quantize_output_onnx(fp32, int8, 20)
    assert node_name and 20 in shape
    assert node_count(fp32) > 0 and node_count(int8) > 0

    runner = recurrent_tool.RnnStepRunner(ort_session(fp32, 1), step.initial_states(1).numpy())
    tokens = np.array([[3, 4, 5]], dtype=np.int64)
    onnx_logits = [runner.logits(tokens[:, t : t + 1]) for t in range(3)]
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(tokens)).logits.numpy()
    np.testing.assert_allclose(np.stack(onnx_logits, axis=1), torch_logits, rtol=1e-5, atol=1e-5)


def test_stream_rate_closes_iterator_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stream_rate = _load_tool('stream_rate')
    closed = False

    class FakeIterator:
        def __iter__(self) -> 'FakeIterator':
            return self

        def __next__(self) -> Any:
            raise RuntimeError('boom')

        def close(self) -> None:
            nonlocal closed
            closed = True

    class FakeStream:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.record_dir = kwargs['record_dir']

        def __iter__(self) -> FakeIterator:
            assert self.record_dir.exists()
            return FakeIterator()

    sources = tmp_path / 'sources.yaml'
    sources.write_text('train_sources: []\n')
    monkeypatch.setattr(stream_rate, 'build_sources', lambda *args, **kwargs: [])
    monkeypatch.setattr(stream_rate.AutoTokenizer, 'from_pretrained', lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(stream_rate, 'SourceStream', FakeStream)

    with pytest.raises(RuntimeError, match='boom'):
        stream_rate.main([str(sources), str(tmp_path / 'out.json'), '--workers', '1'])
    assert closed is True


def test_staticlms_harness_eot_token_id_falls_back_to_text_boundary_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeHFLM:
        def __init__(self, pretrained: Any, tokenizer: Any, prefix_token_id: int, **kwargs: Any) -> None:
            self._model = pretrained
            self.tokenizer = tokenizer
            self.prefix_token_id = prefix_token_id
            self.max_length = 32

    fake_lm_eval = ModuleType('lm_eval')
    fake_models = ModuleType('lm_eval.models')
    fake_hf = ModuleType('lm_eval.models.huggingface')
    fake_hf.HFLM = FakeHFLM  # type: ignore[attr-defined]
    fake_tasks = ModuleType('lm_eval.tasks')
    fake_tasks.TaskManager = object  # type: ignore[attr-defined]
    for mod_name, mod in (
        ('lm_eval', fake_lm_eval),
        ('lm_eval.models', fake_models),
        ('lm_eval.models.huggingface', fake_hf),
        ('lm_eval.tasks', fake_tasks),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)
    monkeypatch.delitem(sys.modules, 'staticlms_research.downstream', raising=False)

    downstream = importlib.import_module('staticlms_research.downstream')
    bert_tok = save_tokenizer(tmp_path / 'bert', 40)
    assert bert_tok.eos_token_id is None
    bert_harness = downstream.StaticLMHarnessModel(SimpleNamespace(), bert_tok, batch_size=1)
    assert bert_harness.eot_token_id == bert_tok.sep_token_id == 3

    llama_tok = tokenizer_families.save('llama_eos', tmp_path / 'llama')
    assert llama_tok.eos_token_id is not None
    llama_harness = downstream.StaticLMHarnessModel(SimpleNamespace(), llama_tok, batch_size=1)
    assert llama_harness.eot_token_id == llama_tok.eos_token_id


def test_export_readability_helpers_and_tool_entry_points_register_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / 'root' / 'outputs' / 'run_a'
    run_dir.mkdir(parents=True)
    (run_dir / 'stages.txt').write_text('job_start 10\ntrain_start 20\ntrain_end 50\n')
    (run_dir / 'train.log').write_text('=== job 1 start\n{"tokens_per_second": 100.0}\n{"tokens_per_second": 200.0}\n')
    (run_dir / 'run_record.txt').write_text('commit=c1\njob=1\nargs=--train_blocks data/token_blocks/fineweb_000\n')

    segments = job_segments(run_dir)
    assert segments['jobs'] == 1 and segments['train_wall_sec'] == 30.0
    assert data_input_kind(run_dir, {'args': '--train_blocks data/token_blocks/fineweb_000'}) == 'token_blocks'
    assert data_input_kind(run_dir, {'args': '--train_file train.txt'}) == 'text'

    check_tool = _load_tool('check_onnx_step')
    monkeypatch.delitem(INPUT_EMBEDDINGS, 'static_small16', raising=False)
    monkeypatch.setattr(sys, 'argv', ['check_onnx_step.py', str(tmp_path / 'missing'), str(tmp_path / 'data.parquet')])
    with pytest.raises(FileNotFoundError):
        check_tool.main()
    assert INPUT_EMBEDDINGS.get('static_small16') == INPUT_VARIANTS['static_small16']

    parity_tool = _load_tool('library_parity')
    monkeypatch.delitem(INPUT_EMBEDDINGS, 'static_small16', raising=False)
    monkeypatch.setattr(
        sys, 'argv', ['library_parity.py', str(tmp_path / 'missing'), '--data', str(tmp_path / 'data.parquet')]
    )
    with pytest.raises(ValueError, match='is not a local directory'):
        parity_tool.main()
    assert INPUT_EMBEDDINGS.get('static_small16') == INPUT_VARIANTS['static_small16']


def test_research_uncached_bodies_implement_make_cache_and_model_card_and_lm_generation(tmp_path: Path) -> None:
    import subprocess

    from transformers import GPT2Config, GPT2LMHeadModel

    import staticlms_research  # noqa: F401
    from staticlms.cli.evaluate import _lm_generation
    from staticlms.model_card import write_model_card
    from staticlms_research.onnx_step import dev_blocks

    tok = save_tokenizer(tmp_path / 'tok', 40)
    with pytest.raises(ValueError, match='count must be positive'):
        dev_blocks(tok, ['w1 w2 w3 w4'], 0, block_size=4)
    with pytest.raises(ValueError, match='only 0 blocks'):
        dev_blocks(tok, [None, '   '], 1, block_size=4)
    got_blocks = dev_blocks(tok, [None, 'w1 w2 w3 w4', 'w5 w6 w7 w8'], 1, block_size=4)
    assert got_blocks.shape == (1, 4)

    table = torch.randn(32, 8)
    evaluator = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=16, n_layer=1, n_head=2, n_positions=16)).eval()
    eval_args = SimpleNamespace(prefix_length=3, max_new_tokens=3, temperatures=[1.0])
    batch = torch.randint(0, 32, (2, 8))
    for name, text_cfg in (
        (
            'recurrent_body',
            {
                'model_type': 'recurrent_body',
                'cell': 'gru',
                'hidden_size': 16,
                'num_hidden_layers': 1,
                'max_position_embeddings': 16,
            },
        ),
        (
            'llama_frontconv',
            {
                'model_type': 'llama_frontconv',
                'hidden_size': 16,
                'intermediate_size': 32,
                'num_hidden_layers': 1,
                'num_attention_heads': 2,
                'num_key_value_heads': 2,
                'max_position_embeddings': 16,
                'vocab_size': 1,
                'bos_token_id': None,
                'eos_token_id': None,
            },
        ),
    ):
        model = StaticLMForCausalLM(
            StaticLMConfig(vocab_size=32, embedding_size=8, input_embedding='static_small', text_config=text_cfg),
            table,
        ).eval()
        assert model.model.make_cache() is None
        card_dir = tmp_path / f'card_{name}'
        card_dir.mkdir()
        write_model_card(model, card_dir)
        assert 'use_cache=False' in (card_dir / 'README.md').read_text()
        metrics = dict(_lm_generation(model, evaluator, batch, eval_args))  # type: ignore[arg-type]
        assert 'gold/nll' in metrics

    repo_root = Path(__file__).resolve().parents[2]
    clean_env = {'PATH': '/usr/bin:/bin', 'PYTHONDONTWRITEBYTECODE': '1'}
    for rel in (
        'research/tools/check_onnx_step.py',
        'research/tools/cpu_speed.py',
        'research/tools/library_parity.py',
    ):
        proc = subprocess.run(
            [sys.executable, str(repo_root / rel), '--help'],
            cwd=str(repo_root),
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f'{rel} failed: {proc.stderr}'


def test_ort_probe_decode_dispatches_recurrent_and_hybrid_state_graphs_and_refuses_unknown() -> None:
    from staticlms_research import ort_probe

    class FakeInput:
        def __init__(self, name: str, shape: list[Any]) -> None:
            self.name = name
            self.shape = shape

    class FakeRecurrentSession:
        def get_inputs(self) -> list[FakeInput]:
            return [FakeInput('input_ids', ['batch', 1]), FakeInput('states', [2, 1, 'batch', 4])]

        def run(self, _: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            next_states = feed['states'] + 1.0
            scores = np.full((feed['input_ids'].shape[0], 6), float(next_states.sum()), dtype=np.float32)
            return [scores, next_states]

    ids = np.array([[1, 2, 3]], dtype=np.int64)
    scores, state_bytes = ort_probe.decode(FakeRecurrentSession(), ids)
    assert scores.shape == (1, 6) and state_bytes == 2 * 1 * 1 * 4 * 4

    class FakeHybridStateSession:
        def __init__(self) -> None:
            self.biases: list[np.ndarray] = []

        def get_inputs(self) -> list[FakeInput]:
            return [
                FakeInput('input_ids', ['batch', 1]),
                FakeInput('past_bias', ['batch', 'capacity']),
                FakeInput('state.0', ['batch', 2, 'capacity', 4]),
                FakeInput('state.1', ['batch', 4]),
            ]

        def run(self, _: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            self.biases.append(feed['past_bias'].copy())
            kv_step = np.ones((feed['input_ids'].shape[0], 2, 1, 4), dtype=np.float32)
            rec_step = feed['state.1'] + 0.5
            out = np.zeros((feed['input_ids'].shape[0], 5), dtype=np.float32)
            return [out, kv_step, rec_step]

    hybrid = FakeHybridStateSession()
    h_scores, h_bytes = ort_probe.decode(hybrid, ids)
    assert h_scores.shape == (1, 5)
    assert h_bytes == (1 * 2 * 3 * 4 + 1 * 4) * 4
    assert np.isneginf(hybrid.biases[0]).all()
    assert hybrid.biases[2][0, :2].tolist() == [0.0, 0.0] and np.isneginf(hybrid.biases[2][0, 2])

    class FakeUnknownSession:
        def get_inputs(self) -> list[FakeInput]:
            return [FakeInput('tokens', ['batch', 1])]

    with pytest.raises(ValueError, match='unrecognized ONNX step graph inputs'):
        ort_probe.decode(FakeUnknownSession(), ids)


def test_library_parity_first_block_prompt_skips_null_rows_and_frontconv_torch_backend_refusal(
    tmp_path: Path,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    import staticlms_research  # noqa: F401
    from staticlms.generator import TorchBackend

    parity_tool = _load_tool('library_parity')
    save_tokenizer(tmp_path / 'model', 40)
    parquet_path = tmp_path / 'sample.parquet'
    pq.write_table(
        pa.table({'text': pa.array([None, '   ', 'w1 w2 w3', 'w4 w5 w6'], type=pa.string())}),
        parquet_path,
    )
    prompt = parity_tool.first_block_prompt(str(parquet_path), tmp_path / 'model', length=5)
    assert prompt.shape == (1, 5) and prompt.dtype == np.int64

    with pytest.raises(ValueError, match='the data holds fewer than 50 tokens'):
        parity_tool.first_block_prompt(str(parquet_path), tmp_path / 'model', length=50)

    frontconv_cfg = {
        'model_type': 'llama_frontconv',
        'hidden_size': 16,
        'intermediate_size': 32,
        'num_hidden_layers': 1,
        'num_attention_heads': 2,
        'num_key_value_heads': 2,
        'max_position_embeddings': 16,
        'vocab_size': 1,
        'bos_token_id': None,
        'eos_token_id': None,
    }
    model = StaticLMForCausalLM(
        StaticLMConfig(vocab_size=32, embedding_size=8, input_embedding='static_small', text_config=frontconv_cfg),
        torch.randn(32, 8),
    ).eval()
    backend = TorchBackend(model)
    with pytest.raises(ValueError, match='has no decoding cache StaticLMGenerator can build'):
        backend.logits(np.array([[2, 4, 5]], dtype=np.int64), np.array([[0, 1, 2]], dtype=np.int64))
