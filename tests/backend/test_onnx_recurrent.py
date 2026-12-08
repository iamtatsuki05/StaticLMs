"""The `onnx` backend for the RWKV-7 body: the exported graphs give PyTorch's greedy tokens and scores, read a prompt
of any length as one token at a time does, share one weight file, and refuse files that differ from the export."""

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
import torch

import staticlms.backend.recurrent_onnx as recurrent
from staticlms import (
    StaticLMConfig,
    StaticLMForCausalLM,
    StaticLMGenerator,
    StaticLMTextGenerator,
    export_dynamic_quantized_onnx_model,
    export_onnx_model,
)
from staticlms.backend.recurrent_onnx import CHUNK_LENGTHS, GRAPHS, RecurrentOnnxBackend, dplr_chunks
from staticlms.models.mixer_body.modeling_mixer_body import CHUNK, dplr_step
from tests.backend.test_onnx import serve_as_hub
from tests.text_configs import SMALL_RWKV7
from tests.text_data import save_tokenizer

onnx = pytest.importorskip('onnx')
pytest.importorskip('onnxruntime')
pytest.importorskip('onnxscript')

# The first test on the module's export, and each test that exports, exports four graphs with the dynamo exporter.
pytestmark = pytest.mark.timeout(300)

V, D = 60, 8
NEW_TOKENS = 40
INT8_SET = {f'{graph}_qint8_output.onnx' for graph in GRAPHS} | {'weights_qint8_output.bin'}


def save_rwkv7(directory: Path) -> StaticLMForCausalLM:
    """Save a model of two RWKV-7 layers, every parameter moved off its initialisation: RWKV-7 starts many at exact
    ones and zeros, which the export would fold away and which would make a layer pass its input through."""
    torch.manual_seed(0)
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7)
    model = StaticLMForCausalLM(config, torch.randn(V, D)).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.3)
    model.save_pretrained(directory)
    return model


@pytest.fixture(scope='module')
def exported(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A saved model with its float32 and int8 graphs, exported once; tests that change files copy it."""
    directory = tmp_path_factory.mktemp('rwkv7')
    save_rwkv7(directory)
    export_onnx_model(str(directory))
    export_dynamic_quantized_onnx_model(str(directory), layers='output')
    return directory


def copied(exported: Path, tmp_path: Path) -> Path:
    shutil.copytree(exported, tmp_path / 'model')
    return tmp_path / 'model'


def prompt(length: int, batch: int = 2, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, V, (batch, length), dtype=np.int64)


def one_at_a_time(backend: Any, ids: np.ndarray) -> np.ndarray:
    """The scores after each token of `ids`, read one token per call."""
    backend.reset()
    unread = np.empty((len(ids), 1), dtype=np.int64)
    return np.stack([backend.logits(ids[:, t : t + 1], unread) for t in range(ids.shape[1])], axis=1)


@pytest.mark.parametrize('length', [CHUNK, 3 * CHUNK])
def test_the_exported_form_of_the_chunk_recurrence_is_the_step_recurrence(length: int) -> None:
    generator = torch.Generator().manual_seed(0)

    def r(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator)

    q, k, v = r(2, 3, length, 8), r(2, 3, length, 8) / 8**0.5, r(2, 3, length, 8)
    log_w = -0.6 * torch.sigmoid(r(2, 3, length, 8))
    removal = torch.nn.functional.normalize(r(2, 3, length, 8), dim=-1)
    a, b = -removal, removal * torch.sigmoid(r(2, 3, length, 8))
    start = r(2, 3, 8, 8) * 0.3
    state, expected = start, []
    for t in range(length):
        out, state = dplr_step(state, q[:, :, t], k[:, :, t], v[:, :, t], log_w[:, :, t], a[:, :, t], b[:, :, t])
        expected.append(out)

    got, last = dplr_chunks(start, q, k, v, log_w, a, b)

    torch.testing.assert_close(got, torch.stack(expected, 2), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(last, state, rtol=1e-4, atol=1e-4)


def test_onnx_generates_the_greedy_tokens_of_torch(exported: Path) -> None:
    ids = prompt(23)
    torch_generator = StaticLMGenerator.from_pretrained(str(exported))
    onnx_generator = StaticLMGenerator.from_pretrained(str(exported), backend='onnx')

    tokens = onnx_generator.generate(ids, max_new_tokens=NEW_TOKENS)

    assert isinstance(onnx_generator.backend, RecurrentOnnxBackend)
    np.testing.assert_array_equal(tokens, torch_generator.generate(ids, max_new_tokens=NEW_TOKENS))
    model = StaticLMForCausalLM.from_pretrained(exported)
    rereading = model.generate(torch.from_numpy(ids), max_new_tokens=NEW_TOKENS, do_sample=False, use_cache=False)
    np.testing.assert_array_equal(tokens, rereading.numpy())
    assert len(set(tokens[:, 23:].ravel().tolist())) > 1


@pytest.mark.parametrize(
    'length',
    [64 + 16 + 16 + 5, 64, 16 + 16 + 7, 16, 9, 1],
    ids=['past-a-chunk', 'one-chunk', 'between-chunks', 'one-small-chunk', 'below-the-small-chunk', 'one-token'],
)
def test_a_prompt_of_any_length_scores_as_one_token_at_a_time(exported: Path, length: int) -> None:
    backend = RecurrentOnnxBackend.from_pretrained(str(exported))
    ids = prompt(length + 3)
    stepped = one_at_a_time(backend, ids)

    backend.reset()
    unread = np.empty((2, 0), dtype=np.int64)
    at_once = [backend.logits(ids[:, :length], unread)]
    at_once += [backend.logits(ids[:, t : t + 1], unread) for t in range(length, length + 3)]

    expected = stepped[:, length - 1 :]
    assert np.abs(expected).max() > 1  # scores that a pass-through body would not give
    np.testing.assert_allclose(np.stack(at_once, axis=1), expected, rtol=0, atol=1e-4)


def test_each_row_of_a_batch_scores_as_it_would_alone(exported: Path) -> None:
    backend = RecurrentOnnxBackend.from_pretrained(str(exported))
    ids = prompt(85, batch=3)
    unread = np.empty((3, 0), dtype=np.int64)

    batch = backend.logits(ids, unread)

    for row in range(3):
        backend.reset()
        np.testing.assert_allclose(batch[row : row + 1], backend.logits(ids[row : row + 1], unread[:1]), atol=1e-5)


def test_the_graphs_share_one_weight_file_written_once_per_content(exported: Path) -> None:
    onnx_dir = exported / 'onnx'
    stored: dict[str, dict[str, dict[str, str]]] = {}
    for graph in GRAPHS:
        model = onnx.load(str(onnx_dir / f'{graph}.onnx'), load_external_data=False)
        stored[graph] = {
            t.name: {e.key: e.value for e in t.external_data} | {'dims': str(list(t.dims))}
            for t in model.graph.initializer
            if t.external_data
        }
    weights = (onnx_dir / 'weights.bin').read_bytes()
    places = {(s['offset'], s['length']) for found in stored.values() for s in found.values()}
    contents = [weights[int(offset) : int(offset) + int(length)] for offset, length in places]

    assert all(s['location'] == 'weights.bin' for found in stored.values() for s in found.values())
    assert len(set(contents)) == len(contents)
    # The output layer, (H, V), is the largest matrix, which every scoring graph reads from the same bytes.
    output = {
        graph: {
            (s['offset'], s['length']) for s in found.values() if s['dims'] == f'[{SMALL_RWKV7["hidden_size"]}, {V}]'
        }
        for graph, found in stored.items()
        if graph != 'body_step'
    }
    assert len(set().union(*output.values())) == 1, output


def test_the_int8_graphs_share_their_own_weight_file_with_the_output_layer_once(exported: Path) -> None:
    onnx_dir = exported / 'onnx'
    int8: dict[str, set[tuple[str, str]]] = {}
    for graph in ('step', *(f'chunk_{n}' for n in CHUNK_LENGTHS)):
        model = onnx.load(str(onnx_dir / f'{graph}_qint8_output.onnx'), load_external_data=False)
        int8[graph] = {
            ({e.key: e.value for e in t.external_data}['location'], t.name)
            for t in model.graph.initializer
            if t.data_type == onnx.TensorProto.INT8 and t.external_data
        }
        assert sum(n.op_type == 'MatMulInteger' for n in model.graph.node) == 1
    recorded = json.loads((onnx_dir / 'export_config.json').read_text())['sha256']

    assert INT8_SET <= set(recorded)
    assert all({location for location, _ in found} == {'weights_qint8_output.bin'} for found in int8.values())


def test_the_int8_output_layer_runs_and_mostly_agrees_with_float(exported: Path) -> None:
    ids = prompt(23)
    float_tokens = StaticLMGenerator.from_pretrained(str(exported), backend='onnx').generate(ids, max_new_tokens=20)

    int8 = StaticLMGenerator.from_pretrained(str(exported), backend='onnx', model_kwargs={'quantize': 'output'})
    tokens = int8.generate(ids, max_new_tokens=20)

    assert tokens.shape == float_tokens.shape
    np.testing.assert_array_equal(tokens[:, :23], ids)
    # One rounding of the output layer per token: the int8 graphs choose the float tokens nearly always.
    assert (tokens[:, 23:] == float_tokens[:, 23:]).mean() > 0.5


@pytest.mark.parametrize('file', ['weights.bin', 'chunk_16.onnx', 'weights_qint8_output.bin'])
def test_a_file_that_differs_from_the_export_is_refused(exported: Path, tmp_path: Path, file: str) -> None:
    directory = copied(exported, tmp_path)
    path = directory / 'onnx' / file
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(bytes(data))
    quantize: Literal['output'] | None = 'output' if 'qint8' in file else None

    with pytest.raises(ValueError, match=f'onnx/{file} in .* differs from the file export_onnx_model wrote'):
        RecurrentOnnxBackend.from_pretrained(str(directory), quantize=quantize)


def test_graphs_of_other_weights_are_refused(exported: Path, tmp_path: Path) -> None:
    directory = copied(exported, tmp_path)
    model = StaticLMForCausalLM.from_pretrained(directory)
    with torch.no_grad():
        model.lm_head.weight.add_(1.0)
    model.save_pretrained(directory)

    with pytest.raises(ValueError, match='was exported from other weights than its model.safetensors'):
        StaticLMGenerator.from_pretrained(str(directory), backend='onnx')


def test_an_export_that_scores_otherwise_than_the_model_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_rwkv7(tmp_path)
    real = recurrent.dplr_chunks

    def wrong(state: torch.Tensor, *rest: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, state = real(state, *rest)
        # Each position given the output of the one before: the norm after the recurrence would undo a scale.
        return out.roll(1, dims=2), state

    monkeypatch.setattr(recurrent, 'dplr_chunks', wrong)

    with pytest.raises(ValueError, match='the exported graphs score otherwise than the model'):
        export_onnx_model(str(tmp_path))
    assert not (tmp_path / 'onnx').exists()


def test_a_model_without_an_export_is_exported_in_memory_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    save_rwkv7(tmp_path)
    ids = prompt(19)
    expected = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=10)

    with caplog.at_level(logging.WARNING, logger='staticlms.backend.recurrent_onnx'):
        generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx')

    np.testing.assert_array_equal(generator.generate(ids, max_new_tokens=10), expected)
    assert f'No ONNX export found in {str(tmp_path)!r}' in caplog.text
    assert f'export_onnx_model({str(tmp_path)!r})' in caplog.text
    assert not (tmp_path / 'onnx').exists()


def test_missing_int8_graphs_are_quantized_in_memory_from_the_saved_export(
    exported: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # The model as export_onnx_model leaves it: the float32 graphs alone.
    shutil.copytree(exported, tmp_path, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*qint8*'))
    config_path = tmp_path / 'onnx' / 'export_config.json'
    config = json.loads(config_path.read_text())
    config['sha256'] = {file: sha for file, sha in config['sha256'].items() if 'qint8' not in file}
    config_path.write_text(json.dumps(config))
    saved = sorted(p.name for p in (tmp_path / 'onnx').iterdir())

    with caplog.at_level(logging.WARNING, logger='staticlms.backend.recurrent_onnx'):
        backend = RecurrentOnnxBackend.from_pretrained(str(tmp_path), quantize='output')

    assert backend.logits(prompt(5), np.empty((2, 0), dtype=np.int64)).shape == (2, V)
    assert 'No int8 graphs found' in caplog.text and 'No ONNX export found' not in caplog.text
    assert sorted(p.name for p in (tmp_path / 'onnx').iterdir()) == saved


def test_a_new_export_drops_the_int8_graphs_from_the_record(exported: Path, tmp_path: Path) -> None:
    directory = copied(exported, tmp_path)

    export_onnx_model(str(directory))

    recorded = json.loads((directory / 'onnx' / 'export_config.json').read_text())['sha256']
    assert not INT8_SET & set(recorded)


def test_the_export_is_read_from_the_hub(exported: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights = json.loads((exported / 'onnx' / 'export_config.json').read_text())['weights_sha256']
    serve_as_hub(monkeypatch, exported, weights)
    ids = prompt(21)
    expected = RecurrentOnnxBackend.from_pretrained(str(exported)).logits(ids, ids)

    backend = RecurrentOnnxBackend.from_pretrained('someone/rwkv7')

    np.testing.assert_array_equal(backend.logits(ids, ids), expected)


@pytest.mark.parametrize(
    ('call', 'message'),
    [
        (
            lambda d: StaticLMGenerator.from_pretrained(d, backend='onnx', model_kwargs={'quantize': 'linear'}),
            "quantize must be 'output'",
        ),
        (lambda d: export_dynamic_quantized_onnx_model(d, layers='linear'), "with layers='output' only"),
        (lambda d: export_onnx_model(d, scores='chosen'), "scores='last' only"),
    ],
    ids=['int8-linear-backend', 'int8-linear-export', 'chosen-scores'],
)
def test_what_the_recurrent_export_does_not_write_is_refused(
    exported: Path, tmp_path: Path, call: Any, message: str
) -> None:
    directory = copied(exported, tmp_path)
    with pytest.raises(ValueError, match=message):
        call(str(directory))


def test_the_text_generator_runs_the_graphs_with_the_start_token(exported: Path, tmp_path: Path) -> None:
    directory = copied(exported, tmp_path)
    save_tokenizer(directory, V)
    texts = {}
    for backend in ('torch', 'onnx'):
        generator = StaticLMTextGenerator.from_pretrained(str(directory), backend=backend, add_start_token=True)
        texts[backend] = generator(['w1 w2 w3', 'w4'], max_new_tokens=12)

    assert isinstance(generator.generator.backend, RecurrentOnnxBackend)
    assert generator.start_ids == [2]  # [CLS] of the test tokenizer
    assert texts['onnx'] == texts['torch'] and all(texts['onnx'])


def test_int8_graphs_are_made_from_a_hub_export_of_the_float_graphs(
    exported: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    hub = tmp_path / 'hub'
    shutil.copytree(exported, hub, ignore=shutil.ignore_patterns('*qint8*'))
    config_path = hub / 'onnx' / 'export_config.json'
    config = json.loads(config_path.read_text())
    config['sha256'] = {file: sha for file, sha in config['sha256'].items() if 'qint8' not in file}
    config_path.write_text(json.dumps(config))
    serve_as_hub(monkeypatch, hub, config['weights_sha256'])
    ids = prompt(21)
    expected = RecurrentOnnxBackend.from_pretrained(str(exported), quantize='output').logits(ids, ids)

    with caplog.at_level(logging.WARNING, logger='staticlms.backend.recurrent_onnx'):
        backend = RecurrentOnnxBackend.from_pretrained('someone/rwkv7', quantize='output')

    np.testing.assert_array_equal(backend.logits(ids, ids), expected)
    assert 'No int8 graphs found' in caplog.text and 'No ONNX export found' not in caplog.text
    assert "export_dynamic_quantized_onnx_model('someone/rwkv7', layers='output', push_to_hub=True" in caplog.text


def test_dplr_chunks_runs_on_accelerator_when_available() -> None:
    device = (
        torch.device('cuda')
        if torch.cuda.is_available()
        else torch.device('mps')
        if torch.backends.mps.is_available()
        else None
    )
    if device is None:
        pytest.skip('no CUDA or MPS accelerator available')
    generator = torch.Generator().manual_seed(0)
    q = torch.randn(1, 2, CHUNK, 8, generator=generator)
    k = torch.randn(1, 2, CHUNK, 8, generator=generator) / 8**0.5
    v = torch.randn(1, 2, CHUNK, 8, generator=generator)
    log_w = -0.5 * torch.sigmoid(torch.randn(1, 2, CHUNK, 8, generator=generator))
    removal = torch.nn.functional.normalize(torch.randn(1, 2, CHUNK, 8, generator=generator), dim=-1)
    a, b = -removal, removal * 0.5
    state = torch.zeros(1, 2, 8, 8)

    cpu_out, cpu_state = dplr_chunks(state, q, k, v, log_w, a, b)
    acc_out, acc_state = dplr_chunks(*(t.to(device) for t in (state, q, k, v, log_w, a, b)))

    assert acc_out.device.type == device.type
    torch.testing.assert_close(acc_out.cpu(), cpu_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(acc_state.cpu(), cpu_state, rtol=1e-4, atol=1e-4)


def test_recurrent_export_leaves_caller_model_untouched_and_backend_validates_inputs(
    exported: Path, tmp_path: Path
) -> None:
    from staticlms.backend import onnx_export_refusal, onnx_family
    from staticlms.backend.recurrent_onnx import export_recurrent

    model = StaticLMForCausalLM.from_pretrained(exported).to(dtype=torch.bfloat16).train()
    export_recurrent(model, tmp_path / 'out', None)
    assert model.training is True
    assert next(model.parameters()).dtype == torch.bfloat16

    assert onnx_family(model.config).backend_cls is RecurrentOnnxBackend
    assert onnx_export_refusal(model.config) is None
    assert onnx_export_refusal({'model_type': 'mixer_body', 'mixers': ['rwkv7']}) is None
    assert (
        onnx_export_refusal(
            {'model_type': 'static_lm', 'text_config': {'model_type': 'mixer_body', 'mixers': ['rwkv7']}}
        )
        is None
    )
    assert onnx_export_refusal({'model_type': 'gpt2'}) is None
    assert 'rwkv7 mixers only' in (onnx_export_refusal({'model_type': 'mixer_body', 'mixers': ['other']}) or '')
    assert "not 'unknown'" in (onnx_export_refusal({'model_type': 'unknown'}) or '')

    with pytest.raises(ValueError, match='file_name=.*4-graph set'):
        StaticLMGenerator.from_pretrained(str(exported), backend='onnx', model_kwargs={'file_name': 'custom.onnx'})

    backend = RecurrentOnnxBackend.from_pretrained(str(exported), num_threads=2)
    assert backend.num_threads == 2
    for bad in (np.empty((2, 0), dtype=np.int64), np.empty((0, 3), dtype=np.int64), np.array([1, 2])):
        with pytest.raises(ValueError, match='non-empty'):
            backend.logits(bad, np.empty((0, 0), dtype=np.int64))
    backend.logits(prompt(4, batch=2), np.empty((2, 0), dtype=np.int64))
    with pytest.raises(ValueError, match='batch size 3 differs from cached batch size 2'):
        backend.logits(prompt(1, batch=3), np.empty((3, 0), dtype=np.int64))
