"""The `onnx` backend and `export_onnx_model`: the same greedy tokens and scores as PyTorch, and where the files go."""

import copy
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import numpy as np
import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled, RemoteEntryNotFoundError

import staticlms.backend.onnx as onnx_backend
from staticlms import StaticLMForCausalLM, StaticLMGenerator, export_onnx_model
from staticlms.backend.onnx import ONNX_FORMAT, ONNX_OPSET, DecodeBatch, OnnxBackend, ScoredPositions
from staticlms.generator import TorchBackend
from staticlms.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS
from tests.backend.models import BODIES, MAX_POSITIONS, OUTPUTS, prompt, save_model

pytest.importorskip('onnxruntime')
pytest.importorskip('onnxscript')

NEW_TOKENS = 40


class Exported(Exception):
    """Raised by a stand-in for the export, to stop there."""


def not_found(filename: str) -> RemoteEntryNotFoundError:
    return RemoteEntryNotFoundError(
        f'404 {filename}', response=httpx2.Response(404, request=httpx2.Request('GET', 'https://hf.co'))
    )


def serve_as_hub(monkeypatch: pytest.MonkeyPatch, files: Path, weights_sha256: str | None) -> None:
    """Answer the backend's Hub calls for any repository id from the files under `files`, with `weights_sha256` as
    the LFS hash of `model.safetensors` (`None`: as offline)."""

    def download(repo_id: str, filename: str, **kwargs: Any) -> str:
        if not (files / filename).is_file():
            raise not_found(filename)
        return str(files / filename)

    def paths_info(self: object, repo_id: str, paths: list[str], **kwargs: Any) -> list[Any]:
        if weights_sha256 is None:
            raise OfflineModeIsEnabled('offline')
        return [SimpleNamespace(lfs=SimpleNamespace(sha256=weights_sha256))]

    monkeypatch.setattr('staticlms.backend.onnx.hf_hub_download', download)
    monkeypatch.setattr('huggingface_hub.HfApi.get_paths_info', paths_info)


def retrain(directory: Path) -> None:
    """Save other weights over the model in `directory`, as training on would."""
    model = StaticLMForCausalLM.from_pretrained(directory)
    with torch.no_grad():
        model.lm_head.weight.add_(1.0)
    model.save_pretrained(directory)


def sharpen(directory: Path) -> None:
    """Scale the matrices of the model in `directory` by 8 and save it again. The small random weights of the test
    models attend almost evenly, so that a wrong scale of the attention scores barely moves the scores."""
    model = StaticLMForCausalLM.from_pretrained(directory)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() >= 2:
                parameter.mul_(8.0)
    model.save_pretrained(directory)


def shift_biases(directory: Path) -> None:
    """Draw the biases of the model in `directory`, which transformers starts at 0, and save it again, so that a step
    that leaves a bias out scores otherwise."""
    model = StaticLMForCausalLM.from_pretrained(directory)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith('.bias'):
                parameter.copy_(torch.randn(parameter.shape, generator=generator))
    model.save_pretrained(directory)


def step_logits(backend: Any, tokens: np.ndarray, prefill: int) -> np.ndarray:
    """`(B, T - prefill + 1, V)` scores along `tokens`: the first `prefill` tokens at once, then one at a time."""
    backend.reset()
    length = tokens.shape[1]
    positions = np.broadcast_to(np.arange(length), tokens.shape).copy()
    scores = [backend.logits(tokens[:, :prefill], positions[:, :prefill])]
    for t in range(prefill, length):
        scores.append(backend.logits(tokens[:, t : t + 1], positions[:, t : t + 1]))
    return np.stack(scores, axis=1)


@pytest.mark.parametrize('output', sorted(OUTPUTS))
@pytest.mark.parametrize('body', sorted(BODIES))
def test_onnx_generates_what_torch_generates(tmp_path: Path, body: str, output: str) -> None:
    save_model(tmp_path, body, output)
    export_onnx_model(str(tmp_path))
    ids = prompt().numpy()
    torch_generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    onnx_generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx')

    tokens = torch_generator.generate(ids, max_new_tokens=NEW_TOKENS)

    np.testing.assert_array_equal(onnx_generator.generate(ids, max_new_tokens=NEW_TOKENS), tokens)
    prefill = ids.shape[1]
    expected = step_logits(torch_generator.backend, tokens, prefill)
    np.testing.assert_allclose(step_logits(onnx_generator.backend, tokens, prefill), expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize('body', sorted(BODIES))
def test_onnx_scores_a_tied_output_as_torch(tmp_path: Path, body: str) -> None:
    # The output layer reads the input's learned table, which the graph holds once.
    save_model(tmp_path, body, input_embedding='learned', output_embedding='tied')
    export_onnx_model(str(tmp_path))
    tokens = prompt().numpy()
    torch_generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    onnx_generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx')

    expected = step_logits(torch_generator.backend, tokens, 2)

    np.testing.assert_allclose(step_logits(onnx_generator.backend, tokens, 2), expected, rtol=0, atol=1e-4)


BODY_OPTIONS = {
    'gpt2 scaled by the inverse layer index': ('gpt2', {'scale_attn_by_inverse_layer_idx': True}),
    'llama with a head size other than width / heads': ('llama', {'head_dim': 8}),
    'llama with one kv head': ('llama', {'num_key_value_heads': 1}),
    'lfm2 with convolution biases': ('lfm2', {'conv_bias': True}),
    'lfm2 with a kernel of 5': ('lfm2', {'conv_L_cache': 5}),
    'lfm2 with one kv head': ('lfm2', {'num_key_value_heads': 1}),
}
"""Transformer options that the step reads, by test id, as `(body, text_config fields)`."""


@pytest.mark.parametrize(('body', 'options'), BODY_OPTIONS.values(), ids=BODY_OPTIONS.keys())
def test_onnx_scores_as_torch_with_the_options_the_step_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, options: dict[str, Any]
) -> None:
    monkeypatch.setitem(BODIES, 'other', BODIES[body] | options)
    save_model(tmp_path, 'other')
    sharpen(tmp_path)
    shift_biases(tmp_path)
    export_onnx_model(str(tmp_path))
    ids = prompt().numpy()
    torch_generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    onnx_generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx')

    tokens = torch_generator.generate(ids, max_new_tokens=NEW_TOKENS)

    np.testing.assert_array_equal(onnx_generator.generate(ids, max_new_tokens=NEW_TOKENS), tokens)
    expected = step_logits(torch_generator.backend, tokens, ids.shape[1])
    np.testing.assert_allclose(step_logits(onnx_generator.backend, tokens, ids.shape[1]), expected, rtol=0, atol=1e-4)


def test_an_export_whose_step_scores_otherwise_than_the_model_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_model(tmp_path)
    sharpen(tmp_path)
    attend = onnx_backend._attend
    # A step that scales attention otherwise than the model, as a setting the step does not read would.
    monkeypatch.setattr(onnx_backend, '_attend', lambda query, *args: attend(2 * query, *args))

    with pytest.raises(ValueError, match='scores differ from the model by up to'):
        export_onnx_model(str(tmp_path))
    assert not (tmp_path / 'onnx' / 'model.onnx').exists()


@pytest.mark.parametrize('scores', ['last', 'chosen'])
def test_an_export_whose_scores_go_wrong_once_the_cache_grows_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scores: ScoredPositions
) -> None:
    save_model(tmp_path)
    sharpen(tmp_path)
    write = OnnxBackend._write

    def grown_wrong(self: OnnxBackend, states: list[np.ndarray], count: int, keep: np.ndarray) -> None:
        # Buffers that grow past their first chunk with the positions after the history attended, as a step or a
        # growth that mishandled the padding would leave them.
        capacity = self._bias.shape[1]
        write(self, states, count, keep)
        if 0 < capacity < self._bias.shape[1]:
            self._bias[:, self._length :] = 0

    monkeypatch.setattr(OnnxBackend, '_write', grown_wrong)

    with pytest.raises(ValueError, match='scores differ from the model by up to'):
        export_onnx_model(str(tmp_path), scores=scores)


@pytest.mark.parametrize('body', sorted(BODIES))
def test_a_prompt_at_once_scores_as_one_token_at_a_time(tmp_path: Path, body: str) -> None:
    save_model(tmp_path, body)
    export_onnx_model(str(tmp_path))
    tokens = prompt(length=12).numpy()
    for backend in (OnnxBackend.from_pretrained(str(tmp_path)), TorchBackend.from_pretrained(str(tmp_path))):
        at_once = step_logits(backend, tokens, prefill=8)
        one_by_one = step_logits(backend, tokens, prefill=1)[:, 7:]
        np.testing.assert_allclose(at_once, one_by_one, rtol=0, atol=1e-5)


@pytest.mark.parametrize('input_embedding', sorted(INPUT_EMBEDDINGS))
@pytest.mark.parametrize('body', sorted(BODIES))
def test_onnx_generates_what_torch_generates_from_every_input(tmp_path: Path, body: str, input_embedding: str) -> None:
    save_model(tmp_path, body, input_embedding=input_embedding)
    export_onnx_model(str(tmp_path))
    ids = prompt().numpy()

    tokens = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=NEW_TOKENS)

    onnx_generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx')
    np.testing.assert_array_equal(onnx_generator.generate(ids, max_new_tokens=NEW_TOKENS), tokens)


@pytest.mark.parametrize(
    ('text_config', 'match'),
    [
        (
            {'model_type': 'qwen2', 'hidden_size': 16, 'num_hidden_layers': 1, 'num_attention_heads': 2,
             'num_key_value_heads': 2, 'intermediate_size': 32, 'vocab_size': 1},
            "exports a GPT-2, Llama or LFM2 Transformer, not 'qwen2'; run this model with the torch backend",
        ),
        (
            BODIES['lfm2'] | {'layer_types': ['conv'] * 3},
            r"does not export an LFM2 without an attention layer \(layer_types: \['conv', 'conv', 'conv'\]\)",
        ),
        (BODIES['lfm2'] | {'is_causal': False}, r'attends in both directions \(is_causal: False\)'),
        (
            BODIES['lfm2'] | {'layer_types': ['conv', 'sliding_attention', 'full_attention']},
            r"attends within a window \(layer_types: \['conv', 'sliding_attention', 'full_attention'\]\)",
        ),
        (
            BODIES['gpt2'] | {'add_cross_attention': True},
            r'does not export a GPT-2 with cross-attention \(add_cross_attention\)',
        ),
        (BODIES['gpt2'] | {'is_causal': False}, r'attends in both directions \(is_causal: False\)'),
        (BODIES['llama'] | {'is_causal': False}, r'attends in both directions \(is_causal: False\)'),
        (BODIES['gpt2'] | {'sliding_window': 4}, r'attends within a window \(sliding_window: 4\)'),
        (BODIES['llama'] | {'sliding_window': 4}, r'attends within a window \(sliding_window: 4\)'),
        (
            BODIES['llama'] | {'sliding_window': 4, 'layer_types': ['sliding_attention', 'full_attention']},
            r"attends within a window \(layer_types: \['sliding_attention', 'full_attention'\]\)",
        ),
        (
            BODIES['llama'] | {'rope_parameters': {'rope_type': 'dynamic', 'factor': 2.0, 'rope_theta': 10000.0}},
            r"rotary embedding of rope_type 'dynamic'",
        ),
    ],
    ids=[
        'qwen2', 'lfm2 without attention', 'lfm2 not causal', 'lfm2 sliding layer', 'gpt2 with cross-attention',
        'gpt2 not causal', 'llama not causal', 'gpt2 sliding window',
        'llama sliding window', 'llama sliding layer', 'llama dynamic rope',
    ],
)  # fmt: skip
def test_a_transformer_the_step_is_not_written_for_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text_config: dict[str, Any], match: str
) -> None:
    monkeypatch.setitem(BODIES, 'other', text_config)
    save_model(tmp_path, 'other')

    with pytest.raises(ValueError, match=match):
        export_onnx_model(str(tmp_path))
    assert not (tmp_path / 'onnx').exists()


@pytest.mark.parametrize('body', sorted(BODIES))
def test_onnx_generates_what_torch_generates_up_to_the_last_position(tmp_path: Path, body: str) -> None:
    save_model(tmp_path, body)
    export_onnx_model(str(tmp_path))
    ids = prompt(batch=3).numpy()
    new_tokens = MAX_POSITIONS - ids.shape[1] + 1

    tokens = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=new_tokens)

    onnx_generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx')
    np.testing.assert_array_equal(onnx_generator.generate(ids, max_new_tokens=new_tokens), tokens)


@pytest.mark.parametrize('body', sorted(set(BODIES) - {'lfm2'}))
def test_rows_with_histories_of_different_lengths_score_as_each_row_alone(tmp_path: Path, body: str) -> None:
    save_model(tmp_path, body)
    export_onnx_model(str(tmp_path))
    backend = OnnxBackend.from_pretrained(str(tmp_path))
    torch_generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    prompts = [prompt(1, length, seed=length).numpy()[0] for length in (6, 3, 1)]
    width = max(map(len, prompts))
    # Left-padded prompts; the second row then sits out the second step, a gap in the middle of its history.
    ids = np.stack([np.pad(p, (width - len(p), 0)) for p in prompts])
    mask = np.stack([np.arange(width) >= width - len(p) for p in prompts]).astype(np.int64)
    positions = np.maximum(mask.cumsum(axis=1) - 1, 0)
    steps = [np.ones(3, dtype=np.int64), np.array([1, 0, 1]), np.ones(3, dtype=np.int64), np.ones(3, dtype=np.int64)]

    backend.reset()
    scores = [backend.logits(ids, positions, mask)]
    tokens: list[list[int]] = [[] for _ in prompts]
    lengths = mask.sum(axis=1)
    # The scores of each row's last token: a row that sits out a step has meaningless scores there.
    last = scores[0]
    for active in steps:
        new = last.argmax(axis=-1)
        for row in np.flatnonzero(active):
            tokens[row].append(int(new[row]))
        scores.append(backend.logits(new[:, None], lengths[:, None], active[:, None]))
        last = np.where(active[:, None] == 1, scores[-1], last)
        lengths = lengths + active

    for row, p in enumerate(prompts):
        backend.reset()
        alone = [backend.logits(p[None], np.arange(len(p))[None])]
        for position, token in enumerate(tokens[row], start=len(p)):
            alone.append(backend.logits(np.array([[token]]), np.array([[position]])))
        batched = [scores[0][row]] + [s[row] for s, active in zip(scores[1:], steps, strict=True) if active[row]]
        np.testing.assert_allclose(np.stack(batched), np.concatenate(alone), rtol=0, atol=1e-5)
        greedy = torch_generator.generate(p[None], max_new_tokens=len(tokens[row]) + 1)
        np.testing.assert_array_equal(greedy[0, len(p) :], [*tokens[row], alone[-1].argmax()])


def test_a_padded_position_is_refused_for_a_model_with_short_convolutions(tmp_path: Path) -> None:
    save_model(tmp_path, 'lfm2')
    backend = OnnxBackend.from_pretrained(str(tmp_path))
    ids = prompt().numpy()
    positions = np.broadcast_to(np.arange(ids.shape[1]), ids.shape)
    mask = np.ones_like(ids)
    mask[1, 0] = 0

    with pytest.raises(ValueError, match='short convolutions, which read every position of a row'):
        backend.logits(ids, positions, mask)
    # A mask that pads nothing is accepted.
    assert backend.logits(ids, positions, np.ones_like(ids)).shape == (2, 60)


def test_export_writes_the_model_and_its_config(tmp_path: Path) -> None:
    save_model(tmp_path)

    export_onnx_model(str(tmp_path))

    assert (tmp_path / 'onnx' / 'model.onnx').is_file()
    config = json.loads((tmp_path / 'onnx' / 'export_config.json').read_text())
    assert config['format'] == ONNX_FORMAT == 2
    assert config['opset'] == ONNX_OPSET == 20
    assert config['torch'] == torch.__version__
    assert {'onnx', 'onnxscript', 'onnxruntime'} <= config.keys()
    assert config['input_names'] == [
        'input_ids', 'position_ids', 'past_bias', 'new_bias',
        'past.0.key', 'past.0.value', 'past.1.key', 'past.1.value',
    ]  # fmt: skip
    assert config['output_names'] == ['logits', 'new.0.key', 'new.0.value', 'new.1.key', 'new.1.value']


def test_an_lfm2_export_names_the_states_of_each_layer(tmp_path: Path) -> None:
    save_model(tmp_path, 'lfm2')

    export_onnx_model(str(tmp_path))

    config = json.loads((tmp_path / 'onnx' / 'export_config.json').read_text())
    states = ['0.conv', '1.key', '1.value', '2.conv']
    assert config['input_names'] == [
        'input_ids',
        'position_ids',
        'past_bias',
        'new_bias',
        *(f'past.{s}' for s in states),
    ]
    assert config['output_names'] == ['logits', *(f'new.{s}' for s in states)]


def test_a_missing_onnx_file_is_exported_with_a_warning_to_save_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    save_model(tmp_path)
    ids = prompt().numpy()
    expected = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=10)

    with caplog.at_level(logging.WARNING, logger='staticlms.backend.onnx'):
        generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx')

    assert f"No 'model.onnx' found in {str(tmp_path)!r}. Exporting the model to ONNX." in caplog.text
    assert f'Do so with `export_onnx_model({str(tmp_path)!r})`.' in caplog.text
    # The export is kept in memory: the generator does not write into the model's directory.
    assert not (tmp_path / 'onnx').exists()
    np.testing.assert_array_equal(generator.generate(ids, max_new_tokens=10), expected)


@pytest.mark.parametrize('file_name', ['other.onnx', 'onnx/other.onnx'])
def test_file_name_picks_another_onnx_file(tmp_path: Path, caplog: pytest.LogCaptureFixture, file_name: str) -> None:
    save_model(tmp_path)
    export_onnx_model(str(tmp_path))
    (tmp_path / 'onnx' / 'model.onnx').rename(tmp_path / 'onnx' / 'other.onnx')

    with caplog.at_level(logging.WARNING, logger='staticlms.backend.onnx'):
        generator = StaticLMGenerator.from_pretrained(
            str(tmp_path), backend='onnx', model_kwargs={'file_name': file_name, 'num_threads': 2}
        )

    assert [r.message for r in caplog.records if r.name.startswith('staticlms')] == []
    assert isinstance(generator.backend, OnnxBackend)
    assert generator.backend.session.get_session_options().intra_op_num_threads == 2


def test_a_missing_file_other_than_model_onnx_is_an_error(tmp_path: Path) -> None:
    save_model(tmp_path)

    with pytest.raises(FileNotFoundError, match='write it with export_dynamic_quantized_onnx_model'):
        OnnxBackend.from_pretrained(str(tmp_path), file_name='onnx/model_qint8_output.onnx')
    assert not (tmp_path / 'onnx').exists()


def test_a_hub_file_that_is_missing_is_exported_but_an_unreachable_hub_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(repo_id: str, filename: str, **kwargs: Any) -> str:
        raise not_found(filename)

    def offline(repo_id: str, filename: str, **kwargs: Any) -> str:
        raise LocalEntryNotFoundError('offline and not in the cache')

    exported: list[str] = []
    monkeypatch.setattr('staticlms.backend.onnx.hf_hub_download', missing)
    monkeypatch.setattr(
        'staticlms.backend.onnx.StaticLMForCausalLM.from_pretrained', lambda path, **kwargs: exported.append(path)
    )

    def export(model: object, directory: Path, weights_sha256: str | None) -> Path:
        raise Exported

    monkeypatch.setattr('staticlms.backend.onnx._export', export)
    with pytest.raises(Exported):
        OnnxBackend.from_pretrained('user/model')
    assert exported == ['user/model']

    monkeypatch.setattr('staticlms.backend.onnx.hf_hub_download', offline)
    with pytest.raises(LocalEntryNotFoundError):
        OnnxBackend.from_pretrained('user/model')


def test_export_true_exports_even_with_a_file(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    save_model(tmp_path)
    export_onnx_model(str(tmp_path))
    with caplog.at_level(logging.WARNING, logger='staticlms.backend.onnx'):
        StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx', model_kwargs={'export': True})
    assert 'Saving the exported ONNX model is heavily recommended' in caplog.text


def test_export_to_the_hub_uploads_the_onnx_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_model(tmp_path)
    serve_as_hub(monkeypatch, tmp_path, None)
    uploads: list[dict[str, Any]] = []

    def upload_folder(self: object, **kwargs: Any) -> None:
        folder = Path(kwargs['folder_path'])
        config = json.loads((folder / 'export_config.json').read_text())
        uploads.append(kwargs | {'files': sorted(p.name for p in folder.iterdir()), 'config': config})

    monkeypatch.setattr('huggingface_hub.HfApi.upload_folder', upload_folder)

    export_onnx_model(str(tmp_path), push_to_hub=True, create_pr=True)

    assert len(uploads) == 1
    assert uploads[0]['repo_id'] == str(tmp_path)
    assert uploads[0]['path_in_repo'] == 'onnx'
    assert uploads[0]['create_pr'] is True
    assert uploads[0]['files'] == ['export_config.json', 'model.onnx']
    expected = hashlib.sha256((tmp_path / 'model.safetensors').read_bytes()).hexdigest()
    assert uploads[0]['config']['weights_sha256'] == expected
    assert not (tmp_path / 'onnx').exists()


def test_export_without_push_needs_a_local_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='is not a local directory; to export a Hub model, pass push_to_hub=True'):
        export_onnx_model(str(tmp_path / 'missing'))
    save_model(tmp_path)
    with pytest.raises(ValueError, match='create_pr needs push_to_hub=True'):
        export_onnx_model(str(tmp_path), create_pr=True)


def test_an_onnx_file_exported_from_other_weights_is_refused(tmp_path: Path) -> None:
    save_model(tmp_path)
    export_onnx_model(str(tmp_path))
    retrain(tmp_path)

    with pytest.raises(ValueError, match='was exported from other weights than its model.safetensors'):
        StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx')

    ids = prompt().numpy()
    expected = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=10)
    exported = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx', model_kwargs={'export': True})
    np.testing.assert_array_equal(exported.generate(ids, max_new_tokens=10), expected)


def test_a_hub_onnx_file_is_checked_against_the_hub_hash_of_the_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_model(tmp_path)
    export_onnx_model(str(tmp_path))
    exported_from = hashlib.sha256((tmp_path / 'model.safetensors').read_bytes()).hexdigest()

    serve_as_hub(monkeypatch, tmp_path, 'f' * 64)
    with pytest.raises(ValueError, match='was exported from other weights'):
        OnnxBackend.from_pretrained('user/model')
    serve_as_hub(monkeypatch, tmp_path, exported_from)
    OnnxBackend.from_pretrained('user/model')
    # Without the Hub nothing is compared: the files of one cached revision come from one commit.
    serve_as_hub(monkeypatch, tmp_path, None)
    OnnxBackend.from_pretrained('user/model')


@pytest.mark.parametrize('change', ['no config', 'earlier format', 'other opset'])
def test_an_onnx_file_without_its_export_config_is_refused(tmp_path: Path, change: str) -> None:
    save_model(tmp_path)
    export_onnx_model(str(tmp_path))
    config_file = tmp_path / 'onnx' / 'export_config.json'
    if change == 'no config':
        config_file.unlink()
        match = "has no 'onnx/export_config.json'"
    elif change == 'earlier format':
        # As staticlms 0.1.0 wrote it, whose graph took and returned the whole cache.
        config = json.loads(config_file.read_text())
        config_file.write_text(json.dumps({k: v for k, v in config.items() if k != 'format'}))
        match = 'has the graph format 1, which this version of StaticLMs does not run .*export it again'
    else:
        config_file.write_text(json.dumps(json.loads(config_file.read_text()) | {'opset': 17}))
        match = 'is at opset 17, not 20'
    with pytest.raises(ValueError, match=match):
        OnnxBackend.from_pretrained(str(tmp_path))


def test_an_onnx_graph_of_another_kind_is_refused(tmp_path: Path) -> None:
    import onnx

    save_model(tmp_path)
    export_onnx_model(str(tmp_path))
    x = onnx.helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [1])
    y = onnx.helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [1])
    graph = onnx.helper.make_graph([onnx.helper.make_node('Identity', ['x'], ['y'])], 'other', [x], [y])
    onnx.save(
        onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid('', 20)]),
        tmp_path / 'onnx' / 'model.onnx',
    )

    with pytest.raises(ValueError, match=r"inputs \['x'\] and the outputs \['y'\], not those of a graph"):
        OnnxBackend.from_pretrained(str(tmp_path))


@pytest.mark.parametrize(
    'no_hub',
    [
        {'HF_HUB_OFFLINE': '1'},
        # Not offline, but nothing listens there, as on a compute node without internet.
        {'HF_ENDPOINT': 'http://127.0.0.1:9'},
    ],
    ids=['offline', 'unreachable'],
)
def test_an_onnx_file_in_the_hub_cache_loads_without_the_hub(tmp_path: Path, no_hub: dict[str, str]) -> None:
    save_model(tmp_path / 'model')
    export_onnx_model(str(tmp_path / 'model'))
    # The cache as an online load of a repository with onnx/model.onnx leaves it: the files of one snapshot, and a
    # marker that the root has no model.onnx.
    commit = 'a' * 40
    repo = tmp_path / 'cache' / 'models--user--model'
    shutil.copytree(tmp_path / 'model', repo / 'snapshots' / commit)
    (repo / 'refs').mkdir(parents=True)
    (repo / 'refs' / 'main').write_text(commit)
    (repo / '.no_exist' / commit).mkdir(parents=True)
    (repo / '.no_exist' / commit / 'model.onnx').touch()
    code = (
        'from staticlms import StaticLMGenerator\n'
        "generator = StaticLMGenerator.from_pretrained('user/model', backend='onnx')\n"
        'print(generator.generate([[1, 2, 3]], max_new_tokens=5))'
    )
    env = os.environ | {'HF_HUB_CACHE': str(tmp_path / 'cache')} | no_hub
    # A separate process: huggingface_hub reads these variables when it is imported.
    out = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    expected = StaticLMGenerator.from_pretrained(str(tmp_path / 'model')).generate([[1, 2, 3]], max_new_tokens=5)
    assert out.stdout.split('[[')[-1].split(']]')[0].split() == [str(t) for t in expected[0]]


@pytest.fixture(scope='module')
def exported(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp('exported')
    save_model(directory)
    export_onnx_model(str(directory))
    return directory


def usable_cpus(monkeypatch: pytest.MonkeyPatch, count: int, source: str) -> None:
    """Make `count` CPUs usable by the process, read from its CPU affinity (Linux) or from `os.cpu_count` (macOS,
    Windows)."""
    if source == 'affinity':
        monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(count)), raising=False)
        monkeypatch.setattr(os, 'cpu_count', lambda: 64)
    else:
        monkeypatch.delattr(os, 'sched_getaffinity', raising=False)
        monkeypatch.setattr(os, 'cpu_count', lambda: count)


def session_threads(generator: StaticLMGenerator) -> int:
    assert isinstance(generator.backend, OnnxBackend)
    return int(generator.backend.session.get_session_options().intra_op_num_threads)


@pytest.mark.parametrize('source', ['affinity', 'cpu_count'])
@pytest.mark.parametrize(('usable', 'threads'), [(8, 4), (2, 2)])
def test_the_default_thread_count_is_at_most_4_and_the_usable_cpus(
    exported: Path, monkeypatch: pytest.MonkeyPatch, source: str, usable: int, threads: int
) -> None:
    usable_cpus(monkeypatch, usable, source)

    generator = StaticLMGenerator.from_pretrained(str(exported), backend='onnx')

    assert session_threads(generator) == threads


def test_num_threads_0_keeps_onnx_runtimes_default_and_a_positive_count_is_used_as_given(
    exported: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import onnxruntime

    usable_cpus(monkeypatch, 8, 'affinity')

    default = StaticLMGenerator.from_pretrained(str(exported), backend='onnx', model_kwargs={'num_threads': 0})
    six = StaticLMGenerator.from_pretrained(str(exported), backend='onnx', model_kwargs={'num_threads': 6})

    assert session_threads(default) == onnxruntime.SessionOptions().intra_op_num_threads == 0
    assert session_threads(six) == 6


def test_a_negative_num_threads_is_refused(exported: Path) -> None:
    with pytest.raises(ValueError, match='num_threads must be 0 or more, got -1'):
        OnnxBackend.from_pretrained(str(exported), num_threads=-1)


def record_sessions(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record the arguments of every ONNX Runtime session opened from now on, as `{'path', 'options', 'providers',
    'provider_options'}`."""
    import onnxruntime

    real = onnxruntime.InferenceSession
    calls: list[dict[str, Any]] = []

    def recording(path: str, options: Any = None, **kwargs: Any) -> Any:
        calls.append({'path': path, 'options': options, **kwargs})
        return real(path, options, **kwargs)

    monkeypatch.setattr(onnxruntime, 'InferenceSession', recording)
    return calls


def option_values(options: Any) -> dict[str, str]:
    names = [name for name in dir(options) if not name.startswith('_')]
    return {name: str(getattr(options, name)) for name in names if not callable(getattr(options, name))}


SESSION_PATHS = {
    'saved': {},
    'exported in memory': {'export': True},
    'quantized in memory': {'quantize': 'output'},
}
"""The ways `OnnxBackend.from_pretrained` opens a session of the `exported` model, by test id, as `model_kwargs`."""


@pytest.mark.parametrize('kwargs', SESSION_PATHS.values(), ids=SESSION_PATHS.keys())
def test_session_options_are_used_as_given(
    exported: Path, monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any]
) -> None:
    import onnxruntime

    usable_cpus(monkeypatch, 2, 'affinity')
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    before = option_values(options)

    generator = StaticLMGenerator.from_pretrained(
        str(exported), backend='onnx', model_kwargs=kwargs | {'session_options': options}
    )

    assert isinstance(generator.backend, OnnxBackend)
    running = generator.backend.session.get_session_options()
    assert running.graph_optimization_level == onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    # Not the default of staticlms, 2 here: the options set no count, so ONNX Runtime's own applies.
    assert running.intra_op_num_threads == 0
    assert option_values(options) == before


@pytest.mark.parametrize('kwargs', SESSION_PATHS.values(), ids=SESSION_PATHS.keys())
def test_provider_options_reach_onnx_runtime_with_the_provider(
    exported: Path, monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any]
) -> None:
    sessions = record_sessions(monkeypatch)
    cpu_options = {'arena_extend_strategy': 'kSameAsRequested'}

    StaticLMGenerator.from_pretrained(
        str(exported), backend='onnx', model_kwargs=kwargs | {'provider_options': cpu_options}
    )

    # An export in memory first opens a session of its own, which checks the graph's scores on the CPU.
    assert len(sessions) == (2 if kwargs.get('export') else 1)
    assert sessions[-1]['providers'] == ['CPUExecutionProvider']
    assert sessions[-1]['provider_options'] == [cpu_options]


def test_num_threads_and_session_options_together_are_refused(exported: Path) -> None:
    import onnxruntime

    with pytest.raises(ValueError, match='not both: set intra_op_num_threads on the session options'):
        OnnxBackend.from_pretrained(str(exported), num_threads=2, session_options=onnxruntime.SessionOptions())


def test_export_and_a_file_name_together_are_refused(exported: Path) -> None:
    # Exporting would return the float graph it exports in place of the file named.
    with pytest.raises(ValueError, match="pass file_name or export, not both: export exports 'model.onnx'"):
        OnnxBackend.from_pretrained(str(exported), file_name='my_own_graph.onnx', export=True)


def test_the_model_exported_in_memory_gets_the_same_default_thread_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_model(tmp_path)
    usable_cpus(monkeypatch, 2, 'affinity')

    generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx')

    assert not (tmp_path / 'onnx').exists()
    assert session_threads(generator) == 2


def batch_backend(directory: Path, body: str, graph: str) -> OnnxBackend:
    """The backend of a saved model whose graph scores the last position or chosen ones."""
    save_model(directory, body)
    if graph == 'chosen':
        export_onnx_model(str(directory), scores='chosen')
    loaded = OnnxBackend.from_pretrained(str(directory))
    assert loaded.scores_chosen == (graph == 'chosen')
    return loaded


@pytest.mark.parametrize('graph', ['last', 'chosen'])
@pytest.mark.parametrize('body', list(BODIES))
def test_rows_that_join_and_leave_a_decode_batch_get_the_scores_they_get_alone(
    tmp_path: Path, body: str, graph: str
) -> None:
    loaded = batch_backend(tmp_path, body, graph)
    rng = np.random.default_rng(0)
    # Prompts of different lengths, so that the rows' histories differ, and a cache past one chunk of 64.
    prompts = [rng.integers(0, 60, (1, length)) for length in (3, 70, 9, 1)]
    feeds = [rng.integers(0, 60, 12) for _ in prompts]

    def alone(row: int, steps: int) -> list[np.ndarray]:
        backend = copy.copy(loaded)
        backend.reset()
        ids = prompts[row]
        scores = [backend.logits(ids, np.arange(ids.shape[1])[None])]
        for step, token in enumerate(feeds[row][:steps]):
            scores.append(backend.logits(np.array([[token]]), np.array([[ids.shape[1] + step]])))
        return scores

    batch = DecodeBatch(loaded)
    rows: list[int] = []  # the prompt of each row of the batch, in order
    fed = {row: 0 for row in range(len(prompts))}
    got: dict[int, list[np.ndarray]] = {row: [] for row in range(len(prompts))}

    def join(row: int) -> None:
        backend = copy.copy(loaded)
        backend.reset()
        got[row].append(backend.logits(prompts[row], np.arange(prompts[row].shape[1])[None]))
        batch.add(backend)
        rows.append(row)

    def step() -> None:
        scores = batch.step(np.array([feeds[row][fed[row]] for row in rows]))
        for index, row in enumerate(rows):
            fed[row] += 1
            got[row].append(scores[index : index + 1])

    join(0)
    join(1)
    step()
    join(2)
    step()
    step()
    batch.remove(np.array([1]))  # the long row leaves between the others
    rows.remove(1)
    join(3)
    for _ in range(4):
        step()
    for row, scores in got.items():
        expected = alone(row, fed[row])
        assert len(scores) == len(expected)
        for got_scores, want in zip(scores, expected):
            np.testing.assert_allclose(got_scores, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('graph', ['last', 'chosen'])
@pytest.mark.parametrize('body', list(BODIES))
def test_a_decode_batch_grows_within_steps_and_shrinks_when_long_rows_leave(
    tmp_path: Path, body: str, graph: str
) -> None:
    loaded = batch_backend(tmp_path, body, graph)
    prompts = [np.arange(60)[None] % 50, np.arange(3)[None], np.arange(5)[None]]

    def scored(rows: list[int], steps: int, leave_after: int | None = None) -> dict[int, list[np.ndarray]]:
        batch = DecodeBatch(loaded)
        got: dict[int, list[np.ndarray]] = {row: [] for row in rows}
        for row in rows:
            backend = copy.copy(loaded)
            backend.reset()
            backend.logits(prompts[row], np.arange(prompts[row].shape[1])[None])
            batch.add(backend)
        live = list(rows)
        for step in range(steps):
            # The 60-token row crosses the first chunk of 64 positions at its fifth step.
            scores = batch.step(np.full(len(live), 7 + step))
            for index, row in enumerate(live):
                got[row].append(scores[index])
            if step == leave_after:
                batch.remove(np.array([0]))
                live.pop(0)
        return got

    together = scored([0, 1, 2], steps=12, leave_after=6)
    for row in (0, 1, 2):
        alone = scored([row], steps=7 if row == 0 else 12)
        np.testing.assert_allclose(np.stack(together[row]), np.stack(alone[row]), rtol=1e-5, atol=1e-5)


class FeedRecorder:
    """Stands in for an ONNX Runtime session and records the inputs fed to it that are not C-contiguous, which ONNX
    Runtime copies before every run."""

    def __init__(self, session: Any) -> None:
        self.session = session
        self.strided: list[str] = []

    def run(self, names: Any, feed: dict[str, np.ndarray]) -> Any:
        self.strided += [name for name, value in feed.items() if not value.flags['C_CONTIGUOUS']]
        return self.session.run(names, feed)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.session, name)


@pytest.mark.parametrize('graph', ['last', 'chosen'])
@pytest.mark.parametrize('body', list(BODIES))
def test_a_decode_batch_feeds_contiguous_arrays_after_rows_leave(tmp_path: Path, body: str, graph: str) -> None:
    loaded = batch_backend(tmp_path, body, graph)
    recorder = FeedRecorder(loaded.session)
    loaded.session = recorder
    batch = DecodeBatch(loaded)
    # A row past one chunk of 64 positions and two short ones; when the long row leaves, the buffers shrink.
    for length in (70, 3, 5):
        backend = copy.copy(loaded)
        backend.reset()
        backend.logits(np.arange(length)[None] % 50, np.arange(length)[None])
        batch.add(backend)
    batch.step(np.full(3, 7))
    batch.remove(np.array([0]))
    recorder.strided.clear()

    for step in range(3):
        batch.step(np.full(2, 8 + step))

    assert recorder.strided == []


def test_export_without_model_safetensors_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='has no model.safetensors, whose hash the export records'):
        export_onnx_model(str(tmp_path))


def test_export_without_create_pr_uploads_a_plain_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_model(tmp_path)
    serve_as_hub(monkeypatch, tmp_path, None)
    uploads: list[dict[str, Any]] = []
    monkeypatch.setattr('huggingface_hub.HfApi.upload_folder', lambda self, **kwargs: uploads.append(kwargs))

    export_onnx_model(str(tmp_path), push_to_hub=True)

    assert [u['create_pr'] for u in uploads] == [False]


def test_decode_step_refusal_for_mixer_body_points_to_recurrent_onnx_without_contradicting_itself() -> None:
    from staticlms import StaticLMConfig
    from staticlms.backend.onnx import _DecodeStep
    from tests.text_configs import SMALL_RWKV7

    config = StaticLMConfig(vocab_size=16, embedding_size=4, input_embedding='static', text_config=SMALL_RWKV7)
    model = StaticLMForCausalLM(config, torch.randn(16, 4))

    with pytest.raises(ValueError, match='RecurrentOnnxBackend') as error:
        _DecodeStep(model)
    assert 'run this model with the torch backend' not in str(error.value)


def test_export_leaves_a_bfloat16_training_model_untouched(tmp_path: Path) -> None:
    model = save_model(tmp_path / 'src').bfloat16().train()

    onnx_backend._export(model, tmp_path / 'out', None)

    assert model.training is True
    assert next(model.parameters()).dtype == torch.bfloat16
    assert (tmp_path / 'out' / 'onnx' / 'model.onnx').is_file()


def test_logits_and_score_coerce_dtypes_and_reject_empty_or_mismatched_inputs(tmp_path: Path) -> None:
    save_model(tmp_path)
    export_onnx_model(str(tmp_path), scores='chosen')
    backend = OnnxBackend.from_pretrained(str(tmp_path), num_threads=2)
    assert backend.num_threads == 2

    int32_ids = np.array([[1, 2, 3]], dtype=np.int32)
    int32_pos = np.array([[0, 1, 2]], dtype=np.int32)
    expected = backend.logits(int32_ids.astype(np.int64), int32_pos.astype(np.int64))
    backend.reset()
    np.testing.assert_allclose(backend.logits(int32_ids, int32_pos), expected, rtol=0, atol=0)

    backend.reset()
    f64_bias = np.where(np.tri(3, dtype=bool), 0.0, -np.inf)[None]
    scored = backend.score(int32_ids, int32_pos, positions=np.array([[0, 2]], dtype=np.int32), new_bias=f64_bias)
    assert scored.shape == (1, 2, 60)

    with pytest.raises(ValueError, match='batch size 2 differs from cached batch size 1'):
        backend.logits(np.ones((2, 1), dtype=np.int64), np.zeros((2, 1), dtype=np.int64))
    backend.reset()
    for bad in (np.empty((1, 0), dtype=np.int64), np.empty((0, 2), dtype=np.int64), np.array([1, 2])):
        with pytest.raises(ValueError, match='non-empty'):
            backend.logits(bad, bad)
        with pytest.raises(ValueError, match='non-empty'):
            backend.score(bad, bad)
    with pytest.raises(ValueError, match='position_ids shape'):
        backend.logits(np.ones((1, 2), dtype=np.int64), np.zeros((1, 3), dtype=np.int64))
    with pytest.raises(ValueError, match='attention_mask shape'):
        backend.logits(
            np.ones((2, 3), dtype=np.int64),
            np.zeros((2, 3), dtype=np.int64),
            attention_mask=np.ones((1, 3), dtype=np.int64),
        )
    with pytest.raises(ValueError, match='new_bias must have shape'):
        backend.score(
            np.ones((2, 4), dtype=np.int64),
            np.zeros((2, 4), dtype=np.int64),
            new_bias=np.zeros((2, 2, 2), dtype=np.float32),
            commit=2,
        )
    for bad_commit in (True, 1.5):
        with pytest.raises(ValueError, match='commit must be an integer'):
            backend.score(np.ones((1, 2), dtype=np.int64), np.zeros((1, 2), dtype=np.int64), commit=bad_commit)  # type: ignore[arg-type]
