"""The `onnx` backend and `export_onnx_model`: the same greedy tokens and scores as PyTorch, and where the files go."""

import json
import logging
from pathlib import Path
from typing import Any

import httpx2
import numpy as np
import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError

from staticlm import StaticLMGenerator, export_onnx_model
from staticlm.backend.onnx import ONNX_OPSET, OnnxBackend
from staticlm.generator import TorchBackend
from tests.backend.models import BODIES, OUTPUTS, prompt, save_model

pytest.importorskip('onnxruntime')
pytest.importorskip('onnxscript')

NEW_TOKENS = 40


class Exported(Exception):
    """Raised by a stand-in for the export, to stop there."""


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
def test_a_prompt_at_once_scores_as_one_token_at_a_time(tmp_path: Path, body: str) -> None:
    save_model(tmp_path, body)
    export_onnx_model(str(tmp_path))
    tokens = prompt(length=12).numpy()
    for backend in (OnnxBackend.from_pretrained(str(tmp_path)), TorchBackend.from_pretrained(str(tmp_path))):
        at_once = step_logits(backend, tokens, prefill=8)
        one_by_one = step_logits(backend, tokens, prefill=1)[:, 7:]
        np.testing.assert_allclose(at_once, one_by_one, rtol=0, atol=1e-5)


def test_export_writes_the_model_and_its_config(tmp_path: Path) -> None:
    save_model(tmp_path)

    export_onnx_model(str(tmp_path))

    assert (tmp_path / 'onnx' / 'model.onnx').is_file()
    config = json.loads((tmp_path / 'onnx' / 'export_config.json').read_text())
    assert config['opset'] == ONNX_OPSET == 20
    assert config['torch'] == torch.__version__
    assert {'onnx', 'onnxscript', 'onnxruntime'} <= config.keys()
    assert config['input_names'] == [
        'input_ids', 'position_ids', 'past.0.key', 'past.0.value', 'past.1.key', 'past.1.value',
    ]  # fmt: skip
    assert config['output_names'] == ['logits', 'present.0.key', 'present.0.value', 'present.1.key', 'present.1.value']


def test_a_missing_onnx_file_is_exported_with_a_warning_to_save_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    save_model(tmp_path)
    ids = prompt().numpy()
    expected = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=10)

    with caplog.at_level(logging.WARNING, logger='staticlm.backend.onnx'):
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

    with caplog.at_level(logging.WARNING, logger='staticlm.backend.onnx'):
        generator = StaticLMGenerator.from_pretrained(
            str(tmp_path), backend='onnx', model_kwargs={'file_name': file_name, 'num_threads': 2}
        )

    assert [r.message for r in caplog.records if r.name.startswith('staticlm')] == []
    assert isinstance(generator.backend, OnnxBackend)
    assert generator.backend.session.get_session_options().intra_op_num_threads == 2


def test_a_hub_file_that_is_missing_is_exported_but_an_unreachable_hub_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(repo_id: str, filename: str, **kwargs: Any) -> str:
        raise RemoteEntryNotFoundError(
            '404', response=httpx2.Response(404, request=httpx2.Request('GET', 'https://hf.co'))
        )

    def offline(repo_id: str, filename: str, **kwargs: Any) -> str:
        raise LocalEntryNotFoundError('offline and not in the cache')

    exported: list[str] = []
    monkeypatch.setattr('staticlm.backend.onnx.hf_hub_download', missing)
    monkeypatch.setattr(
        'staticlm.backend.onnx.StaticLMForCausalLM.from_pretrained', lambda path, **kwargs: exported.append(path)
    )

    def export(model: object, directory: Path) -> Path:
        raise Exported

    monkeypatch.setattr('staticlm.backend.onnx._export', export)
    with pytest.raises(Exported):
        OnnxBackend.from_pretrained('user/model')
    assert exported == ['user/model']

    monkeypatch.setattr('staticlm.backend.onnx.hf_hub_download', offline)
    with pytest.raises(LocalEntryNotFoundError):
        OnnxBackend.from_pretrained('user/model')


def test_export_true_exports_even_with_a_file(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    save_model(tmp_path)
    export_onnx_model(str(tmp_path))
    with caplog.at_level(logging.WARNING, logger='staticlm.backend.onnx'):
        StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx', model_kwargs={'export': True})
    assert 'Saving the exported ONNX model is heavily recommended' in caplog.text


def test_export_to_the_hub_uploads_the_onnx_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_model(tmp_path)
    uploads: list[dict[str, Any]] = []

    def upload_folder(self: object, **kwargs: Any) -> None:
        uploads.append(kwargs | {'files': sorted(p.name for p in Path(kwargs['folder_path']).iterdir())})

    monkeypatch.setattr('huggingface_hub.HfApi.upload_folder', upload_folder)

    export_onnx_model(str(tmp_path), push_to_hub=True, create_pr=True)

    assert len(uploads) == 1
    assert uploads[0]['repo_id'] == str(tmp_path)
    assert uploads[0]['path_in_repo'] == 'onnx'
    assert uploads[0]['create_pr'] is True
    assert uploads[0]['files'] == ['export_config.json', 'model.onnx']
    assert not (tmp_path / 'onnx').exists()


def test_export_without_push_needs_a_local_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='is not a local directory; to export a Hub model, pass push_to_hub=True'):
        export_onnx_model(str(tmp_path / 'missing'))
    save_model(tmp_path)
    with pytest.raises(ValueError, match='create_pr needs push_to_hub=True'):
        export_onnx_model(str(tmp_path), create_pr=True)
