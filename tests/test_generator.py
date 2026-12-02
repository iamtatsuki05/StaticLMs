"""`StaticLMGenerator` on the `torch` backend and on a registered one, and what it needs without the onnx extra."""

import subprocess
import sys
from pathlib import Path
from typing import Any, ClassVar, Self

import numpy as np
import pytest
import torch

from staticlm import GENERATION_BACKENDS, StaticLMGenerator
from tests.backend.models import BODIES, MAX_POSITIONS, V, prompt, save_model


@pytest.mark.parametrize('body', sorted(BODIES))
def test_torch_backend_returns_what_generate_returns(tmp_path: Path, body: str) -> None:
    model = save_model(tmp_path, body)
    ids = prompt()
    expected = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=40, do_sample=False)

    out = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=40)

    assert out.dtype == np.int64
    np.testing.assert_array_equal(out, expected.numpy())


def test_a_row_that_ends_is_padded_as_generate_pads_it(tmp_path: Path) -> None:
    model = save_model(tmp_path)
    ids = prompt()
    free = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=20)
    # The fourth new token of the first row ends it; the second row goes on unless it emits that token too.
    eos = int(free[0, ids.shape[1] + 3])
    expected = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=20, eos_token_id=eos)

    out = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=20, eos_token_id=eos)

    np.testing.assert_array_equal(out, expected.numpy())


def test_ended_rows_take_the_pad_token_and_any_of_several_end_tokens_ends_a_row(tmp_path: Path) -> None:
    model = save_model(tmp_path, pad_token_id=7)
    ids = prompt(batch=3)
    free = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=20)
    eos = [int(free[0, ids.shape[1] + 3]), int(free[1, ids.shape[1] + 6])]
    expected = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=20, eos_token_id=eos)

    out = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=20, eos_token_id=eos)

    np.testing.assert_array_equal(out, expected.numpy())
    assert 7 in out[0, ids.shape[1] :]


def test_generation_stops_at_the_checkpoint_eos(tmp_path: Path) -> None:
    save_model(tmp_path / 'free')
    ids = prompt(batch=1)
    free = StaticLMGenerator.from_pretrained(str(tmp_path / 'free')).generate(ids, max_new_tokens=20)
    eos = int(free[0, ids.shape[1] + 3])
    first = ids.shape[1] + int(np.argmax(free[0, ids.shape[1] :] == eos))
    save_model(tmp_path / 'eos', eos_token_id=eos)

    out = StaticLMGenerator.from_pretrained(str(tmp_path / 'eos')).generate(ids, max_new_tokens=20)

    np.testing.assert_array_equal(out, free[:, : first + 1])
    assert out[0, -1] == eos


@pytest.mark.parametrize('length, new, fits', [(10, MAX_POSITIONS - 9, True), (10, MAX_POSITIONS - 8, False)])
def test_prompt_and_new_tokens_must_fit_the_positions(tmp_path: Path, length: int, new: int, fits: bool) -> None:
    save_model(tmp_path)
    generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    ids = prompt(batch=1, length=length)
    if fits:
        assert generator.generate(ids, max_new_tokens=new).shape == (1, length + new)
    else:
        with pytest.raises(ValueError, match=f'need {MAX_POSITIONS + 1} positions.*max_position_embeddings=64'):
            generator.generate(ids, max_new_tokens=new)


def test_a_padded_batch_is_refused(tmp_path: Path) -> None:
    save_model(tmp_path)
    generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    mask = np.ones((2, 5), dtype=np.int64)
    mask[1, :2] = 0
    with pytest.raises(ValueError, match='padded batches are not supported'):
        generator.generate(prompt(), max_new_tokens=3, attention_mask=mask)


def test_sampling_repeats_with_a_seed(tmp_path: Path) -> None:
    save_model(tmp_path)
    generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    kwargs: dict[str, Any] = {'max_new_tokens': 30, 'do_sample': True, 'temperature': 2.0, 'top_k': 20, 'top_p': 0.9}

    first = generator.generate(prompt(), seed=0, **kwargs)

    np.testing.assert_array_equal(generator.generate(prompt(), seed=0, **kwargs), first)
    assert not np.array_equal(generator.generate(prompt(), seed=1, **kwargs), first)


@pytest.mark.parametrize('cut', [{'top_k': 1}, {'top_p': 1e-6}])
def test_sampling_from_the_top_token_alone_is_greedy(tmp_path: Path, cut: dict[str, Any]) -> None:
    save_model(tmp_path)
    generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    greedy = generator.generate(prompt(), max_new_tokens=20)
    np.testing.assert_array_equal(
        generator.generate(prompt(), max_new_tokens=20, do_sample=True, seed=0, **cut), greedy
    )


class CountingBackend:
    """Scores token `(last + 1) % V` highest, so greedy generation counts up."""

    calls: ClassVar[list[tuple[str, dict[str, Any]]]] = []

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        revision: str | None = None,
        token: str | bool | None = None,
        **model_kwargs: Any,
    ) -> Self:
        cls.calls.append((model_name_or_path, model_kwargs))
        return cls()

    def logits(self, input_ids: np.ndarray, position_ids: np.ndarray) -> np.ndarray:
        scores = np.zeros((len(input_ids), V), dtype=np.float32)
        scores[np.arange(len(input_ids)), (input_ids[:, -1] + 1) % V] = 1.0
        return scores

    def reset(self) -> None:
        pass


def test_a_registered_backend_is_selected_by_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_model(tmp_path)
    monkeypatch.setitem(GENERATION_BACKENDS, 'counting', CountingBackend)
    monkeypatch.setattr(CountingBackend, 'calls', [])

    generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend='counting', model_kwargs={'speed': 'fast'})

    assert CountingBackend.calls == [(str(tmp_path), {'speed': 'fast'})]
    np.testing.assert_array_equal(generator.generate([[V - 2]], max_new_tokens=3), [[V - 2, V - 1, 0, 1]])


def test_an_unknown_backend_is_refused(tmp_path: Path) -> None:
    save_model(tmp_path)
    with pytest.raises(ValueError, match=r"backend must be one of \['onnx', 'torch'\], got 'openvino'"):
        StaticLMGenerator.from_pretrained(str(tmp_path), backend='openvino')


def test_onnx_backend_without_onnxruntime_says_how_to_install_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_model(tmp_path)
    monkeypatch.setitem(sys.modules, 'onnxruntime', None)
    with pytest.raises(ImportError, match=r"backend='onnx' needs onnxruntime: pip install 'staticlm\[onnx\]'"):
        StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx')


def test_the_torch_backend_does_not_load_the_onnx_packages(tmp_path: Path) -> None:
    save_model(tmp_path)
    # A separate process: other tests import these packages.
    code = (
        'import sys, staticlm\n'
        'staticlm.export_onnx_model\n'
        f'staticlm.StaticLMGenerator.from_pretrained({str(tmp_path)!r}).generate([[1, 2]], max_new_tokens=2)\n'
        "print(*sorted(m for m in sys.modules if m.split('.')[0] in ('onnx', 'onnxruntime', 'onnxscript')))\n"
    )
    out = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True).stdout
    assert out.split() == []


def test_a_checkpoint_without_a_generation_config_reads_eos_from_its_config(tmp_path: Path) -> None:
    # transformers builds the generation config from config.json then, and so does the generator.
    model = save_model(tmp_path, eos_token_id=3)
    (tmp_path / 'generation_config.json').unlink()
    generator = StaticLMGenerator.from_pretrained(str(tmp_path))
    assert generator.generation_config.eos_token_id == model.generation_config.eos_token_id == 3
