"""`OnnxBackend.score` and `export_onnx_model(..., scores='chosen')`: scores at chosen positions under a mask of the
caller's own, and a cache that keeps only a prefix of the new positions."""

from pathlib import Path

import numpy as np
import pytest
import torch

from staticlms import StaticLMGenerator, export_dynamic_quantized_onnx_model, export_onnx_model
from staticlms.backend.onnx import OnnxBackend
from tests.backend.models import BODIES, prompt, save_model

pytest.importorskip('onnxruntime')
pytest.importorskip('onnxscript')

PREFIX, NEW = 5, 6


def block_bias(length: int, committed: int) -> np.ndarray:
    """`(length, length)` allowed pairs of a fused block call: the first `committed` positions attend among
    themselves, the rest to all of them and among themselves, both ways."""
    allowed = np.zeros((length, length), dtype=bool)
    allowed[:committed, :committed] = True
    allowed[committed:] = True
    return allowed


def torch_scores(model: torch.nn.Module, tokens: torch.Tensor, new_allowed: np.ndarray) -> np.ndarray:
    """`(B, NEW, V)` scores of the model's forward over `tokens`, of which the first `PREFIX` attend causally and the
    rest to all of those and, among themselves, as `new_allowed` says."""
    length = tokens.shape[1]
    allowed = np.tri(length, dtype=bool)
    allowed[PREFIX:, PREFIX:] = new_allowed
    mask = torch.zeros(length, length).masked_fill_(~torch.from_numpy(allowed), torch.finfo(torch.float32).min)
    with torch.no_grad():
        out = model(tokens, attention_mask=mask.expand(tokens.shape[0], 1, -1, -1), position_ids=None)
    return out.logits[:, PREFIX:].numpy()


def bias_of(allowed: np.ndarray, batch: int) -> np.ndarray:
    return np.broadcast_to(np.where(allowed, np.float32(0), np.float32(-np.inf)), (batch, *allowed.shape)).copy()


def positions_of(tokens: np.ndarray) -> np.ndarray:
    return np.broadcast_to(np.arange(tokens.shape[1]), tokens.shape).copy()


@pytest.mark.parametrize('mask', ['causal', 'block'])
@pytest.mark.parametrize('body', sorted(BODIES))
def test_scores_at_chosen_positions_equal_torch(tmp_path: Path, body: str, mask: str) -> None:
    model = save_model(tmp_path, body)
    export_onnx_model(str(tmp_path), scores='chosen')
    backend = OnnxBackend.from_pretrained(str(tmp_path))
    tokens = prompt(length=PREFIX + NEW).numpy()
    positions = positions_of(tokens)
    allowed = np.tri(NEW, dtype=bool) if mask == 'causal' else block_bias(NEW, committed=2)
    # Out of order, repeated, and other in each row.
    chosen = np.array([[5, 0, 3, 3], [1, 2, 4, 5]])

    backend.score(tokens[:, :PREFIX], positions[:, :PREFIX])
    scores = backend.score(
        tokens[:, PREFIX:], positions[:, PREFIX:], positions=chosen, new_bias=bias_of(allowed, 2), commit=0
    )

    expected = torch_scores(model, torch.from_numpy(tokens), allowed)
    np.testing.assert_allclose(scores, np.take_along_axis(expected, chosen[..., None], axis=1), rtol=0, atol=1e-4)


@pytest.mark.parametrize('scores', ['last', 'chosen'])
@pytest.mark.parametrize('body', sorted(BODIES))
def test_a_call_that_keeps_nothing_leaves_the_cache_bit_identical(tmp_path: Path, body: str, scores: str) -> None:
    save_model(tmp_path, body)
    export_onnx_model(str(tmp_path), scores=scores)  # type: ignore[arg-type]
    backend = OnnxBackend.from_pretrained(str(tmp_path))
    tokens = prompt(length=PREFIX + NEW).numpy()
    positions = positions_of(tokens)
    backend.score(tokens[:, :PREFIX], positions[:, :PREFIX])
    before = [p.copy() for p in backend._past or []], backend._bias.copy(), backend._length

    backend.score(tokens[:, PREFIX:], positions[:, PREFIX:], commit=0)

    after = backend._past or [], backend._bias, backend._length
    assert len(after[0]) == len(before[0])
    for old, new in zip(before[0], after[0], strict=True):
        assert old.shape == new.shape and old.tobytes() == new.tobytes()
    assert before[1].tobytes() == after[1].tobytes() and before[2] == after[2]


@pytest.mark.parametrize('body', sorted(BODIES))
def test_keeping_a_prefix_scores_on_as_if_only_the_prefix_was_given(tmp_path: Path, body: str) -> None:
    save_model(tmp_path, body)
    export_onnx_model(str(tmp_path), scores='chosen')
    kept, rejected = OnnxBackend.from_pretrained(str(tmp_path)), OnnxBackend.from_pretrained(str(tmp_path))
    tokens = prompt(length=PREFIX + NEW).numpy()
    positions = positions_of(tokens)
    drafts = (tokens[:, PREFIX : PREFIX + 4] + 1) % 60

    # Four drafts of which the first two are kept, as a verification that rejects the third would.
    rejected.score(tokens[:, :PREFIX], positions[:, :PREFIX])
    rejected.score(
        np.concatenate([tokens[:, PREFIX : PREFIX + 2], drafts[:, 2:]], 1), positions[:, PREFIX:-2], commit=2
    )
    kept.score(tokens[:, : PREFIX + 2], positions[:, : PREFIX + 2])
    rest, at = tokens[:, PREFIX + 2 :], positions[:, PREFIX + 2 :]
    every = positions_of(rest)

    np.testing.assert_allclose(
        rejected.score(rest, at, positions=every), kept.score(rest, at, positions=every), rtol=0, atol=1e-5
    )


@pytest.mark.parametrize('body', sorted(BODIES))
def test_a_graph_that_scores_chosen_positions_generates_as_torch(tmp_path: Path, body: str) -> None:
    save_model(tmp_path, body)
    export_onnx_model(str(tmp_path), scores='chosen')
    ids = prompt().numpy()
    onnx_generator = StaticLMGenerator.from_pretrained(str(tmp_path), backend='onnx')
    assert isinstance(onnx_generator.backend, OnnxBackend) and onnx_generator.backend.scores_chosen

    tokens = StaticLMGenerator.from_pretrained(str(tmp_path)).generate(ids, max_new_tokens=20)

    np.testing.assert_array_equal(onnx_generator.generate(ids, max_new_tokens=20), tokens)


def test_the_default_graph_keeps_its_inputs_and_outputs(tmp_path: Path) -> None:
    save_model(tmp_path, 'lfm2')
    export_onnx_model(str(tmp_path))
    session = OnnxBackend.from_pretrained(str(tmp_path)).session

    assert [i.name for i in session.get_inputs()][:5] == [
        'input_ids',
        'position_ids',
        'past_bias',
        'new_bias',
        'past.0.conv',
    ]
    assert [o.name for o in session.get_outputs()] == [
        'logits',
        'new.0.conv',
        'new.1.key',
        'new.1.value',
        'new.2.conv',
    ]


@pytest.mark.parametrize('body', ['gpt2', 'lfm2'])
def test_the_default_graph_refuses_what_only_a_chosen_graph_does(tmp_path: Path, body: str) -> None:
    save_model(tmp_path, body)
    export_onnx_model(str(tmp_path))
    backend = OnnxBackend.from_pretrained(str(tmp_path))
    tokens = prompt(length=PREFIX).numpy()
    positions = positions_of(tokens)

    with pytest.raises(ValueError, match="scores='chosen'"):
        backend.score(tokens, positions, positions=np.zeros((2, 1), dtype=np.int64))
    with pytest.raises(ValueError, match="scores='chosen'"):
        backend.score(tokens, positions, positions=np.full((2, 2), 4))
    with pytest.raises(ValueError, match='commit must be 0 to 5'):
        backend.score(tokens, positions, commit=6)
    assert backend.score(tokens, positions, commit=0).shape == (2, 1, 60)
    if body == 'lfm2':
        with pytest.raises(
            ValueError, match="to keep 2 of 5, export it again with export_onnx_model.*scores='chosen'"
        ):
            backend.score(tokens, positions, commit=2)
    else:
        # Attention layers alone: the graph returns each new position's keys and values, so a prefix can be kept.
        backend.score(tokens, positions, commit=2)
        assert backend._length == 2


def test_an_unknown_scores_is_refused(tmp_path: Path) -> None:
    save_model(tmp_path)
    with pytest.raises(ValueError, match="scores must be 'last' or 'chosen'"):
        export_onnx_model(str(tmp_path), scores='all')  # type: ignore[arg-type]


@pytest.mark.parametrize('layers', ['output', 'linear'])
def test_a_chosen_graph_quantizes_and_scores_its_positions(tmp_path: Path, layers: str) -> None:
    model = save_model(tmp_path, 'lfm2')
    export_onnx_model(str(tmp_path), scores='chosen')
    export_dynamic_quantized_onnx_model(str(tmp_path), layers=layers)  # type: ignore[arg-type]
    backend = OnnxBackend.from_pretrained(str(tmp_path), quantize=layers)  # type: ignore[arg-type]
    tokens = prompt(length=PREFIX + NEW).numpy()
    positions = positions_of(tokens)
    every = positions_of(tokens[:, PREFIX:])

    backend.score(tokens[:, :PREFIX], positions[:, :PREFIX])
    scores = backend.score(tokens[:, PREFIX:], positions[:, PREFIX:], positions=every)

    assert backend.scores_chosen and scores.shape == (2, NEW, 60)
    expected = torch_scores(model, torch.from_numpy(tokens), np.tri(NEW, dtype=bool))
    # int8 weights: close to the float scores, not equal.
    assert np.abs(scores - expected).max() < 0.1 * np.abs(expected).max()


@pytest.mark.parametrize('body', ['gpt2', 'lfm2'])
def test_a_kept_position_may_not_attend_to_a_dropped_one(tmp_path: Path, body: str) -> None:
    save_model(tmp_path, body)
    export_onnx_model(str(tmp_path), scores='chosen')
    backend = OnnxBackend.from_pretrained(str(tmp_path))
    tokens = prompt(length=4).numpy()
    positions = positions_of(tokens)

    with pytest.raises(ValueError, match='a kept position'):
        backend.score(tokens, positions, new_bias=bias_of(np.ones((4, 4), dtype=bool), 2), commit=2)
    with pytest.raises(ValueError, match='positions must be 0 to 3'):
        backend.score(tokens, positions, positions=np.full((2, 1), -1))
    assert backend._length == 0
    # Both ways inside the kept part, and the rest attending to all: allowed.
    backend.score(tokens, positions, new_bias=bias_of(block_bias(4, committed=2), 2), commit=2)
    assert backend._length == 2
