"""`staticlms eval --backend`: the blocks scored as `StaticLMGenerator` runs the model."""

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from transformers import GenerationConfig, GPT2Config, GPT2LMHeadModel

from staticlms.backend.onnx import OnnxBackend
from staticlms.cli import evaluate as evaluate_module
from staticlms.cli import main
from staticlms.cli.arguments import BACKEND_SETTINGS, ArgumentsError, EvalArguments, parse_eval_arguments
from staticlms.cli.evaluate import _backend_metrics, evaluate
from staticlms.data import DataArguments
from staticlms.evaluation import token_cross_entropy
from staticlms.generator import GenerationBackend
from tests.cli.test_command import _run
from tests.cli.test_evaluate import KEYS, _lm_arguments, save_masked_lm
from tests.slow_parquet import REPO_ROOT


def _needs_onnx() -> None:
    pytest.importorskip('onnxruntime')
    pytest.importorskip('onnxscript')


def test_backend_torch_gives_the_ce_of_the_full_forward(tmp_path: Path) -> None:
    full = evaluate(*_lm_arguments(tmp_path))
    stepped = evaluate(*_lm_arguments(tmp_path, backend='torch'))

    assert stepped.num_blocks == full.num_blocks == 10
    assert stepped.metrics['ce']['mean'] == pytest.approx(full.metrics['ce']['mean'], rel=1e-5)
    assert stepped.device == 'cpu'


def test_backend_onnx_gives_the_ce_of_backend_torch(tmp_path: Path) -> None:
    _needs_onnx()
    torch_ce = evaluate(*_lm_arguments(tmp_path, backend='torch')).metrics['ce']['mean']
    onnx_ce = evaluate(*_lm_arguments(tmp_path, backend='onnx')).metrics['ce']['mean']

    assert onnx_ce == pytest.approx(torch_ce, rel=1e-5)


def test_the_onnx_settings_reach_the_backend_and_the_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _needs_onnx()
    opened: list[dict[str, Any]] = []
    from_pretrained = OnnxBackend.from_pretrained.__func__  # type: ignore[attr-defined]

    def spy(cls: type[OnnxBackend], *args: Any, **kwargs: Any) -> OnnxBackend:
        opened.append(kwargs)
        return from_pretrained(cls, *args, **kwargs)

    monkeypatch.setattr(OnnxBackend, 'from_pretrained', classmethod(spy))
    result = evaluate(*_lm_arguments(tmp_path, backend='onnx', quantize='output', num_threads=1))

    assert [{k: kwargs[k] for k in ('quantize', 'num_threads')} for kwargs in opened] == [
        {'quantize': 'output', 'num_threads': 1}
    ]
    written = json.loads((tmp_path / 'eval.json').read_text())
    assert list(written) == [*KEYS, 'backend', 'backend_settings', 'backend_batch_size', 'backend_num_threads']
    assert (written['backend'], written['backend_settings']) == ('onnx', {'num_threads': 1, 'quantize': 'output'})
    assert (written['backend_batch_size'], written['backend_num_threads']) == (4, 1)
    assert (result.backend, result.backend_settings) == ('onnx', {'num_threads': 1, 'quantize': 'output'})


def test_the_decode_step_time_is_a_positive_metric(tmp_path: Path) -> None:
    result = evaluate(*_lm_arguments(tmp_path, backend='torch'))

    assert set(result.metrics) == {'ce', 'decode_step_ms'}
    step = result.metrics['decode_step_ms']
    assert 0 < step['ci_low'] <= step['mean'] <= step['ci_high']
    written = json.loads((tmp_path / 'eval.json').read_text())
    assert (written['backend'], written['backend_settings']) == ('torch', {})
    assert (written['backend_batch_size'], written['backend_num_threads']) == (4, torch.get_num_threads())


def test_the_result_schema_names_the_backend_and_the_step_time(capsys: pytest.CaptureFixture[str]) -> None:
    main(['schema', 'result'])
    properties = json.loads(capsys.readouterr().out)['properties']

    assert {'backend', 'backend_settings', 'backend_batch_size', 'backend_num_threads'} <= properties.keys()
    assert 'decode_step_ms, the time of one step of a batch' in properties['metrics']['description']


def test_help_and_schema_show_the_backend_arguments(capsys: pytest.CaptureFixture[str]) -> None:
    out = _run(['eval', '--help'], capsys)
    assert '--backend {torch,onnx}' in out
    assert '--quantize {output,linear}' in out
    main(['schema', 'eval'])
    properties = json.loads(capsys.readouterr().out)['properties']
    assert {'backend', 'num_threads', 'quantize', 'file_name', 'provider', 'export'} <= properties.keys()


REQUIRED = ['--model_name_or_path=model', '--validation_file=valid.txt', '--output_file=eval.json']


@pytest.mark.parametrize(
    ('flags', 'problem'),
    [
        (['--num_threads=4'], r"\(eval\): \['num_threads'\] are backend settings, which need backend"),
        (['--export'], r"\(eval\): \['export'\] are backend settings, which need backend"),
        (
            ['--backend=torch', '--quantize=output', '--provider=CPUExecutionProvider'],
            r"\(eval\): \['quantize', 'provider'\] are not settings of backend torch, which takes none",
        ),
        (
            ['--backend=onnx', '--packing=false'],
            r"\(eval\): \['packing'\] do not apply with backend, which scores the blocks alone",
        ),
        (
            ['--backend=torch', '--evaluator_name_or_path=evaluator', '--prefix_length=4'],
            r"\(eval\): \['evaluator_name_or_path'\] do not apply with backend",
        ),
        (['--backend=onnx', '--num_threads=-1'], r'num_threads: Input should be greater than or equal to 0'),
    ],
)
def test_arguments_that_do_not_apply_to_the_backend_are_errors(flags: list[str], problem: str) -> None:
    with pytest.raises(ArgumentsError, match=problem):
        parse_eval_arguments([*REQUIRED, *flags])


@pytest.mark.parametrize('bf16', [[], ['--bf16=true'], ['--bf16=false']])
def test_bf16_is_ignored_with_a_backend_as_on_a_cpu(bf16: list[str]) -> None:
    args, _ = parse_eval_arguments([*REQUIRED, '--backend=onnx', '--quantize=linear', *bf16])
    assert (args.backend, args.backend_settings()) == ('onnx', {'quantize': 'linear'})
    args, _ = parse_eval_arguments([*REQUIRED, '--backend=onnx', '--export'])
    assert args.backend_settings() == {'export': True}


@pytest.mark.parametrize('config', ['lm.yaml', 'lm_fineweb.yaml'])
def test_a_bundled_eval_config_takes_a_backend(config: str) -> None:
    path = REPO_ROOT / 'examples' / 'config' / 'eval' / config
    args, _ = parse_eval_arguments([str(path), '--model_name_or_path=model', '--backend=onnx'])
    assert (args.backend, args.bf16) == ('onnx', True)


def test_a_setting_at_its_default_is_accepted_without_a_backend() -> None:
    args, _ = parse_eval_arguments([*REQUIRED, '--export=false'])
    assert (args.backend, args.export) == (None, False)
    assert EvalArguments('model', 'eval.json', export=False).backend is None


def test_a_backend_without_command_line_settings_takes_none(monkeypatch: pytest.MonkeyPatch) -> None:
    # As for a backend registered in GENERATION_BACKENDS after staticlms: no entry in BACKEND_SETTINGS.
    monkeypatch.delitem(BACKEND_SETTINGS, 'torch')
    assert EvalArguments('model', 'eval.json', backend='torch').backend_settings() == {}
    with pytest.raises(ValueError, match=r"\['num_threads'\] are not settings of backend torch, which takes none"):
        EvalArguments('model', 'eval.json', backend='torch', num_threads=2)


def test_the_step_time_has_one_value_per_batch_and_leaves_out_a_smaller_last_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def one_value_per_call(backend: Any, input_ids: torch.Tensor) -> Any:
        calls.append(len(input_ids))
        yield 'ce', torch.zeros(len(input_ids))
        yield 'decode_step_ms', torch.tensor([10.0 * len(calls)])

    monkeypatch.setattr('staticlms.cli.evaluate._backend_metrics', one_value_per_call)
    # 10 blocks in batches of 4, 4 and 2: the batch of 2 is left out of the time.
    result = evaluate(*_lm_arguments(tmp_path, backend='torch'))
    assert calls == [4, 4, 2] and result.num_blocks == 10
    assert result.metrics['decode_step_ms']['mean'] == 15.0
    assert 10.0 <= result.metrics['decode_step_ms']['ci_low'] <= result.metrics['decode_step_ms']['ci_high'] <= 20.0
    # One batch alone is kept, also when it is smaller than per_device_eval_batch_size.
    calls.clear()
    result = evaluate(*_lm_arguments(tmp_path, max_eval_samples=3, backend='torch'))
    assert calls == [3] and result.metrics['decode_step_ms']['mean'] == 10.0


class _Clock:
    """A `time.perf_counter` that moves only when told to."""

    def __init__(self) -> None:
        self.now = 0.0

    def perf_counter(self) -> float:
        return self.now


def test_the_step_time_is_the_mean_backend_call_after_the_first(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock()
    waits = [0.5, 0.001, 0.002, 0.003, 0.006]  # seconds per step; the first, on an empty cache, is left out
    seen: list[tuple[int, int]] = []

    class WaitingBackend:
        def reset(self) -> None:
            seen.clear()

        def logits(self, input_ids: np.ndarray, position_ids: np.ndarray) -> np.ndarray:
            assert input_ids.shape == position_ids.shape == (2, 1)
            seen.append((int(input_ids[0, 0]), int(position_ids[0, 0])))
            clock.now += waits[len(seen) - 1]
            return np.zeros((2, 20), dtype=np.float32)

    def slow_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        clock.now += 100.0  # outside the timed call, so it must not reach the step time
        return token_cross_entropy(logits, labels)

    monkeypatch.setattr(evaluate_module, 'time', clock)
    monkeypatch.setattr(evaluate_module, 'token_cross_entropy', slow_cross_entropy)
    input_ids = torch.arange(12).view(2, 6)

    # A backend in all but from_pretrained, which only StaticLMGenerator calls.
    metrics = dict(_backend_metrics(cast(GenerationBackend, WaitingBackend()), input_ids))

    assert seen == [(t, t) for t in range(5)]  # T - 1 calls, each the block's own token at positions 0 to T - 2
    assert metrics['decode_step_ms'].tolist() == pytest.approx([1000 * float(np.mean(waits[1:]))])
    assert metrics['ce'].tolist() == pytest.approx([np.log(20)] * 2)


def test_a_checkpoint_of_another_model_type_is_refused_before_loading(tmp_path: Path) -> None:
    args, data = _lm_arguments(tmp_path, backend='torch')
    GPT2LMHeadModel(GPT2Config(vocab_size=20, n_embd=16, n_layer=1, n_head=2, n_positions=16)).save_pretrained(
        args.model_name_or_path
    )
    with pytest.raises(ValueError, match=r'holds a gpt2 model, but staticlms eval --backend scores static_lm causal'):
        evaluate(args, data)
    assert not (tmp_path / 'eval.json').exists()


@pytest.mark.parametrize(
    ('fields', 'problem'),
    [
        ({'quantize': 'output'}, r"\['quantize'\] are backend settings, which need backend"),
        ({'backend': 'tensorrt'}, r"Input should be 'torch' or 'onnx'"),
        ({'backend': 'torch', 'num_threads': 2}, r"\['num_threads'\] are not settings of backend torch"),
        ({'backend': 'torch', 'evaluator_name_or_path': 'evaluator'}, 'evaluator_name_or_path does not apply'),
    ],
)
def test_python_arguments_are_checked_too(fields: dict[str, Any], problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        EvalArguments('model', 'eval.json', **fields)


def test_packed_rows_are_refused(tmp_path: Path) -> None:
    args, _ = _lm_arguments(tmp_path, backend='torch')
    with pytest.raises(ValueError, match='backend scores blocks, not packed rows; unset packing'):
        evaluate(args, DataArguments(validation_file=str(tmp_path / 'valid.txt'), packing=True))


@pytest.mark.parametrize('backend', ['torch', 'onnx'])
def test_a_masked_language_model_is_refused_with_the_generators_message(tmp_path: Path, backend: str) -> None:
    if backend == 'onnx':
        _needs_onnx()
    args, data = _lm_arguments(tmp_path, backend=backend)
    save_masked_lm(args.model_name_or_path, ['StaticLMForMaskedLM'])

    with pytest.raises(ValueError, match=r'is of a StaticLMForMaskedLM.*not a StaticLMForCausalLM: it holds \['):
        evaluate(args, data)
    assert not (tmp_path / 'eval.json').exists()


def test_a_generation_config_the_generator_does_not_apply_is_refused(tmp_path: Path) -> None:
    args, data = _lm_arguments(tmp_path, backend='torch')
    GenerationConfig(repetition_penalty=1.2).save_pretrained(args.model_name_or_path)
    with pytest.raises(ValueError, match=r"sets \{'repetition_penalty': 1.2\}, which StaticLMGenerator does not"):
        evaluate(args, data)
    assert not (tmp_path / 'eval.json').exists()


def test_blocks_of_two_tokens_have_no_step_to_time(tmp_path: Path) -> None:
    args, data = _lm_arguments(tmp_path, backend='torch')
    data.block_size = 2
    with pytest.raises(ValueError, match='needs block_size 3 or more, got 2'):
        evaluate(args, data)
