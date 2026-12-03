"""`staticlm eval --backend`: the blocks scored as `StaticLMGenerator` runs the model."""

import json
from pathlib import Path
from typing import Any

import pytest
from transformers import GenerationConfig

from staticlm.backend.onnx import OnnxBackend
from staticlm.cli import main
from staticlm.cli.arguments import ArgumentsError, EvalArguments, parse_eval_arguments
from staticlm.cli.evaluate import evaluate
from staticlm.data import DataArguments
from tests.cli.test_command import _run
from tests.cli.test_evaluate import KEYS, _lm_arguments, save_masked_lm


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
    assert list(written) == [*KEYS, 'backend', 'backend_settings']
    assert (written['backend'], written['backend_settings']) == ('onnx', {'num_threads': 1, 'quantize': 'output'})
    assert (result.backend, result.backend_settings) == ('onnx', {'num_threads': 1, 'quantize': 'output'})


def test_the_decode_step_time_is_a_positive_metric(tmp_path: Path) -> None:
    result = evaluate(*_lm_arguments(tmp_path, backend='torch'))

    assert set(result.metrics) == {'ce', 'decode_step_ms'}
    step = result.metrics['decode_step_ms']
    assert 0 < step['ci_low'] <= step['mean'] <= step['ci_high']
    written = json.loads((tmp_path / 'eval.json').read_text())
    assert (written['backend'], written['backend_settings']) == ('torch', {})


def test_the_result_schema_names_the_backend_and_the_step_time(capsys: pytest.CaptureFixture[str]) -> None:
    main(['schema', 'result'])
    properties = json.loads(capsys.readouterr().out)['properties']

    assert {'backend', 'backend_settings'} <= properties.keys()
    assert 'decode_step_ms' in properties['metrics']['description']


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
            ['--backend=onnx', '--bf16=true', '--packing=false'],
            r"\(eval\): \['bf16', 'packing'\] do not apply with backend, which scores blocks on the CPU",
        ),
        (
            ['--backend=torch', '--no_bf16', '--evaluator_name_or_path=evaluator'],
            r"\(eval\): \['bf16', 'evaluator_name_or_path'\] do not apply with backend",
        ),
        (['--backend=onnx', '--num_threads=-1'], r'num_threads: Input should be greater than or equal to 0'),
    ],
)
def test_arguments_that_do_not_apply_to_the_backend_are_errors(flags: list[str], problem: str) -> None:
    with pytest.raises(ArgumentsError, match=problem):
        parse_eval_arguments([*REQUIRED, *flags])


def test_the_default_bf16_is_kept_with_a_backend() -> None:
    args, _ = parse_eval_arguments([*REQUIRED, '--backend=onnx', '--quantize=linear'])
    assert (args.backend, args.bf16, args.backend_settings()) == ('onnx', True, {'quantize': 'linear'})
    args, _ = parse_eval_arguments([*REQUIRED, '--backend=onnx', '--export'])
    assert args.backend_settings() == {'export': True}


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
