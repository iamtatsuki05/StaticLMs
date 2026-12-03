"""`max_train_hours`: a run stopped by the time limit resumes from its checkpoint to the same end as an unbroken run."""

from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from staticlm_research.train import INCOMPLETE, train
from tests.cli.conftest import Parse


def test_a_stopped_run_resumes_to_the_weights_of_an_unbroken_run(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    unbroken = train(parse(train_config | {'output_dir': str(tmp_path / 'unbroken')}))

    config = train_config | {'output_dir': str(tmp_path / 'broken')}
    stopped = train(parse(config | {'max_train_hours': 1e-9}))  # stops after the first step
    assert (stopped / INCOMPLETE).read_text() == '1\n'
    assert not (stopped / 'model.safetensors').exists()
    assert [path.name for path in stopped.glob('checkpoint-*')] == ['checkpoint-1']

    resumed = train(parse(config | {'max_train_hours': 1.0}))
    assert not (resumed / INCOMPLETE).exists()
    assert not list(resumed.glob('checkpoint-*'))  # only kept to resume
    expected, got = load_file(unbroken / 'model.safetensors'), load_file(resumed / 'model.safetensors')
    assert expected.keys() == got.keys()
    for name in expected:
        torch.testing.assert_close(got[name], expected[name], rtol=1e-5, atol=1e-6, msg=name)


def test_max_train_hours_must_be_positive(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ValueError, match='max_train_hours'):
        parse(train_config | {'max_train_hours': 0})


def test_a_run_killed_before_its_time_limit_is_left_resumable(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from transformers import Trainer

    def killed(self: Trainer, *args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt  # as the job's time limit ends the process

    monkeypatch.setattr(Trainer, 'train', killed)
    config = train_config | {'output_dir': str(tmp_path / 'killed'), 'max_train_hours': 1.0}
    with pytest.raises(KeyboardInterrupt):
        train(parse(config))
    assert (tmp_path / 'killed' / INCOMPLETE).exists()


def test_a_chunk_with_other_arguments_does_not_resume_unless_told_to(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    config = train_config | {'output_dir': str(tmp_path / 'run')}
    train(parse(config | {'max_train_hours': 1e-9}))

    with pytest.raises(ValueError, match=r'training\.learning_rate.*--resume_despite_changes true'):
        train(parse(config | {'max_train_hours': 1.0, 'learning_rate': 1e-3}))
    resumed = train(parse(config | {'max_train_hours': 1.0, 'learning_rate': 1e-3, 'resume_despite_changes': True}))
    assert (resumed / 'model.safetensors').exists()


def test_a_chunk_of_other_code_does_not_resume(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import staticlm_research.train as module

    config = train_config | {'output_dir': str(tmp_path / 'run')}
    monkeypatch.setattr(module, 'code_commit', lambda: 'aaaa')
    train(parse(config | {'max_train_hours': 1e-9}))
    monkeypatch.setattr(module, 'code_commit', lambda: 'bbbb')
    with pytest.raises(ValueError, match=r'commit \(aaaa -> bbbb\)'):
        train(parse(config | {'max_train_hours': 1.0}))


def test_a_failed_final_save_leaves_the_run_resumable(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import staticlm_research.train as module

    def failing_save(trainer: Any) -> Path:
        raise OSError('Disk quota exceeded')

    monkeypatch.setattr(module, 'save_final_model', failing_save)
    config = train_config | {'output_dir': str(tmp_path / 'run'), 'max_train_hours': 1.0}
    with pytest.raises(OSError):
        train(parse(config))
    assert (tmp_path / 'run' / INCOMPLETE).exists()
