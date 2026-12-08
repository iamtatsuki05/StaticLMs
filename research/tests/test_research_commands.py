"""`python -m staticlms_research.train` and `python -m staticlms_research.evaluate` in their own processes, as they are
run: the logs they print and how they exit."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from staticlms.data import DataArguments
from staticlms_research import ReScanConfig, ReScanDecoder
from staticlms_research.eval_metrics import ResearchEvalArguments
from staticlms_research.evaluate import evaluate
from tests.config_files import write_config
from tests.slow_parquet import REPO_ROOT, write_parquet
from tests.text_data import save_tokenizer

ENV = {
    **os.environ,
    'PYTHONPATH': os.pathsep.join([str(REPO_ROOT / 'src'), str(REPO_ROOT), str(REPO_ROOT / 'research')]),
}


def test_train_command_logs_the_model_and_where_it_saved_it(train_config: dict[str, Any], tmp_path: Path) -> None:
    config = write_config(tmp_path / 'train.yaml', train_config | {'max_steps': 2})
    run = subprocess.run(
        [sys.executable, '-m', 'staticlms_research.train', str(config)],
        check=True,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env=ENV,
    )

    assert ' - INFO - staticlms_research.train - rescan: ' in run.stdout
    assert 'trainable parameters' in run.stdout
    assert f'Saved model to {tmp_path / "out"}\n' in run.stdout


def test_evaluate_command_exits_cleanly_after_scoring_the_start_of_a_parquet_stream(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = ReScanConfig(
        vocab_size=20, embedding_size=4, hidden_size=16, num_hidden_layers=1, max_position_embeddings=8
    )
    ReScanDecoder(config, torch.randn(20, 4)).save_pretrained(tmp_path / 'model')
    save_tokenizer(tmp_path / 'model', 20)
    valid = write_parquet(tmp_path / 'valid.parquet', 20)
    fields: dict[str, Any] = {'per_device_eval_batch_size': 4, 'bootstrap_samples': 50, 'greedy': True}
    expected = evaluate(
        ResearchEvalArguments(str(tmp_path / 'model'), str(tmp_path / 'eval.json'), **fields),
        DataArguments(validation_file=str(valid), max_eval_samples=1800),
    )
    flags = [
        *('--model_name_or_path', str(tmp_path / 'model'), '--validation_file', f'slow://{valid}'),
        *('--streaming', 'true', '--max_eval_samples', '1800', '--per_device_eval_batch_size', '4'),
        *('--bootstrap_samples', '50', '--greedy', 'true', '--output_file', str(tmp_path / 'streamed.json')),
    ]
    code = f'import tests.slow_parquet; from staticlms_research.evaluate import main; main({flags!r})'
    run = subprocess.run(
        [sys.executable, '-c', code], check=False, capture_output=True, text=True, timeout=60, cwd=REPO_ROOT, env=ENV
    )

    assert run.returncode == 0, run.stderr[-2000:]
    streamed = json.loads((tmp_path / 'streamed.json').read_text())
    assert {**streamed, 'validation_file': str(valid)} == expected.model_dump(mode='json')
