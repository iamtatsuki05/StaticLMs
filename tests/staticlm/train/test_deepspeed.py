"""DeepSpeed runs against a single-GPU run. They need Linux, two CUDA GPUs and the `distributed` extra.

DeepSpeed does not install on macOS, so these tests are skipped there and on CPU-only machines; run them on a
GPU node with `pytest tests/staticlm/train/test_deepspeed.py`.
"""

import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from staticlm.model.modeling_rescan import ReScanDecoder
from tests.staticlm.train.distributed_worker import run_workers

CONFIG_DIR = Path(__file__).parents[3] / 'config'

pytestmark = pytest.mark.skipif(
    sys.platform != 'linux' or torch.cuda.device_count() < 2 or importlib.util.find_spec('deepspeed') is None,
    reason='needs Linux, at least two CUDA GPUs and DeepSpeed (staticlm[distributed])',
)


def _gpu_config(train_config: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(train_config)
    np.random.default_rng(1).integers(0, 40, size=20000, dtype=np.uint16).tofile(config['data']['train_file'])
    del config['training']['per_device_train_batch_size']
    config['training'].update(
        global_batch_size=16,
        max_steps=6,
        logging_steps=1,
        use_cpu=False,
        bf16=False,
        include_num_input_tokens_seen=True,
    )
    config['data']['eval_file'] = None
    config['records'] = {'enabled': False}
    return config


@pytest.mark.parametrize(
    ('deepspeed_file', 'dispatch_batches'),
    [('zero1.json', True), ('zero2.json', True), ('autotp.json', True), ('autotp.json', False)],
)
def test_deepspeed_on_two_gpus_matches_one_gpu(
    train_config: dict[str, Any], tmp_path: Path, deepspeed_file: str, dispatch_batches: bool
) -> None:
    config = _gpu_config(train_config)
    config['training']['accelerator_config'] = {'dispatch_batches': dispatch_batches}
    single = run_workers(config, tmp_path / 'single', nproc=1, num_batches=0)[0]

    deepspeed = json.loads((CONFIG_DIR / 'deepspeed' / deepspeed_file).read_text())
    deepspeed['torch_autocast'] = {'enabled': False}  # float32 on both sides, so the runs agree to rounding
    config['training']['deepspeed'] = deepspeed
    ranks = run_workers(config, tmp_path / 'multi', nproc=2, num_batches=0)

    def losses(result: dict[str, Any]) -> list[float]:
        return [entry['loss'] for entry in result['log_history'] if 'loss' in entry]

    assert losses(ranks[0]) == pytest.approx(losses(single), abs=1e-4)
    # Throughput counts the 16 windows of a step once, also when the AutoTP ranks all read them.
    for entry in (e for e in ranks[0]['log_history'] if 'samples_per_second' in e):
        assert entry['samples_per_second'] * entry['seconds_per_step'] == pytest.approx(16)
        assert entry['tokens_per_second'] * entry['seconds_per_step'] == pytest.approx(16 * 8)
    # The saved model is whole (AutoTP shards gathered) and holds the same weights.
    expected = ReScanDecoder.from_pretrained(tmp_path / 'single/final').state_dict()
    saved = ReScanDecoder.from_pretrained(tmp_path / 'multi/final').state_dict()
    assert saved.keys() == expected.keys()
    for name, value in expected.items():
        torch.testing.assert_close(saved[name].float(), value.float(), rtol=0, atol=1e-4, msg=name)
