"""One process of a multi-process test run, started by `torchrun` from `test_distributed.py` / `test_deepspeed.py`.

Usage: `torchrun --nproc_per_node N distributed_worker.py CONFIG_JSON OUT_DIR NUM_BATCHES`.

Each rank writes `OUT_DIR/rank<k>.json` with its per-device batch size, the input ids of its first `NUM_BATCHES`
batches from the Trainer's own data loader and, after training, the log history. The trained model is saved to
`OUT_DIR/final` with `Trainer.save_model`, which gathers DeepSpeed AutoTP shards.
"""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from staticlm.train.arguments import TrainConfig
from staticlm.train.run import build_trainer


def main(config_path: str, out_dir: str, num_batches: int) -> None:
    config = TrainConfig.model_validate(json.loads(Path(config_path).read_text()))
    trainer = build_trainer(config)
    batches = []
    if num_batches:
        for batch in trainer.get_train_dataloader():
            batches.append(batch['input_ids'].tolist())
            if len(batches) == num_batches:
                break
    trainer.train()
    trainer.save_model(str(Path(out_dir) / 'final'))
    rank = int(os.environ.get('RANK', '0'))
    result = {
        'per_device_train_batch_size': trainer.args.per_device_train_batch_size,
        'batches': batches,
        'log_history': trainer.state.log_history,
    }
    (Path(out_dir) / f'rank{rank}.json').write_text(json.dumps(result))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def run_workers(config: dict[str, Any], out: Path, nproc: int, num_batches: int) -> list[dict[str, Any]]:
    """Run this file under `torchrun` with `nproc` processes and return each rank's result."""
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / 'config.json'
    config_path.write_text(json.dumps(config))
    # Loopback only: the machine's hostname may not resolve to a reachable address (sandboxes, DHCP names).
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'GLOO_SOCKET_IFNAME': 'lo0' if sys.platform == 'darwin' else 'lo'}
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    command = [sys.executable, '-m', 'torch.distributed.run', '--nnodes=1', '--master_addr=127.0.0.1']
    command += [f'--master_port={port}', f'--nproc_per_node={nproc}']
    run = subprocess.run(
        [*command, __file__, str(config_path), str(out), str(num_batches)],
        check=False,  # the error below carries the workers' stderr
        env=env,
        capture_output=True,
        text=True,
        timeout=100,
    )
    if run.returncode:
        raise RuntimeError(f'torchrun exited with {run.returncode}:\n{run.stderr[-5000:]}')
    return [json.loads((out / f'rank{rank}.json').read_text()) for rank in range(nproc)]


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
