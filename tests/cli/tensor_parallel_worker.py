"""`distributed_worker.main` with accelerate's tensor parallelism allowed on CPU processes.

accelerate takes a `ParallelismConfig` only on GPUs and other accelerators (`Accelerator.multi_device`), so on CPU it
refuses the tensor-parallel run that it would hand on unchanged on GPUs: the model arrives split, accelerate wraps
nothing around it, and every process reads the same batch. Counting the CPU processes as such devices lets the
Trainer's path run in a test. On macOS, transformers also takes the machine's accelerator (MPS) for the
barrier after saving, which gloo cannot run there; the processes are told there is none, as on a Linux CPU machine.
"""

import sys

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedType

from tests.cli.distributed_worker import main

multi_device = Accelerator.multi_device.fget
assert multi_device is not None


def multi_device_or_cpu(self: Accelerator) -> bool:
    return bool(multi_device(self)) or self.distributed_type == DistributedType.MULTI_CPU


Accelerator.multi_device = property(multi_device_or_cpu)  # type: ignore[method-assign]


def no_accelerator(check: bool = False) -> torch.device:
    return torch.device('cpu')


if sys.platform == 'darwin':
    torch._C._get_accelerator = no_accelerator

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
