"""`distributed_worker.main` with the static table of rank 1 shifted when `SHIFT_STATIC_TABLE=1`, as if that rank
had loaded another revision of the static model."""

import os
import sys

import torch
from transformers import Trainer

from staticlms.cli.arguments import ParsedArguments
from staticlms.cli.train import build_trainer
from tests.cli.distributed_worker import main


def build(args: ParsedArguments) -> Trainer:
    trainer = build_trainer(args)
    if os.environ.get('SHIFT_STATIC_TABLE') == '1' and os.environ['RANK'] == '1':
        assert trainer.model is not None
        with torch.no_grad():
            trainer.model.get_buffer('model.static_table').add_(1)
    return trainer


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), build=build)
