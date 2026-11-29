from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from transformers import TrainingArguments
from transformers.trainer_utils import SchedulerType

from rescan.model.backbones import Backbone
from rescan.model.conditioning import Conditioning
from rescan.model.static_table import TableSource
from rescan.train.schedulers import CUSTOM_SCHEDULERS


class ModelArguments(BaseModel):
    """Architecture fields of `ReScanConfig`. The table sets `vocab_size` and `static_dim`.

    Attributes:
        backbone: Sequence model.
        conditioning: How the sentence vector enters the decoder.
        hidden_size: Decoder width.
        num_layers: Backbone depth.
        num_heads: Attention heads (transformer only).
        max_positions: Sentence length in tokens. Training windows have this length.
    """

    model_config = ConfigDict(extra='forbid')

    backbone: Backbone = Backbone.TRANSFORMER
    conditioning: Conditioning = Conditioning.RESIDUAL
    hidden_size: int = Field(256, ge=1)
    num_layers: int = Field(1, ge=0)
    num_heads: int = Field(4, ge=1)
    max_positions: int = Field(32, ge=1)


class TableArguments(BaseModel):
    """Where the static table comes from.

    Attributes:
        source: `npy` or `model2vec`.
        path: `.npy` file, or model2vec directory / Hub id.
        random_seed: Replace the table with Gaussian noise from this seed (control condition).
    """

    model_config = ConfigDict(extra='forbid')

    source: TableSource = TableSource.NPY
    path: str
    random_seed: int | None = None


class DataArguments(BaseModel):
    """Token files.

    Attributes:
        train_file: `.bin` file sampled with random windows.
        eval_file: Optional `.bin` file for evaluation during training (`eval_strategy`).
        max_eval_windows: Windows taken from the start of `eval_file`.
    """

    model_config = ConfigDict(extra='forbid')

    train_file: Path
    eval_file: Path | None = None
    max_eval_windows: int | None = Field(None, ge=1)


class TrainConfig(BaseModel):
    """Everything `rescan.train.run.train` needs.

    Attributes:
        model: Architecture.
        table: Static table.
        data: Token files.
        training: Keyword arguments of `ReScanTrainingArguments`.
    """

    model_config = ConfigDict(extra='forbid')

    model: ModelArguments
    table: TableArguments
    data: DataArguments
    training: dict[str, Any]


@dataclass
class ReScanTrainingArguments(TrainingArguments):
    """`TrainingArguments` with two additions.

    `custom_lr_scheduler` selects a schedule from `rescan.train.schedulers.CUSTOM_SCHEDULERS` (for example
    `prelim_cosine`) in place of `lr_scheduler_type`, and `decay_all_parameters` applies weight decay to every
    parameter instead of skipping biases and LayerNorm weights.
    """

    custom_lr_scheduler: str | None = field(
        default=None,
        metadata={
            'help': f'Schedule from {sorted(CUSTOM_SCHEDULERS)} used in place of lr_scheduler_type. '
            'Leave lr_scheduler_type and lr_scheduler_kwargs unset when you set this.'
        },
    )
    decay_all_parameters: bool = field(
        default=False, metadata={'help': 'Apply weight decay to biases and LayerNorm weights too.'}
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.custom_lr_scheduler is None:
            return
        if self.custom_lr_scheduler not in CUSTOM_SCHEDULERS:
            raise ValueError(
                f'unknown custom_lr_scheduler {self.custom_lr_scheduler!r}, choose from {sorted(CUSTOM_SCHEDULERS)}'
            )
        if self.lr_scheduler_type != SchedulerType(TrainingArguments.lr_scheduler_type):
            raise ValueError(
                f'custom_lr_scheduler={self.custom_lr_scheduler!r} replaces lr_scheduler_type, '
                f'but lr_scheduler_type is also set to {SchedulerType(self.lr_scheduler_type).value!r}'
            )
        if self.lr_scheduler_kwargs:
            raise ValueError(
                f'custom_lr_scheduler={self.custom_lr_scheduler!r} takes no lr_scheduler_kwargs, '
                f'got {self.lr_scheduler_kwargs!r}'
            )
