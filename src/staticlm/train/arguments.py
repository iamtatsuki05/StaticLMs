import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from transformers import PreTrainedModel, TrainingArguments
from transformers.trainer_utils import SaveStrategy, SchedulerType
from transformers.training_args import OptimizerNames
from transformers.utils import strtobool

from staticlm.experimental.backbones import Backbone
from staticlm.experimental.rescan.conditioning import Conditioning
from staticlm.experimental.rescan.configuration_rescan import ReScanConfig
from staticlm.experimental.rescan.modeling_rescan import ReScanDecoder
from staticlm.experimental.span_lm.configuration_span_lm import PlanSource, PlanTarget, SpanLMConfig
from staticlm.experimental.span_lm.modeling_span_lm import SpanLM
from staticlm.models.input_embeddings import InputEmbedding
from staticlm.models.output_embeddings import OutputEmbedding
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG, StaticLMConfig
from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM
from staticlm.models.static_table import TableSource
from staticlm.train.distributed import (
    autotp_size,
    check_deepspeed_config,
    data_parallel_size,
    load_deepspeed_config,
    per_device_batch_size,
)
from staticlm.train.records import DEFAULT_MAX_PATCH_BYTES, MetaField
from staticlm.train.schedulers import CUSTOM_SCHEDULERS
from staticlm.train.tracking import TrackerExtra

DEFAULT_RECORDED_ENVIRONMENT = [
    'SLURM_JOB_ID',
    'SLURM_JOB_NAME',
    'SLURM_ARRAY_JOB_ID',
    'SLURM_ARRAY_TASK_ID',
    'SLURM_JOB_PARTITION',
    'SLURM_JOB_NUM_NODES',
    'SLURM_NTASKS',
    'SLURM_GPUS_ON_NODE',
    'SLURM_CPUS_PER_TASK',
    'CUDA_VISIBLE_DEVICES',
    'WORLD_SIZE',
    'LOCAL_WORLD_SIZE',
]
SECRET_NAME_PARTS = ('TOKEN', 'KEY', 'SECRET', 'PASSWORD', 'PASSWD', 'CREDENTIAL', 'AUTH')


class ReScanArguments(BaseModel):
    """Architecture fields of `ReScanConfig` (`architecture: rescan`). The table sets `vocab_size` and `embedding_size`.

    Attributes:
        architecture: Selects the ReScan decoder.
        backbone: Sequence model.
        conditioning: How the sentence vector enters the decoder.
        hidden_size: Decoder width.
        num_hidden_layers: Backbone depth.
        num_attention_heads: Attention heads (transformer only).
        max_position_embeddings: Sentence length in tokens. Training windows have this length.
    """

    model_config = ConfigDict(extra='forbid')

    architecture: Literal['rescan']
    backbone: Backbone = Backbone.TRANSFORMER
    conditioning: Conditioning = Conditioning.RESIDUAL
    hidden_size: int = Field(256, ge=1)
    num_hidden_layers: int = Field(1, ge=0)
    num_attention_heads: int = Field(4, ge=1)
    max_position_embeddings: int = Field(32, ge=1)

    def build(self, table: torch.Tensor) -> PreTrainedModel:
        """The decoder these fields describe, holding `table`."""
        fields = self.model_dump(mode='json', exclude={'architecture'})
        return ReScanDecoder(ReScanConfig(vocab_size=table.shape[0], embedding_size=table.shape[1], **fields), table)


class StaticLMArguments(BaseModel):
    """Architecture fields of `StaticLMConfig` (`architecture: static_lm`). The table sets `vocab_size` and `embedding_size`.

    Attributes:
        architecture: Selects the causal language model.
        input_embedding: What the tokens read become (see `staticlm.models.input_embeddings`).
        output_embedding: The output layer (see `staticlm.models.output_embeddings`).
        hidden_size: Model width.
        num_hidden_layers: Transformer layers.
        num_attention_heads: Attention heads.
        max_position_embeddings: Window length in tokens. Training windows have this length.
    """

    model_config = ConfigDict(extra='forbid')

    architecture: Literal['static_lm']
    input_embedding: InputEmbedding = InputEmbedding.LEARNED
    output_embedding: OutputEmbedding = OutputEmbedding.LEARNED
    hidden_size: int = Field(256, ge=1)
    num_hidden_layers: int = Field(1, ge=0)
    num_attention_heads: int = Field(4, ge=1)
    max_position_embeddings: int = Field(512, ge=1)

    def build(self, table: torch.Tensor) -> PreTrainedModel:
        """The language model these fields describe, holding `table`."""
        text_config = DEFAULT_TEXT_CONFIG | {
            'n_embd': self.hidden_size,
            'n_layer': self.num_hidden_layers,
            'n_head': self.num_attention_heads,
            'n_positions': self.max_position_embeddings,
        }
        config = StaticLMConfig(
            vocab_size=table.shape[0],
            embedding_size=table.shape[1],
            input_embedding=self.input_embedding.value,
            output_embedding=self.output_embedding.value,
            text_config=text_config,
        )
        return StaticLMForCausalLM(config, table)


class SpanLMArguments(BaseModel):
    """Architecture fields of `SpanLMConfig` (`architecture: span_lm`). The table sets `vocab_size` and `embedding_size`.

    See `SpanLMConfig` for each field. Its checks of the combinations (for example `plan_noise` only with
    `plan: oracle`) run when the config is validated.
    """

    model_config = ConfigDict(extra='forbid')

    architecture: Literal['span_lm']
    hidden_size: int = Field(256, ge=1)
    num_hidden_layers: int = Field(1, ge=0)
    planner_layers: int = Field(4, ge=0)
    num_attention_heads: int = Field(4, ge=1)
    max_position_embeddings: int = Field(512, ge=1)
    span_length: int = Field(8, ge=4)
    conditioning: Conditioning = Conditioning.RESIDUAL
    plan: PlanSource = PlanSource.JOINT
    target: PlanTarget = PlanTarget.CONTENT_ORDER
    gamma: float = Field(0.7, gt=0)
    plan_loss_weight: float = Field(1.0, ge=0)
    plan_noise: float = Field(0.0, ge=0)
    planner_only: bool = False
    flow_unconditional: bool = False

    @model_validator(mode='after')
    def _check_combination(self) -> 'SpanLMArguments':
        SpanLMConfig(**self.model_dump(mode='json', exclude={'architecture'}))
        return self

    def build(self, table: torch.Tensor) -> PreTrainedModel:
        """The two-stage model these fields describe, holding `table`."""
        fields = self.model_dump(mode='json', exclude={'architecture'})
        return SpanLM(SpanLMConfig(vocab_size=table.shape[0], embedding_size=table.shape[1], **fields), table)


ModelArguments = Annotated[ReScanArguments | StaticLMArguments | SpanLMArguments, Field(discriminator='architecture')]
"""The `model` section. `architecture` picks the model; each one has its own fields."""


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
        train_file: `.bin` file the training windows are read from.
        train_windows: `random` draws windows at uniformly random offsets with replacement (`RandomWindowDataset`);
            `epoch` reads the non-overlapping windows in a new random order each pass (`EpochWindowDataset`).
        eval_file: Optional `.bin` file for evaluation during training (`eval_strategy`).
        max_eval_windows: Windows taken from the start of `eval_file`.
    """

    model_config = ConfigDict(extra='forbid')

    train_file: Path
    train_windows: Literal['random', 'epoch'] = 'random'
    eval_file: Path | None = None
    max_eval_windows: int | None = Field(None, ge=1)


class RecordsArguments(BaseModel):
    """Run records written to `<output_dir>/_staticlm/` (see `staticlm.train.records`).

    Attributes:
        enabled: Write `config.yaml`, `run_meta.json` and `progress.jsonl`.
        exclude: `run_meta.json` sections to leave out, for example `hostname` or `command`.
        environment: Environment variables to record when set. Only listed names are read, and names that look
            like credentials are rejected.
        max_patch_bytes: Longest `uncommitted.patch` to write. A longer diff is cut, and `run_meta.json` says so.
    """

    model_config = ConfigDict(extra='forbid')

    enabled: bool = True
    exclude: list[MetaField] = Field(default_factory=list)
    environment: list[str] = Field(default_factory=lambda: list(DEFAULT_RECORDED_ENVIRONMENT))
    max_patch_bytes: int = Field(default=DEFAULT_MAX_PATCH_BYTES, ge=0)

    @field_validator('environment')
    @classmethod
    def _no_secrets(cls, names: list[str]) -> list[str]:
        for name in names:
            if any(part in name.upper() for part in SECRET_NAME_PARTS):
                raise ValueError(f'{name!r} looks like a credential; run records never store such variables')
        return names


class TrackingArguments(BaseModel):
    """W&B settings for `report_to: wandb`, and what the trackers get of the run records.

    The `wandb_*` fields are passed to `wandb.init` through its environment variables and need `wandb` in
    `report_to`.

    Attributes:
        wandb_project: `WANDB_PROJECT`. W&B's default project is `huggingface`.
        wandb_entity: `WANDB_ENTITY`, the user or team.
        wandb_group: `WANDB_RUN_GROUP`.
        wandb_tags: `WANDB_TAGS`. A tag cannot contain a comma, the separator of that variable.
        extra_run_meta: `run_meta.json` items to send to the trackers on top of the default (git commit and dirty
            flag, versions, GPUs, world size).
    """

    model_config = ConfigDict(extra='forbid')

    wandb_project: str | None = None
    wandb_entity: str | None = None
    wandb_group: str | None = None
    wandb_tags: list[str] = Field(default_factory=list)
    extra_run_meta: list[TrackerExtra] = Field(default_factory=list)

    @field_validator('wandb_tags')
    @classmethod
    def _no_commas(cls, tags: list[str]) -> list[str]:
        for tag in tags:
            if ',' in tag:
                raise ValueError(f'W&B tag {tag!r} contains a comma, which WANDB_TAGS uses to separate tags')
        return tags

    def wandb_environment(self) -> dict[str, str | None]:
        """`WANDB_*` variable name to value, `None` where the config leaves it unset."""
        return {
            'WANDB_PROJECT': self.wandb_project,
            'WANDB_ENTITY': self.wandb_entity,
            'WANDB_RUN_GROUP': self.wandb_group,
            'WANDB_TAGS': ','.join(self.wandb_tags) or None,
        }


class TrainConfig(BaseModel):
    """Everything `staticlm.train.run.train` needs.

    Attributes:
        model: Architecture, chosen by `model.architecture`.
        table: Static table.
        data: Token files.
        training: Keyword arguments of `StaticLMTrainingArguments`, plus `global_batch_size` (windows per optimizer
            step over all processes) in place of `per_device_train_batch_size`.
        records: Run records in `<output_dir>/_staticlm/`.
        tracking: W&B settings.
    """

    model_config = ConfigDict(extra='forbid')

    model: ModelArguments
    table: TableArguments
    data: DataArguments
    training: dict[str, Any]
    records: RecordsArguments = Field(default_factory=RecordsArguments)
    tracking: TrackingArguments = Field(default_factory=TrackingArguments)

    @model_validator(mode='after')
    def _check_parallelism(self) -> 'TrainConfig':
        global_batch_size = self.training.get('global_batch_size')
        if global_batch_size is not None:
            if self.training.get('per_device_train_batch_size') is not None:
                raise ValueError(
                    'set training.global_batch_size or training.per_device_train_batch_size, not both '
                    '(on the command line, add --training.per_device_train_batch_size=None)'
                )
            if not isinstance(global_batch_size, int) or global_batch_size < 1:
                raise ValueError(f'training.global_batch_size must be a positive integer, got {global_batch_size!r}')
            if self.training.get('auto_find_batch_size'):
                raise ValueError(
                    'training.auto_find_batch_size halves per_device_train_batch_size after running out of memory, '
                    'which would shrink global_batch_size; use gradient_accumulation_steps instead'
                )
        tensor_parallel = autotp_size(load_deepspeed_config(self.training.get('deepspeed')))
        if tensor_parallel < 1:
            # DeepSpeed reads 0 as off, but the Trainer divides the world size by it.
            raise ValueError(f'tensor_parallel.autotp_size must be at least 1, got {tensor_parallel}')
        if tensor_parallel > 1:
            if not isinstance(self.model, ReScanArguments):
                raise ValueError(
                    f'DeepSpeed AutoTP has only been checked with the rescan decoder, not model.architecture='
                    f'{self.model.architecture!r}; use DDP or ZeRO'
                )
            if self.model.backbone != Backbone.TRANSFORMER or self.model.num_hidden_layers == 0:
                raise ValueError(
                    'DeepSpeed AutoTP splits the attention and MLP layers of Transformer blocks, but backbone='
                    f'{self.model.backbone.value!r} with num_hidden_layers={self.model.num_hidden_layers} has none; use DDP or ZeRO'
                )
            if self.model.num_attention_heads % tensor_parallel:
                raise ValueError(
                    f'AutoTP gives each rank whole attention heads: num_attention_heads ({self.model.num_attention_heads}) must be '
                    f'divisible by tensor_parallel.autotp_size ({tensor_parallel})'
                )
        return self

    def training_arguments(self) -> 'StaticLMTrainingArguments':
        """Build the `StaticLMTrainingArguments`, turning `global_batch_size` into `per_device_train_batch_size`."""
        training = dict(self.training)
        global_batch_size = training.pop('global_batch_size', None)
        if global_batch_size is not None:
            training['per_device_train_batch_size'] = per_device_batch_size(
                global_batch_size,
                data_parallel_size(load_deepspeed_config(training.get('deepspeed'))),
                training.get('gradient_accumulation_steps', 1),
            )
        return StaticLMTrainingArguments(**training)


MUON_COMPANION_OPTIMIZERS = frozenset({'adamw_torch', 'adamw_torch_fused', 'adafactor', 'sgd'})
"""Values of `optim` that `use_muon` can pair with Muon."""


@dataclass
class StaticLMTrainingArguments(TrainingArguments):
    """`TrainingArguments` with four additions.

    `custom_lr_scheduler` selects a schedule from `staticlm.train.schedulers.CUSTOM_SCHEDULERS` (for example
    `prelim_cosine`) in place of `lr_scheduler_type`, `decay_all_parameters` applies weight decay to every
    parameter instead of skipping biases and LayerNorm weights, and `log_spaced_saves` saves checkpoints at
    llm-jp Megatron-LM's log-spaced steps instead of every `save_steps`. `use_muon` trains the weight matrices
    with Muon (`muon_learning_rate`, `muon_momentum`) and the rest with `optim`.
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
    log_spaced_saves: bool = field(
        default=False,
        metadata={
            'help': 'Save at steps 1-9, every 10 to 90, every 100 to 9,900, then every 1,000, and at the last step, '
            'in place of every save_steps. Needs save_strategy=steps.'
        },
    )

    use_muon: bool = field(
        default=False,
        metadata={
            'help': 'Update the nn.Linear weight matrices (all but the vocabulary projection) with torch.optim.Muon '
            'and every other parameter with `optim`.'
        },
    )
    muon_learning_rate: float = field(
        default=0.02, metadata={'help': 'Peak learning rate of Muon; the schedule scales it like learning_rate.'}
    )
    muon_momentum: float = field(default=0.95, metadata={'help': 'Momentum of Muon.'})

    def __post_init__(self) -> None:
        if self.use_muon and self.deepspeed is not None:
            raise ValueError('use_muon cannot be combined with training.deepspeed, which wraps a single optimizer')
        if self.use_muon and self.muon_learning_rate <= 0:
            raise ValueError(f'muon_learning_rate must be positive, got {self.muon_learning_rate}')
        if self.use_muon and not 0 <= self.muon_momentum < 1:
            raise ValueError(f'muon_momentum must be in [0, 1), got {self.muon_momentum}')
        if self.deepspeed is None and strtobool(os.environ.get('ACCELERATE_USE_DEEPSPEED', 'false')):
            raise ValueError(
                'DeepSpeed was chosen through accelerate (accelerate config or --use_deepspeed), which bypasses '
                "staticlm's checks; pass the DeepSpeed config with training.deepspeed instead"
            )
        if self.deepspeed is not None:
            deepspeed_config = load_deepspeed_config(self.deepspeed)
            assert deepspeed_config is not None
            check_deepspeed_config(deepspeed_config)
        super().__post_init__()
        if self.use_muon and OptimizerNames(self.optim).value not in MUON_COMPANION_OPTIMIZERS:
            # The others take the model or build their own parameter groups, which the split would bypass.
            raise ValueError(
                f'use_muon supports optim in {sorted(MUON_COMPANION_OPTIMIZERS)}, got '
                f'{OptimizerNames(self.optim).value!r}'
            )
        if self.log_spaced_saves and self.save_strategy != SaveStrategy.STEPS:
            raise ValueError(
                f'log_spaced_saves needs save_strategy=steps, got {SaveStrategy(self.save_strategy).value!r}'
            )
        # load_best_model_at_end sets metric_for_best_model in super().__post_init__().
        if self.log_spaced_saves and self.metric_for_best_model is not None:
            raise ValueError(
                'log_spaced_saves cannot be combined with load_best_model_at_end or metric_for_best_model: the best '
                'evaluation step is usually not a saved step, so the Trainer would keep or load another checkpoint'
            )
        if self.log_spaced_saves and self.save_total_limit is not None:
            raise ValueError(
                'log_spaced_saves cannot be combined with save_total_limit, which deletes the early checkpoints '
                'that log-spaced saving is for'
            )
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
