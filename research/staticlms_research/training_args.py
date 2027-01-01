"""Training arguments for research runs: custom learning-rate schedules, full-parameter weight decay, time-limited
job resumption, auxiliary objectives, layer transplantation, and DeepSpeed AutoTP tensor parallelism."""

from dataclasses import dataclass, field
from typing import Any

from transformers.trainer_utils import SchedulerType

from staticlms.training_args import StaticLMTrainingArguments, autotp_size, load_deepspeed_config, world_size
from staticlms_research.schedulers import CUSTOM_SCHEDULERS


def check_autotp_config(deepspeed_config: dict[str, Any]) -> None:
    """Reject an AutoTP setting the Trainer cannot run as written.

    Raises:
        ValueError: `autotp_size` is below 1, differs from the number of processes, or comes without
            `stage3_gather_16bit_weights_on_model_save`.
    """
    tensor_parallel = autotp_size(deepspeed_config)
    if tensor_parallel < 1:
        # DeepSpeed reads 0 as off, but the Trainer divides the world size by it.
        raise ValueError(f'tensor_parallel.autotp_size must be at least 1, got {tensor_parallel}')
    if tensor_parallel == 1:
        return
    # accelerate builds one tensor-parallel group of all processes and gives every process the same batch.
    if world_size() != tensor_parallel:
        raise ValueError(
            f'tensor_parallel.autotp_size ({tensor_parallel}) must equal the number of processes '
            f'({world_size()}): the Trainer puts every process in one tensor-parallel group, so the processes '
            'beyond autotp_size would repeat the same batch'
        )
    zero = deepspeed_config.get('zero_optimization', {})
    if zero.get('stage3_gather_16bit_weights_on_model_save') is not True:
        raise ValueError(
            'AutoTP needs zero_optimization.stage3_gather_16bit_weights_on_model_save: true; without it the '
            'Trainer cannot gather the tensor-parallel shards and saves no model weights'
        )


@dataclass
class ResearchTrainingArguments(StaticLMTrainingArguments):
    """`StaticLMTrainingArguments` extended with research training, evaluation, and DeepSpeed AutoTP options.

    `custom_lr_scheduler` selects a schedule from `staticlms_research.schedulers.CUSTOM_SCHEDULERS` (for example
    `prelim_cosine`) instead of `lr_scheduler_type`, and `decay_all_parameters` applies weight decay to every
    parameter instead of skipping biases and LayerNorm weights. `input_lr_multiplier` scales the learning rate of the
    input layer's parameters. `downstream_eval_suite` scores a benchmark suite from `staticlms_research.downstream` at
    evaluation steps (every `downstream_eval_steps` steps when set), and `encoder_probe_steps` runs the probes in
    `staticlms_research.probes` on a masked language model. `next_chunk_loss_weight` and `input_mask_rate` add the
    auxiliary training objectives from `staticlms_research.objectives`. `block_diffusion_size` trains a block-diffusion
    denoiser (`staticlms_research.block_diffusion`) instead of next-token prediction. `max_train_hours` splits a long
    run across time-limited jobs (`staticlms_research.train.train`) and saves a checkpoint every `checkpoint_hours` so
    an interrupted job can resume cleanly. A DeepSpeed config with `tensor_parallel.autotp_size` above 1 shards the
    Transformer blocks across that many processes over a shared batch.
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
    resume_despite_changes: bool = field(
        default=False,
        metadata={
            'help': 'With max_train_hours, resume even when the code commit or the arguments differ from those the run '
            'started with (recorded in output_dir/run_identity.json).'
        },
    )
    downstream_eval_suite: str | None = field(
        default=None,
        metadata={
            'help': 'Suite of staticlms_research.downstream.SUITES (for example training) scored after the dev-loss '
            'evaluation and logged beside it. Needs the downstream extra.'
        },
    )
    max_train_hours: float | None = field(
        default=None,
        metadata={
            'help': 'Stop after this many hours of training, with a checkpoint and the file incomplete in '
            'output_dir, and resume from the last checkpoint of output_dir when started again: for jobs with a time '
            'limit. Without a checkpoint in output_dir the run starts from the beginning.'
        },
    )
    checkpoint_hours: float | None = field(
        default=None,
        metadata={
            'help': 'With max_train_hours, also save a checkpoint after every this many hours of training, so that a '
            'job killed without warning loses at most that much. The newest two complete checkpoints are kept.'
        },
    )
    weight_snapshot_fractions: list[float] | None = field(
        default=None,
        metadata={
            'help': 'Save the weights at these fractions of the run (each rounded down to a logging step) in '
            'output_dir/snapshot-<step>, which no checkpoint rotation deletes.'
        },
    )
    kept_checkpoint_fractions: list[float] | None = field(
        default=None,
        metadata={
            'help': 'Save a checkpoint at these fractions of the run (each rounded down to a logging step) and keep a '
            'copy in output_dir/kept-checkpoint-<step>: a full resume state that a later run restarts from with '
            '--resume_from_checkpoint.'
        },
    )
    ddp_bf16_gradients: bool = field(
        default=False,
        metadata={
            'help': 'Under DDP, all-reduce the gradients in bf16 (torch.distributed bf16_compress_hook): half the '
            'bytes of the all-reduce that limits the speed-up of a small model, at bf16 precision of the averaged '
            'gradient.'
        },
    )
    input_lr_multiplier: float | None = field(
        default=None,
        metadata={
            'help': "Train the input layer's parameters (model.input_embedding.*) at learning_rate times this, in "
            'parameter groups of their own that the schedule scales like the others; with a tied output, its table is '
            'also the output matrix. The same as learning_rate_multipliers {"input": this}, which it sets; kept for '
            'the runs that name it. Not with use_muon, and not under FSDP.'
        },
    )
    downstream_eval_steps: int | None = field(
        default=None,
        metadata={
            'help': 'Score downstream_eval_suite only at the evaluations whose step is a multiple of this; at every '
            'evaluation when unset.'
        },
    )
    downstream_eval_first_step: int | None = field(
        default=None,
        metadata={
            'help': 'Score downstream_eval_suite at this step and at each step about 1.41 times the one before '
            '(staticlms_research.scored_steps.doubling_steps), evaluating the dev loss there too, and at the last step: '
            'points evenly spaced in log tokens, in place of downstream_eval_steps.'
        },
    )
    encoder_probe_steps: int | None = field(
        default=None,
        metadata={
            'help': 'Run the cheap probes of a masked language model (staticlms_research.probes: an SST-2 linear probe '
            'and the STS-B cosine of its frozen body) after the evaluations whose step is a multiple of this and '
            'after the last one.'
        },
    )

    next_chunk_loss_weight: float | None = field(
        default=None,
        metadata={
            'help': 'Add this weight times the next-chunk loss (staticlms_research.objectives) to the training loss: a '
            'head on the last hidden state predicts the mean static row of the next next_chunk_size tokens. The head '
            'is not saved with the model.'
        },
    )
    next_chunk_size: int = field(default=16, metadata={'help': 'Tokens per chunk of next_chunk_loss_weight.'})
    input_mask_rate: float | None = field(
        default=None,
        metadata={
            'help': 'In training only, replace each input token by the mask token with this probability; the labels '
            'keep the real tokens (MEAP).'
        },
    )

    block_diffusion_size: int | None = field(
        default=None,
        metadata={
            'help': 'Train a block-diffusion denoiser (staticlms_research.block_diffusion, BD3-LM) on blocks of this many '
            'tokens in place of next-token prediction; block_size itself gives MDLM. The dev loss is then the bound in '
            'nats per token (one mask draw per block, the same draws at every evaluation). The model config records '
            'it with the mask token. One process on one device; not with the other objectives or downstream_eval_suite.'
        },
    )

    block_diffusion_rates: list[float] | None = field(
        default=None,
        metadata={
            'help': 'The range (two numbers) of the mask rate per block in block-diffusion training; default the clipped '
            'range BD3-LM reports for the block size (staticlms_research.block_diffusion.MASK_RATES), else 0 1.'
        },
    )
    init_from: str | None = field(
        default=None,
        metadata={
            'help': 'Start from the weights of this saved model (save_pretrained), which must have the parameters and '
            'buffers of the model the run builds; the optimiser, schedule and data start afresh. The model must '
            'have been saved by a run of this package (its run_identity.json), and this run must read none of the '
            'training data that run read.'
        },
    )
    transplant_from: str | None = field(
        default=None,
        metadata={
            'help': 'Start the input map and the first body layer from those of this saved model '
            '(staticlms_research.transplant), which must hold tensors of the same names and shapes and the same static '
            'table; the other layers start from their initialisation.'
        },
    )
    # None rather than False, so that the recorded arguments of every other run stay as they were.
    freeze_transplant: bool | None = field(
        default=None,
        metadata={
            'help': 'When true, freeze the layers copied by transplant_from and exclude them from the optimizer.'
        },
    )

    # None rather than False, as freeze_transplant.
    transplant_layer_only: bool | None = field(
        default=None,
        metadata={
            'help': 'When true, copy only the first body layer from transplant_from (allowing a donor with a different '
            'input layer) and initialize the input map from scratch.'
        },
    )

    downstream_eval_batch_size: int | None = field(
        default=None,
        metadata={'help': 'Examples per batch for downstream_eval_suite only (default 64).'},
    )

    def __post_init__(self) -> None:
        if (self.freeze_transplant or self.transplant_layer_only) and self.transplant_from is None:
            raise ValueError('freeze_transplant and transplant_layer_only apply only with transplant_from')
        if self.transplant_from is not None and self.init_from is not None:
            raise ValueError('set init_from (the whole model) or transplant_from (its first layer), not both')
        if self.input_lr_multiplier is not None:
            if self.input_lr_multiplier <= 0:
                raise ValueError(f'input_lr_multiplier must be positive, got {self.input_lr_multiplier}')
            if self.use_muon:
                raise ValueError('input_lr_multiplier applies to the AdamW groups, not with use_muon')
            if self.learning_rate_multipliers is not None:
                raise ValueError('set input_lr_multiplier or learning_rate_multipliers, not both')
            # The library's mechanism gives the groups, rates and order this flag always gave.
            self.learning_rate_multipliers = {'input': self.input_lr_multiplier}
        super().__post_init__()
        if self.block_diffusion_rates is not None and self.block_diffusion_size is None:
            raise ValueError('block_diffusion_rates needs block_diffusion_size')
        if self.block_diffusion_size is not None:
            if self.block_diffusion_size < 1:
                raise ValueError(f'block_diffusion_size must be at least 1, got {self.block_diffusion_size}')
            others = {
                'next_chunk_loss_weight': self.next_chunk_loss_weight,
                'input_mask_rate': self.input_mask_rate,
                # The suite scores next-token likelihoods, which a denoiser does not give.
                'downstream_eval_suite': self.downstream_eval_suite,
            }
            rates = self.block_diffusion_rates
            if rates is not None and not (len(rates) == 2 and 0 <= rates[0] <= rates[1] <= 1 and rates[1] > 0):
                raise ValueError(f'block_diffusion_rates must be two numbers 0 <= low <= high <= 1, got {rates}')
            given = [name for name, value in others.items() if value is not None]
            if given:
                raise ValueError(f'block_diffusion_size is not run with {", ".join(given)}')
        if self.next_chunk_loss_weight is not None and self.next_chunk_loss_weight <= 0:
            raise ValueError(f'next_chunk_loss_weight must be positive, got {self.next_chunk_loss_weight}')
        if self.next_chunk_size < 1:
            raise ValueError(f'next_chunk_size must be at least 1, got {self.next_chunk_size}')
        if self.input_mask_rate is not None and not 0 < self.input_mask_rate < 1:
            raise ValueError(f'input_mask_rate must lie between 0 and 1, got {self.input_mask_rate}')
        if self.max_train_hours is not None and self.max_train_hours <= 0:
            raise ValueError(f'max_train_hours must be positive, got {self.max_train_hours}')
        for name in ('weight_snapshot_fractions', 'kept_checkpoint_fractions'):
            if any(not 0 < f < 1 for f in getattr(self, name) or ()):
                raise ValueError(f'{name} must lie between 0 and 1, got {getattr(self, name)}')
        if self.checkpoint_hours is not None:
            if self.max_train_hours is None:
                raise ValueError('checkpoint_hours saves checkpoints to resume from, which needs max_train_hours')
            if self.checkpoint_hours <= 0:
                raise ValueError(f'checkpoint_hours must be positive, got {self.checkpoint_hours}')
        if self.downstream_eval_batch_size is not None:
            if self.downstream_eval_suite is None:
                raise ValueError('downstream_eval_batch_size applies only with downstream_eval_suite')
            if self.downstream_eval_batch_size < 1:
                raise ValueError('downstream_eval_batch_size must be at least 1')
        if self.downstream_eval_steps is not None:
            if self.downstream_eval_suite is None:
                raise ValueError('downstream_eval_steps applies only with downstream_eval_suite')
            if self.downstream_eval_steps < 1:
                raise ValueError(f'downstream_eval_steps must be at least 1, got {self.downstream_eval_steps}')
        if self.downstream_eval_first_step is not None:
            if self.downstream_eval_suite is None or self.downstream_eval_steps is not None:
                raise ValueError(
                    'downstream_eval_first_step applies with downstream_eval_suite, without downstream_eval_steps'
                )
            if self.downstream_eval_first_step < 1:
                raise ValueError(
                    f'downstream_eval_first_step must be at least 1, got {self.downstream_eval_first_step}'
                )
        if self.downstream_eval_suite in ('p1', 'p1_fewshot') and self.world_size > 1 and self.ddp_timeout <= 1800:
            raise ValueError(
                f'downstream_eval_suite={self.downstream_eval_suite!r} scores full benchmarks on rank 0 while other '
                f'DDP ranks wait at ddp_timeout={self.ddp_timeout}s; use training or training_wide during training, '
                'or raise ddp_timeout'
            )
        if self.encoder_probe_steps is not None and self.encoder_probe_steps < 1:
            raise ValueError(f'encoder_probe_steps must be at least 1, got {self.encoder_probe_steps}')
        if self.custom_lr_scheduler is None:
            return
        if self.custom_lr_scheduler not in CUSTOM_SCHEDULERS:
            raise ValueError(
                f'unknown custom_lr_scheduler {self.custom_lr_scheduler!r}, choose from {sorted(CUSTOM_SCHEDULERS)}'
            )
        if self.lr_scheduler_type != SchedulerType(StaticLMTrainingArguments.lr_scheduler_type):
            raise ValueError(
                f'custom_lr_scheduler={self.custom_lr_scheduler!r} replaces lr_scheduler_type, '
                f'but lr_scheduler_type is also set to {SchedulerType(self.lr_scheduler_type).value!r}'
            )
        if self.lr_scheduler_kwargs:
            raise ValueError(
                f'custom_lr_scheduler={self.custom_lr_scheduler!r} takes no lr_scheduler_kwargs, '
                f'got {self.lr_scheduler_kwargs!r}'
            )

    def tensor_parallel_size(self) -> int:
        """`tensor_parallel.autotp_size`, after `check_autotp_config`: the AutoTP ranks span all processes and read
        one batch. `parallelism_config.tp_size` is refused: the research entry point does not split models that way."""
        if self.parallelism_config is not None and self.parallelism_config.tp_size != 1:
            # Only staticlms train splits a model with parallelism_config.
            raise ValueError(
                'parallelism_config.tp_size is for staticlms train; the research runs use DeepSpeed AutoTP'
            )
        deepspeed_config = load_deepspeed_config(self.deepspeed)
        if deepspeed_config is not None:
            check_autotp_config(deepspeed_config)
        return autotp_size(deepspeed_config)
