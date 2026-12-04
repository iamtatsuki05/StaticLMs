import hashlib
import itertools
import json
import logging
import math
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import transformers.trainer
from accelerate import Accelerator
from huggingface_hub import CommitInfo, HfApi
from huggingface_hub.errors import RemoteEntryNotFoundError
from torch import nn
from transformers import (
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    SchedulerType,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.modelcard import extract_hyperparameters_from_trainer
from transformers.trainer import TRAINER_STATE_NAME, TRAINING_ARGS_NAME
from transformers.trainer_utils import EvalLoopOutput, get_last_checkpoint

from staticlm.data_collator import mask_tokens, unmasked_collator
from staticlm.model_card import MARKER, write_model_card
from staticlm.models.static_lm.modeling_static_lm import (
    FULL_BLOCK_SDPA,
    StaticLMForCausalLM,
    StaticLMForMaskedLM,
    StaticLMModel,
    StaticLMPreTrainedModel,
)
from staticlm.optimization import (
    MUON,
    ChainedOptimizer,
    build_muon_optimizer,
    parameter_components,
    scale_component_rates,
)
from staticlm.sources import SourceStream
from staticlm.training_args import StaticLMTrainingArguments, wsd_kwargs

RESULT_KEYS = ('train_loss', 'eval_loss', 'eval_perplexity', 'num_input_tokens_seen')
"""The logged values a model card lists, each the last one logged."""

logger = logging.getLogger(__name__)

NOT_PUSHED = ('runs/*', 'wandb/*', '.wandb/*', TRAINING_ARGS_NAME)
"""What the Trainer's pushes leave out besides transformers' `checkpoint-*` and `_*`, in `output_dir` and in an
uploaded checkpoint: TensorBoard's default log directory, whose names hold the host name; W&B's directory (`.wandb`
with `WANDB_USE_DOT_WANDB`), there when `WANDB_DIR` or the working directory is `output_dir`, with W&B's logs and run
files; and the pickled training
arguments, which hold `output_dir` as given and `hub_token` when it is set. All stay on disk."""


class _FilteringHfApi:
    """The Trainer's `HfApi`, whose `upload_folder` also leaves out `NOT_PUSHED`, and `README.md` of `output_dir` when
    `keeps_hub_card` says so. The other calls go to the `HfApi` itself, whose one upload thread keeps the pushes of a
    run in order."""

    def __init__(self, api: HfApi, keeps_hub_card: Callable[[str, str | None], bool]) -> None:
        self._api = api
        self._keeps_hub_card = keeps_hub_card

    def __getattr__(self, name: str) -> Any:
        return getattr(self._api, name)

    def upload_folder(self, *, ignore_patterns: list[str] | None = None, **kwargs: Any) -> Any:
        ignore = [*(ignore_patterns or []), *NOT_PUSHED]
        # Only the upload of output_dir (no path_in_repo) can hold the card, and before the end of training
        # output_dir has none to upload; an uploaded checkpoint has none either.
        has_card = kwargs.get('path_in_repo') is None and (Path(kwargs['folder_path']) / 'README.md').exists()
        if has_card and self._keeps_hub_card(kwargs['repo_id'], kwargs.get('token')):
            ignore.append('README.md')
        return self._api.upload_folder(ignore_patterns=ignore, **kwargs)


_PUSH_LOCK = threading.RLock()
"""Held through a push, so that pushes from threads of one process do not restore each other's `hf_api`."""


@contextmanager
def _leaving_out_unpushed(keeps_hub_card: Callable[[str, str | None], bool]) -> Iterator[None]:
    # Trainer.push_to_hub and Trainer._push_from_checkpoint fix their ignore patterns and upload through this
    # module-level function; replacing it during the call is the one place that reaches all three uploads.
    with _PUSH_LOCK:
        hf_api = transformers.trainer.hf_api
        transformers.trainer.hf_api = lambda: cast(HfApi, _FilteringHfApi(hf_api(), keeps_hub_card))
        try:
            yield
        finally:
            transformers.trainer.hf_api = hf_api


def input_tokens(inputs: Mapping[str, Any]) -> torch.Tensor | int:
    """Input tokens of one batch that are not padding, without reading the batch's values on the host.

    The padding is what `attention_mask` leaves out, or in packed rows the tokens of document -1. A batch without
    either, such as blocks of one length, is all tokens.
    """
    if 'attention_mask' in inputs:
        return inputs['attention_mask'].sum(dtype=torch.long)
    if 'document_ids' in inputs:
        return (inputs['document_ids'] >= 0).sum()
    return inputs['input_ids'].numel()


class InputTokenCounter(TrainerCallback):
    """Add up the input tokens of every batch on the device, and move them to `state.num_input_tokens_seen` only
    when `read`.

    The Trainer's own count (`include_num_input_tokens_seen`) calls `.item()` after every micro-batch, which makes the
    CPU wait for the GPU. The tokens of a step count once its optimizer step ran, so that a checkpoint saved within a
    step (`enable_jit_checkpoint`) leaves them to the step that the resume runs again.
    """

    def __init__(self) -> None:
        self._step: torch.Tensor | None = None
        self._done: torch.Tensor | None = None

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        # auto_find_batch_size starts training again from the saved state after an out-of-memory step.
        self._step = self._done = None

    def add(self, inputs: Mapping[str, Any]) -> None:
        if self._step is None or self._done is None:
            self._step = torch.zeros((), dtype=torch.long, device=inputs['input_ids'].device)
            self._done = torch.zeros_like(self._step)
        self._step += input_tokens(inputs)

    def on_optimizer_step(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        if self._step is not None and self._done is not None:
            self._done += self._step
            self._step.zero_()

    def read(self, state: TrainerState, accelerator: Accelerator, readers_per_batch: int) -> None:
        """Add the tokens of the steps since the last read, summed over all processes, to
        `state.num_input_tokens_seen`.

        Every process must call it at the same points, since it all-reduces.

        Args:
            readers_per_batch: The tensor, context and sequence parallel sizes multiplied, by which transformers
                divides its count of the items in a batch.
        """
        if self._done is None:
            return
        state.num_input_tokens_seen += accelerator.reduce(self._done, reduction='sum').item() // readers_per_batch
        self._done.zero_()


MASKS_BY_STEP = 'masks_by_step'
"""The file in each checkpoint that marks it as written by a trainer that draws the masks of training from
`StaticLMTrainer.mask_generator`, seeded by the step: a resume tells by it a checkpoint of older code, whose run drew
them from generators the checkpoint does not hold."""


def reseed(generator: torch.Generator, *key: int) -> torch.Generator:
    """Seed `generator` from the integers of `key`, mixed so that nearby keys give unrelated sequences."""
    return generator.manual_seed(int(np.random.SeedSequence(key).generate_state(1, np.uint64)[0]))


def attention_record(model: nn.Module) -> dict[str, str | bool | None]:
    """The attention a training run takes: the attention implementation by the name a user selects it with (`eager`,
    `sdpa`, ...), and whether a batch of full blocks reaches it without a mask, which lets SDPA take its flash kernel
    on a GPU (StaticLM's `sdpa` path since `staticlm_sdpa`).

    Both are `None` unless the model is a `StaticLMModel` (or holds one as `model`) over a transformers Transformer
    whose attention goes through transformers' attention functions. A body of another library, such as the research
    bodies that call SDPA themselves or recur, sets its config's implementation without running it.
    """
    body = getattr(model, 'model', model)
    if not isinstance(body, StaticLMModel) or not _uses_attention_functions(body.text_model):
        return {'attn_implementation': None, 'full_blocks_without_mask': None}
    implementation = body.text_model.config._attn_implementation
    # The name a user chooses: StaticLM's full-block SDPA is what `sdpa` selects. FlashAttention 2 through the
    # flash-attn package takes no mask for a batch without padding either.
    return {
        'attn_implementation': 'sdpa' if implementation == FULL_BLOCK_SDPA else implementation,
        'full_blocks_without_mask': implementation in (FULL_BLOCK_SDPA, 'flash_attention_2'),
    }


def _uses_attention_functions(text_model: nn.Module) -> bool:
    # The transformers class the Transformer is or derives from (a research body may subclass one, as the position
    # variants of Llama and LFM2 do), judged by transformers' own reading of its module.
    for cls in type(text_model).__mro__:
        if cls.__module__.startswith('transformers.models.') and issubclass(cls, PreTrainedModel):
            return bool(cls._can_set_attn_implementation())
    return False


class AttentionRecord(TrainerCallback):
    """Write `attention_record` of the model to the log and, when a W&B run is active, to its config as
    `staticlm_attention`, at the start of training."""

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        if model is None or not state.is_world_process_zero:
            return
        record = attention_record(model)
        logger.info(f'attention: {record}')
        # The Trainer's W&B callback has started the run by now; without one, wandb is not even imported.
        wandb = sys.modules.get('wandb')
        if wandb is not None and getattr(wandb, 'run', None) is not None:
            wandb.run.config.update({'staticlm_attention': record}, allow_val_change=True)


class StepTimer(TrainerCallback):
    """Wall time spent in training steps since the last `take`, leaving out evaluation and checkpoint saving.

    Each step is timed from the end of the previous step (or the end of the evaluation or save that followed it),
    so data loading counts and evaluation does not. The clock starts at the first step of a launch, not at train
    begin, so start-up and, on a resume, skipping the blocks read before the checkpoint do not count.
    """

    def __init__(self) -> None:
        self._last: float | None = None
        self._seconds = 0.0
        self._steps = 0
        self._tokens = 0
        self._data_seconds = 0.0

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        self._last = None
        self._seconds, self._steps, self._tokens = 0.0, 0, state.num_input_tokens_seen
        self._data_seconds = 0.0

    def on_step_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        if self._last is None:
            self._last = time.perf_counter()

    def on_evaluate(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        self._restart()

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any) -> None:
        self._restart()

    def _restart(self) -> None:
        # Before the first step (eval_on_start) the clock must stay off: a resume replays data after this.
        if self._last is not None:
            self._last = time.perf_counter()

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        now = time.perf_counter()
        assert self._last is not None  # set by on_step_begin
        self._seconds += now - self._last
        self._steps += 1
        self._last = now

    def add_data_wait(self, seconds: float) -> None:
        """Count `seconds` that the training loop waited for a batch; only waits inside timed steps count."""
        if self._last is not None:
            self._data_seconds += seconds

    def take(self, state: TrainerState) -> tuple[float, int, int, float]:
        """Return `(seconds, steps, input tokens, seconds waiting for batches)` since the previous call and start a
        new interval."""
        interval = (self._seconds, self._steps, state.num_input_tokens_seen - self._tokens, self._data_seconds)
        self._seconds, self._steps, self._tokens = 0.0, 0, state.num_input_tokens_seen
        self._data_seconds = 0.0
        return interval


def _norms(prefix: str, values: list[torch.Tensor]) -> dict[str, float]:
    values = [v.detach().float() for v in values if v.numel()]
    if not values:
        return {}
    return {
        f'{prefix}_l2': torch.stack([v.square().sum() for v in values]).sum().sqrt().item(),
        f'{prefix}_l1': torch.stack([v.abs().sum() for v in values]).sum().item(),
        f'{prefix}_abs_max': torch.stack([v.abs().max() for v in values]).max().item(),
    }


def optimizer_state_metrics(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    """L2 norm, L1 norm and largest absolute entry of the optimizer's state and of the weights it updates.

    Returns:
        For parameters with Adam state (`exp_avg`, `exp_avg_sq`):
        `optimizer/{variance,variance_sqrt,momentum,weight}_{l2,l1,abs_max}`, the values llm-jp Megatron-LM logs.
        For parameters with a Muon momentum buffer: `optimizer/muon_{momentum,weight}_{l2,l1,abs_max}`. Parameters
        without state (before the first step, or under another optimizer) are left out.
    """
    # accelerate's wrapper hides the members of a ChainedOptimizer.
    optimizer = getattr(optimizer, 'optimizer', optimizer)
    members = optimizer.optimizers.values() if isinstance(optimizer, ChainedOptimizer) else [optimizer]
    names = ('variance', 'variance_sqrt', 'momentum', 'weight', 'muon_momentum', 'muon_weight')
    tensors: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    for member in members:
        for group in member.param_groups:
            for param in group['params']:
                state = member.state.get(param, {})
                if 'exp_avg' in state and 'exp_avg_sq' in state:
                    tensors['variance'].append(state['exp_avg_sq'])
                    tensors['variance_sqrt'].append(state['exp_avg_sq'].detach().float().sqrt())
                    tensors['momentum'].append(state['exp_avg'])
                    tensors['weight'].append(param)
                elif isinstance(member, torch.optim.Muon) and 'momentum_buffer' in state:
                    tensors['muon_momentum'].append(state['momentum_buffer'])
                    tensors['muon_weight'].append(param)
    metrics = {}
    for name, values in tensors.items():
        metrics.update(_norms(f'optimizer/{name}', values))
    return metrics


def blocks_per_step(args: TrainingArguments) -> int:
    """Blocks a `SourceStream` gives per optimizer step: every process reads blocks of its own (the stream refuses
    tensor, context and sequence parallelism, whose processes would share them)."""
    return args.train_batch_size * args.gradient_accumulation_steps * args.world_size


def perplexity(loss: float) -> float:
    try:
        return math.exp(loss)
    except OverflowError:
        return math.inf


class StaticLMTrainer(Trainer):
    """`Trainer` with StaticLM's optimizer options and extra logged metrics.

    The extra metrics are added in `log`, before `Trainer.log` copies the values into `state.log_history` and hands
    them to the `report_to` integrations, so every destination gets the same names. Every log also gets
    `num_input_tokens_seen`, counted by `InputTokenCounter` unless `include_num_input_tokens_seen` turns on the
    Trainer's own count. `log` raises once a logged training loss (`loss` or `train_loss`) is NaN or infinite.

    Every push to the Hub, at the end (`push_to_hub`) and during training (`hub_strategy`), leaves out `NOT_PUSHED`,
    and `README.md` when the repository holds a card StaticLM did not write (`keeps_hub_card`).

    A run resumed from a checkpoint trains as the unbroken run does, also where training draws random numbers. The
    global generators come back from the checkpoint, on `train_sources` too. The masks of a masked language model are
    drawn here and not by its collator (`unmasked_collator`, `mask_tokens`), from `mask_generator`, which is seeded
    anew for every micro-batch from the seed, the step, the micro-batch and the data-parallel rank, so that it holds
    no state a checkpoint would have to keep. A subclass that draws other masks in training takes them from
    `mask_generator` too, seeded anew in `training_step`, and says so in `masks_by_step`.

    Args:
        card_datasets (`list[str]`, *optional*):
            Hub ids of the training datasets, which the model card (`create_model_card`) lists.

    The other arguments are those of `transformers.Trainer`.

    Raises:
        ValueError: `args` is not a `StaticLMTrainingArguments`. Without `args` the trainer makes one with the
            defaults. `learning_rate_multipliers` names a component the model lacks (`parameter_components`), or
            is set together with `optimizers` or `optimizer_cls_and_kwargs`.
    """

    args: StaticLMTrainingArguments

    def __init__(
        self,
        model: PreTrainedModel | nn.Module | None = None,
        args: TrainingArguments | None = None,
        *rest: Any,
        card_datasets: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        if args is None:
            args = StaticLMTrainingArguments()
        elif not isinstance(args, StaticLMTrainingArguments):
            raise ValueError(
                f'StaticLMTrainer needs a StaticLMTrainingArguments, got a {type(args).__name__}; make the arguments '
                'with StaticLMTrainingArguments, which takes every TrainingArguments argument'
            )
        stream = kwargs.get('train_dataset', rest[1] if len(rest) > 1 else None)
        if isinstance(stream, SourceStream):
            # Before the Trainer, which needs max_steps for a dataset without a length.
            self._fit_steps_to_stream(stream, args)
        super().__init__(model, args, *rest, **kwargs)
        self.card_datasets = card_datasets
        self._unmasked: tuple[Callable[..., Any], DataCollatorForLanguageModeling] | None = None
        self.mask_generator = torch.Generator(device=self.args.device)
        self._micro_batch_step, self._micro_batch = -1, 0
        self._rng_state_after_first_batches: str | None = None
        self.token_counter = InputTokenCounter()
        self.add_callback(self.token_counter)
        self.step_timer = StepTimer()
        self.add_callback(self.step_timer)
        self.add_callback(AttentionRecord())
        self._hub_card_kept_logged = False
        self._multiplier_by_parameter: dict[int, float] = {}
        multipliers = self.args.learning_rate_multipliers
        assert not isinstance(multipliers, str)  # read into a dict by StaticLMTrainingArguments
        if multipliers and (self.optimizer is not None or self.optimizer_cls_and_kwargs is not None):
            raise ValueError(
                'learning_rate_multipliers splits the optimizer StaticLMTrainer builds; it cannot apply to one given '
                'through optimizers or optimizer_cls_and_kwargs'
            )
        if multipliers and self.model is not None:
            # Before any data is read, rather than when training builds the optimizer.
            parameter_components(self.model, multipliers)

    def train(self, *args: Any, **kwargs: Any) -> Any:
        """`Trainer.train`, after checking that every process holds the same static tables and recording the
        tokenizer's pad token in the model's configs.

        The tokenizer (`processing_class`) is saved with the model, so its `pad_token_id` goes where `generate` and
        the Trainer read it, `config.get_text_config()` and `generation_config`, when they state none: a model from
        `from_model2vec` starts without one, and the Trainer would otherwise fill it in with a warning.

        Raises:
            ValueError: A static table differs between the processes of a distributed run.
        """
        self._check_static_tables_match()
        self._record_pad_token()
        # Here, not in __init__: the collator may have been replaced since.
        self._unmasked = unmasked_collator(self.data_collator)
        resume = kwargs.get('resume_from_checkpoint', args[0] if args else None)
        if resume is True:
            assert self.args.output_dir is not None
            resume = get_last_checkpoint(self.args.output_dir)
        state = None
        if isinstance(resume, str) and (Path(resume) / TRAINER_STATE_NAME).is_file():
            state = json.loads((Path(resume) / TRAINER_STATE_NAME).read_text())
            if self.masks_by_step() and not (Path(resume) / MASKS_BY_STEP).exists():
                raise ValueError(
                    f'{resume} was written by an older staticlm, which drew the masks of training from generators '
                    'that its checkpoints do not hold: resumed, this run would draw other masks than it would have '
                    'drawn unbroken. Finish it with the code it started with, or train it again from the start'
                )
        if isinstance(self.train_dataset, SourceStream):
            self._place_stream(self.train_dataset, 0 if state is None else state['global_step'])
            # Where nothing is skipped, the Trainer restores the global generators before the loader's iterator
            # draws its seed from them; where it skips data, after the first batches, which is where they must be.
            self._rng_state_after_first_batches = None if state is None else str(resume)
        return super().train(*args, **kwargs)

    def masks_by_step(self) -> bool:
        """Whether training draws masks from `mask_generator`: those of a masked language model's collator, or a
        subclass's."""
        return self._unmasked is not None

    @staticmethod
    def _fit_steps_to_stream(stream: SourceStream, args: TrainingArguments) -> None:
        # A stream has no length to count the steps from: they follow from its blocks, or must not outrun them.
        per_step = blocks_per_step(args)
        if args.max_steps <= 0:
            if stream.total_blocks is None:
                raise ValueError('training on train_sources needs max_train_samples or max_steps')
            args.max_steps = stream.total_blocks // per_step
            logger.info(f'{stream.total_blocks} blocks of the sources: max_steps {args.max_steps} of {per_step}')
        if stream.total_blocks is not None and args.max_steps * per_step > stream.total_blocks:
            raise ValueError(
                f'max_steps {args.max_steps} of {per_step} blocks need {args.max_steps * per_step} blocks, '
                f'but max_train_samples gives {stream.total_blocks}'
            )

    def _place_stream(self, stream: SourceStream, step: int) -> None:
        """Start `stream` at the first block after `step`, the step of the checkpoint a resume loads, and keep the
        Trainer from reading the blocks before it again (`ignore_data_skip`), which for a stream would tokenize them
        all."""
        stream.start_block = step * blocks_per_step(self.args)
        self.args.ignore_data_skip = True
        logger.info(f'the sources start at block {stream.start_block} (step {step})')

    def _record_pad_token(self) -> None:
        tokenizer, model = self.processing_class, self.model
        if not isinstance(tokenizer, PreTrainedTokenizerBase) or not isinstance(model, PreTrainedModel):
            return
        if tokenizer.pad_token_id is None:
            return
        # A model that cannot generate has no generation_config.
        for config in (model.config.get_text_config(), getattr(model, 'generation_config', None)):
            if config is not None and getattr(config, 'pad_token_id', None) is None:
                config.pad_token_id = tokenizer.pad_token_id

    def create_model_card(
        self,
        language: str | None = None,
        license: str | None = None,
        tags: str | list[str] | None = None,
        model_name: str | None = None,
        finetuned_from: str | None = None,
        tasks: str | list[str] | None = None,
        dataset_tags: str | list[str] | None = None,
        dataset: str | list[str] | None = None,
        dataset_args: str | list[str] | None = None,
    ) -> None:
        """Write the card of a StaticLM model, `README.md` in `output_dir`, with the training arguments and results.

        It replaces the card of `Trainer.create_model_card`, which names transformers as the library
        (`staticlm.model_card.write_model_card`), and keeps a `README.md` that StaticLM did not write.
        `Trainer.push_to_hub` calls it before uploading `output_dir`, so every call writes the same card: the usage
        examples name `hub_model_id`, and the datasets are `card_datasets` unless `dataset` is given. `model_name`
        is not used. A model of another type, such as a research model, gets the Trainer's card.

        Args:
            dataset (`str` or `list[str]`, *optional*):
                Hub ids of the training datasets, for the card's metadata, in place of `card_datasets`.

        Raises:
            ValueError: `finetuned_from`, `tasks`, `dataset_tags` or `dataset_args` is given for a StaticLM model,
                whose card takes the base model and the task from the model.
        """
        model = self.accelerator.unwrap_model(self.model)
        if not isinstance(model, StaticLMPreTrainedModel):
            super().create_model_card(
                language, license, tags, model_name, finetuned_from, tasks, dataset_tags, dataset, dataset_args
            )
            return
        derived = {
            'finetuned_from': finetuned_from,
            'tasks': tasks,
            'dataset_tags': dataset_tags,
            'dataset_args': dataset_args,
        }
        if given := sorted(name for name, value in derived.items() if value is not None):
            raise ValueError(
                f'the card of a StaticLM model takes the base model and the task from the model, not {given}'
            )
        if not self.is_world_process_zero():
            return
        assert self.args.output_dir is not None  # TrainingArguments fills in a default
        hyperparameters = extract_hyperparameters_from_trainer(self) | {'weight_decay': self.args.weight_decay}
        if self.args.bf16:
            hyperparameters['bf16'] = True
        if self.args.lr_scheduler_kwargs:
            hyperparameters['lr_scheduler_kwargs'] = self.args.lr_scheduler_kwargs
        if self.args.use_muon:
            hyperparameters |= {'use_muon': True, 'muon_learning_rate': self.args.muon_learning_rate}
        if self.args.learning_rate_multipliers:
            hyperparameters['learning_rate_multipliers'] = self.args.learning_rate_multipliers
        # With load_best_model_at_end the saved weights are the best step's, so the evaluation is that step's.
        best = self.state.best_global_step if self.args.load_best_model_at_end else None
        results: dict[str, tuple[float, int]] = {}
        for log in self.state.log_history:
            for key in RESULT_KEYS:
                if key in log and (best is None or not key.startswith('eval_') or log['step'] == best):
                    results[key] = (log[key], int(log['step']))
        write_model_card(
            model,
            self.args.output_dir,
            # The repository the Trainer pushes to: init_hf_repo resolves its namespace, also without hub_model_id.
            model_id=self.hub_model_id or self.args.hub_model_id,
            language=language,
            license=license,
            tags=[tags] if isinstance(tags, str) else tags,
            datasets=self.card_datasets if dataset is None else [dataset] if isinstance(dataset, str) else dataset,
            hyperparameters=hyperparameters,
            results=results,
            best_step=best,
        )

    def push_to_hub(self, *args: Any, **kwargs: Any) -> CommitInfo:
        """`Trainer.push_to_hub`, which leaves `NOT_PUSHED` out of the upload as well, and `README.md` when the
        repository holds a card StaticLM did not write (`keeps_hub_card`)."""
        with _leaving_out_unpushed(self.keeps_hub_card):
            return super().push_to_hub(*args, **kwargs)

    def _push_from_checkpoint(self, checkpoint_folder: str) -> None:
        with _leaving_out_unpushed(self.keeps_hub_card):
            super()._push_from_checkpoint(checkpoint_folder)

    def keeps_hub_card(self, repo_id: str, token: str | None) -> bool:
        """Whether a push leaves `README.md` of `output_dir` out, so as to keep the card of the Hub repository.

        It does when the repository's card on its default branch was not written by StaticLM (it has no `MARKER`),
        and also when the card cannot be read, as without a network: that push then goes on without the card. A
        repository without a card, or with a card StaticLM wrote, gets the card of this run. Every push that would
        upload a card reads the card again, so a card written into the repository during training is kept.

        Args:
            repo_id (`str`):
                The repository the push uploads to.
            token (`str`, *optional*):
                The token of the push.

        Returns:
            `bool`: `True` to leave `README.md` out of the push.
        """
        try:
            # A cache of its own: hf_hub_download falls back to a cached copy, perhaps an old card, when the Hub
            # cannot be reached.
            with tempfile.TemporaryDirectory() as cache:
                path = HfApi().hf_hub_download(repo_id, 'README.md', cache_dir=cache, token=token)
                card = Path(path).read_bytes()
        except RemoteEntryNotFoundError:
            return False
        # Any failure, of the Hub, the connection or the download: keeping the card is the safe side, and a check
        # must not stop training.
        except Exception as error:  # noqa: BLE001
            logger.warning(f'left README.md out of this push to {repo_id}: its card could not be read ({error!r})')
            return True
        if MARKER.encode() in card:
            return False
        if not self._hub_card_kept_logged:
            self._hub_card_kept_logged = True
            output_dir = self.args.output_dir
            logger.warning(
                f'the card of {repo_id} was not written by StaticLM, so the pushes of this run leave README.md out; '
                f'the card of this run is {output_dir}/README.md'
            )
        return True

    def _check_static_tables_match(self) -> None:
        # DDP and DeepSpeed broadcast no buffer, the static tables included, so each process trains with the tables
        # it loaded: a static model cached at another revision on one node would train with other rows unnoticed.
        if not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1:
            return
        assert self.model is not None
        digests = {
            name: hashlib.sha256(table.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
            for name, table in self.model.named_buffers()
            if name.endswith('static_table')
        }
        gathered: list[dict[str, str] | None] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(gathered, digests)
        differ = sorted(
            name for name in digests if any(other and other.get(name) != digests[name] for other in gathered)
        )
        if differ:
            raise ValueError(
                f'the static tables {differ} differ between the processes; load the same static model, at one '
                'revision (static_model_revision), in every process'
            )

    def get_batch_samples(
        self, epoch_iterator: Iterator[Any], num_batches: int, device: torch.device
    ) -> tuple[list[Any], torch.Tensor | int | None]:
        # Only the waits for the iterator count: the count of items that follows queues work on the device.
        def timed() -> Iterator[Any]:
            for micro in itertools.count():
                start = time.perf_counter()
                try:
                    batch = next(epoch_iterator)
                except StopIteration:
                    return
                finally:
                    self.step_timer.add_data_wait(time.perf_counter() - start)
                if self._unmasked is not None:
                    # Before the count of the labels that the Trainer takes next.
                    batch = mask_tokens(batch, self._unmasked[1], self._reseed_masks(micro, 0))
                yield batch

        batches = super().get_batch_samples(timed(), num_batches, device)
        if self._rng_state_after_first_batches is not None:
            self._load_rng_state(self._rng_state_after_first_batches)
            self._rng_state_after_first_batches = None
        return batches

    def _reseed_masks(self, micro: int, use: int) -> torch.Generator:
        # The data-parallel rank, not the process: the processes of a tensor- or context-parallel group read one
        # batch and must draw alike, and their ranks are the innermost of the mesh. `use` keeps the collator's masks
        # (0) apart from a subclass's (1), drawn from the same micro-batch.
        rank = self.args.process_index // self._readers_per_batch()
        return reseed(self.mask_generator, self.args.seed, self.state.global_step, micro, rank, use)

    def get_train_dataloader(self) -> Any:
        if self._unmasked is None:
            return super().get_train_dataloader()
        # The Trainer builds the loader from self.data_collator; evaluation keeps the masking collator.
        collator, self.data_collator = self.data_collator, self._unmasked[0]
        try:
            return super().get_train_dataloader()
        finally:
            self.data_collator = collator

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> Any:
        # Only the loss is read here, while accelerate converts every tensor the forward returns to float32 under
        # mixed precision: the (B, T, V) logits took a third of a step at 128 x 2,048 tokens. Kept where something
        # reads them: the outputs asked for, label smoothing, a custom loss.
        reads_logits = return_outputs or self.label_smoother is not None or self.compute_loss_func is not None
        if not reads_logits and isinstance(self.model, (StaticLMForCausalLM, StaticLMForMaskedLM)):
            inputs = {**inputs, 'return_logits': False}
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

    def training_step(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        if self.args.include_num_input_tokens_seen == 'no':
            self.token_counter.add(inputs)
        step = self.state.global_step
        self._micro_batch = self._micro_batch + 1 if step == self._micro_batch_step else 0
        self._micro_batch_step = step
        self._reseed_masks(self._micro_batch, 1)
        return super().training_step(model, inputs, num_items_in_batch)

    def _save_checkpoint(self, model: nn.Module, trial: Any) -> None:
        # trainer_state.json, saved with the checkpoint, holds the count a resume continues from.
        self._read_token_count()
        if self.args.should_save:
            # Before the save, which pushes the checkpoint to the Hub and rotates older ones: a checkpoint is never
            # without the mark, even one cut off by a kill or uploaded in the background.
            checkpoint = Path(self._get_output_dir(trial)) / f'checkpoint-{self.state.global_step}'
            checkpoint.mkdir(parents=True, exist_ok=True)
            (checkpoint / MASKS_BY_STEP).write_text('')
        super()._save_checkpoint(model, trial)

    def evaluation_loop(self, *args: Any, **kwargs: Any) -> EvalLoopOutput:
        if self.get_tp_size() > 1:
            # The processes of a tensor-parallel group score the same blocks, so each holds every loss already;
            # gathering them would count each block once per process.
            self.gather_function = self._within_group
        return super().evaluation_loop(*args, **kwargs)

    def _within_group(self, tensor: torch.Tensor) -> torch.Tensor:
        """`gather_for_metrics` of one process: the last batch cut to the blocks it holds."""
        state = self.accelerator.gradient_state
        return tensor[: state.remainder] if state.end_of_dataloader and state.remainder > 0 else tensor

    def _read_token_count(self) -> None:
        self.token_counter.read(self.state, self.accelerator, self._readers_per_batch())

    def _readers_per_batch(self) -> int:
        """Processes that read one batch together: the tensor-, context- and sequence-parallel ranks of one
        data-parallel group."""
        return self.get_tp_size() * self.get_cp_size() * self.get_sp_size()

    def create_scheduler(
        self, num_training_steps: int, optimizer: torch.optim.Optimizer | None = None
    ) -> torch.optim.lr_scheduler.LRScheduler:
        if self.lr_scheduler is None and self.args.lr_scheduler_type == SchedulerType.WARMUP_STABLE_DECAY:
            # Resolved here, where the steps are known; the model card then records the decay in steps.
            given = self.args.lr_scheduler_kwargs
            self.args.lr_scheduler_kwargs = wsd_kwargs(given if isinstance(given, dict) else {}, num_training_steps)
        return super().create_scheduler(num_training_steps, optimizer)

    def create_optimizer(self, model: PreTrainedModel | None = None) -> torch.optim.Optimizer:
        if self.optimizer is not None:
            return super().create_optimizer(model)
        opt_model = self.model if model is None else model
        assert opt_model is not None
        if self.args.use_muon:
            other_cls, other_kwargs = self.get_optimizer_cls_and_kwargs(self.args)
            self.optimizer = build_muon_optimizer(
                opt_model,
                other_cls,
                other_kwargs,
                self.get_decay_parameter_names(opt_model),
                self.args.weight_decay,
                self.args.muon_learning_rate,
                self.args.muon_momentum,
            )
        else:
            super().create_optimizer(model)
        assert self.optimizer is not None
        multipliers = self.args.learning_rate_multipliers
        assert not isinstance(multipliers, str)  # read into a dict by StaticLMTrainingArguments
        if multipliers:
            scale_component_rates(self.optimizer, opt_model, multipliers)
            names = {id(p): name for name, p in opt_model.named_parameters()}
            components = parameter_components(opt_model, multipliers)
            self._multiplier_by_parameter = {
                id(p): multipliers.get(components[names[id(p)]] or '', 1.0)
                for group in self.optimizer.param_groups
                for p in group['params']
            }
        return self.optimizer

    def _rate_multiplier(self, group: dict[str, Any]) -> float:
        """The `learning_rate_multipliers` factor of an optimizer group, the same for all its parameters (1 for
        none). Groups are told apart by their parameters, which a resume keeps, not by a key of the group, which
        loading a checkpoint's state replaces."""
        return self._multiplier_by_parameter.get(id(group['params'][0]), 1.0)

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        self._read_token_count()
        logs['num_input_tokens_seen'] = self.state.num_input_tokens_seen
        if 'loss' in logs:
            logs.update(self.training_metrics(logs['loss']))
            if isinstance(self.train_dataset, SourceStream):
                read = self.state.global_step * blocks_per_step(self.args)
                for name, blocks in self.train_dataset.blocks_by_source(read).items():
                    logs[f'source_tokens/{name}'] = blocks * self.train_dataset.block_size
                if self.train_dataset.exclude_ids:
                    for name, documents in self.train_dataset.excluded_documents().items():
                        logs[f'source_excluded/{name}'] = documents
        if 'learning_rate' in logs and self.optimizer is not None:
            # The Trainer reports the first group's rate for the step it just took, which may be a scaled one.
            first = self.optimizer.param_groups[0]
            logs['learning_rate'] /= self._rate_multiplier(first)
            if self.args.use_muon:
                # One schedule factor scales every group, so Muon's rate for that step follows from the two peaks.
                chained = getattr(self.optimizer, 'optimizer', self.optimizer)
                assert isinstance(chained, ChainedOptimizer)
                muon = chained.optimizers[MUON].param_groups[0]
                # reduce_lr_on_plateau keeps no initial_lr; the metric is then left out.
                if first.get('initial_lr') and 'initial_lr' in muon:
                    peaks = (muon['initial_lr'] / self._rate_multiplier(muon)) / (
                        first['initial_lr'] / self._rate_multiplier(first)
                    )
                    logs['muon_learning_rate'] = logs['learning_rate'] * peaks
        if 'eval_loss' in logs:
            logs['eval_perplexity'] = perplexity(logs['eval_loss'])
        super().log(logs, start_time)
        # train_loss, logged after the last step, covers the steps after the last logging step.
        loss = logs.get('loss', logs.get('train_loss'))
        if loss is not None and not math.isfinite(loss):
            # Without fp16's loss scaler, a non-finite loss has already made the weights non-finite, and the run
            # would go on saving such checkpoints over the good ones (save_total_limit) until max_steps.
            raise RuntimeError(
                f'the training loss averaged over the steps up to {self.state.global_step} is {loss}; '
                'resume from an earlier checkpoint, or set logging_nan_inf_filter: true to log such steps as the '
                'average of the others and keep training'
            )

    def training_metrics(self, loss: float) -> dict[str, float]:
        """Metrics for one logging interval of training, besides the Trainer's `loss`, `grad_norm` and `learning_rate`.

        Args:
            loss (`float`):
                Mean training loss over the interval.

        Returns:
            `dict[str, float]`: `perplexity`, `param_norm` and, if any step ran since the last log,
            `seconds_per_step`, `samples_per_second` and `tokens_per_second`. On CUDA also
            `max_memory_allocated_gib`, the peak since the previous log on this process's device. With an Adam
            or Muon optimizer also the values of `optimizer_state_metrics`, which `log` completes under `use_muon` with
            `muon_learning_rate` (the Trainer's `learning_rate` is then the other optimizer's). `batch_size` and
            `consumed_samples` count blocks over all data-parallel processes.
        """
        assert self.model is not None
        with torch.no_grad():
            norms = torch.stack([p.detach().float().norm() for p in self.model.parameters() if p.requires_grad])
        batch_size = self.get_total_train_batch_size(self.args)
        metrics = {
            'perplexity': perplexity(loss),
            'param_norm': torch.linalg.vector_norm(norms).item(),
            'batch_size': batch_size,
            'consumed_samples': self.state.global_step * batch_size,
        }
        if self.optimizer is not None:
            with torch.no_grad():
                metrics.update(optimizer_state_metrics(self.optimizer))
        seconds, steps, tokens, data_seconds = self.step_timer.take(self.state)
        if steps and seconds > 0:
            metrics['seconds_per_step'] = seconds / steps
            metrics['data_wait_share'] = data_seconds / seconds
            metrics['samples_per_second'] = steps * batch_size / seconds
            if self.args.include_num_input_tokens_seen != 'no':
                # The Trainer's count adds up every process's batch, and the tensor-parallel ranks of one
                # data-parallel group read the same batch.
                tokens //= self._readers_per_batch()
            metrics['tokens_per_second'] = tokens / seconds
        if self.args.device.type == 'cuda':
            metrics['max_memory_allocated_gib'] = torch.cuda.max_memory_allocated(self.args.device) / 2**30
            torch.cuda.reset_peak_memory_stats(self.args.device)
        return metrics
