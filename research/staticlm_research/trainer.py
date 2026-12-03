import dataclasses
import logging
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from accelerate.utils import DDPCommunicationHookType
from torch import nn
from transformers import PreTrainedModel

from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM, StaticLMHeadModel
from staticlm.trainer import StaticLMTrainer
from staticlm_research.block_diffusion import block_bound, block_diffusion_loss, check_body
from staticlm_research.objectives import mask_inputs, next_chunk_loss, next_chunk_targets
from staticlm_research.schedulers import build_custom_scheduler
from staticlm_research.training_args import ResearchTrainingArguments

logger = logging.getLogger(__name__)

INPUT_PREFIX = 'model.input_embedding.'
"""Parameter names of the input layer of a staticlm head model, which `input_lr_multiplier` scales."""

INCOMPLETE = 'incomplete'
"""The file in `output_dir` of a run that `max_train_hours` stopped or a kill ended; it holds the step of its last
complete checkpoint (`started` before the first)."""
COMPLETE = 'checkpoint_complete'
"""The file the trainer writes into a checkpoint directory once every file of it is on disk (fsynced): a directory
without it is a checkpoint whose write was cut off."""
KEPT_CHECKPOINTS = 2
"""Complete checkpoints kept in output_dir; older ones and cut-off ones are deleted after each save. Two, so that a
newest checkpoint the filesystem lost (a node crash before the server stored it) still leaves one to resume from."""


SAVE_ATTEMPTS = 3
SAVE_WAIT = 30.0
"""Attempts at writing a checkpoint, this many seconds apart, before the run goes on without it."""


def _mark_complete(checkpoint: Path, step: int) -> None:
    for path in checkpoint.rglob('*'):
        if path.is_file():
            _fsync(path)
    # Written aside and renamed, so that the marker never stands in a checkpoint without being on disk itself.
    marker = checkpoint / f'{COMPLETE}.partial'
    marker.write_text(f'{step}\n')
    _fsync(marker)
    marker.replace(checkpoint / COMPLETE)


def checkpoint_step(path: Path) -> int:
    return int(path.name.removeprefix('checkpoint-'))


def complete_checkpoints(output_dir: Path) -> list[Path]:
    """The complete checkpoints of `output_dir`, oldest first."""
    return sorted(
        (path for path in output_dir.glob('checkpoint-*') if (path / COMPLETE).exists()), key=checkpoint_step
    )


def _fsync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class ResearchTrainer(StaticLMTrainer):
    """`StaticLMTrainer` with `custom_lr_scheduler`, `decay_all_parameters`, `input_lr_multiplier` and the
    training-only objectives of `staticlm_research.objectives` (`next_chunk_loss_weight`, `input_mask_rate`).

    The next-chunk head is a module of the trainer, trained in an optimizer group of its own and left out of the saved
    model and of checkpoints, so a run with it cannot resume. Its gradient is clipped with the model's and cleared
    after every optimizer step, as it would be if it were part of the model. Its mean loss is logged as
    `next_chunk_loss`.

    With `block_diffusion_size` the loss is `block_diffusion_loss` in training and `block_bound` in evaluation, with
    a generator reseeded at every evaluation so that each scores the same masks; the model config records
    `block_diffusion_size` and `mask_token_id` for the sampler and the bound.

    Each checkpoint is marked complete (`COMPLETE`) once its files are on disk, and only the newest
    `KEPT_CHECKPOINTS` complete ones are kept, whatever `save_total_limit` says.

    Raises:
        ValueError: An objective is asked of a model it does not apply to: the next-chunk loss needs a `static_lm`
            model that holds its static table, masking a tokenizer with a mask token, block diffusion a
            `StaticLMForCausalLM` of an lfm2 or llama body, a tokenizer with a mask token and one process on one
            device.
    """

    args: ResearchTrainingArguments

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.next_chunk_head: nn.Linear | None = None
        self._last_hidden: torch.Tensor | None = None
        self._next_chunk_losses: list[torch.Tensor] = []
        self.checkpoint_complete = False
        """Whether the last checkpoint written was marked complete, the same in every process."""
        if self.args.next_chunk_loss_weight is not None:
            model = self.model
            if not isinstance(model, StaticLMHeadModel) or model.static_table is None:
                raise ValueError('next_chunk_loss_weight needs a static_lm model that holds its static table')
            # Outside the model, the head is neither all-reduced across processes nor cleared after a step that fp16's
            # loss scaler skips. Muon's chained optimizer steps only its members, never a group added to it. Under
            # DataParallel each replica's hook overwrites the kept hidden state with its own slice of the batch.
            if self.args.world_size > 1 or self.args.n_gpu > 1 or self.args.fp16 or self.args.use_muon:
                raise ValueError('next_chunk_loss_weight runs in one process on one device, without fp16 or use_muon')
            hidden = model.config.get_text_config().hidden_size
            self.next_chunk_head = nn.Linear(hidden, model.static_table.shape[1]).to(self.args.device)
            # The input of the output layer is the state the next token is predicted from, whatever the body.
            model.lm_head.register_forward_pre_hook(self._keep_last_hidden)
        self.mask_token_id: int | None = None
        if self.args.input_mask_rate is not None:
            self.mask_token_id = getattr(self.processing_class, 'mask_token_id', None)
            if self.mask_token_id is None:
                raise ValueError('input_mask_rate needs a tokenizer with a mask token')
            # A generator of its own, so the masks do not draw from the random state of the rest of training.
            self.mask_generator = torch.Generator(device=self.args.device).manual_seed(self.args.seed)
        if self.args.block_diffusion_size is not None:
            model = self.model
            if not isinstance(model, StaticLMForCausalLM):
                raise ValueError('block_diffusion_size needs a StaticLMForCausalLM')
            check_body(model)
            mask_token_id = getattr(self.processing_class, 'mask_token_id', None)
            if mask_token_id is None:
                raise ValueError('block_diffusion_size needs a tokenizer with a mask token')
            # The loss reads the model's modules, not its forward, which a DDP or DataParallel wrapper must run.
            if self.args.world_size > 1 or self.args.n_gpu > 1:
                raise ValueError('block_diffusion_size runs in one process on one device')
            model.config.block_diffusion_size = self.args.block_diffusion_size
            model.config.mask_token_id = mask_token_id
            self.mask_token_id = mask_token_id
            self.mask_generator = torch.Generator(device=self.args.device).manual_seed(self.args.seed)
            self.bound_generator = torch.Generator(device=self.args.device)
            self._micro, self._micro_step = 0, -1

    def _build_accelerator_args(self, **kwargs: Any) -> dict[str, Any]:
        args = super()._build_accelerator_args(**kwargs)
        if self.args.ddp_bf16_gradients:
            [handler] = args['kwargs_handlers']
            args['kwargs_handlers'] = [dataclasses.replace(handler, comm_hook=DDPCommunicationHookType.BF16)]
        return args

    def _keep_last_hidden(self, module: nn.Module, args: tuple[Any, ...]) -> None:
        self._last_hidden = args[0]

    def train(self, *args: Any, **kwargs: Any) -> Any:
        resume = kwargs.get('resume_from_checkpoint', args[0] if args else None)
        if resume and self.next_chunk_head is not None:
            raise ValueError('the next-chunk head is not saved in checkpoints, so a run with it cannot resume')
        return super().train(*args, **kwargs)

    def _save_checkpoint(self, model: nn.Module, trial: Any) -> None:
        # The Trainer's own rotation (save_total_limit) runs before the marker below, so a kill between the two would
        # leave no complete checkpoint; only the rotation after the marker deletes checkpoints.
        limit, self.args.save_total_limit = self.args.save_total_limit, None
        try:
            # Under DDP the save holds collective operations: a process that tried again alone would pair them with
            # the others' next ones, so there a failed write ends the run, which resumes from its last checkpoint.
            if self.args.world_size > 1:
                super()._save_checkpoint(model, trial)
                saved = True
            else:
                saved = self._try_to_save(lambda: super(ResearchTrainer, self)._save_checkpoint(model, trial))
        finally:
            self.args.save_total_limit = limit
        # Every process has written its files (its RNG state among them) before the marker says they are all there.
        self.accelerator.wait_for_everyone()
        complete = saved and self.args.should_save and self._mark_and_rotate(Path(self._get_output_dir(trial)))
        if self.args.world_size > 1:
            # The main process's outcome for all: another process could not see the marker yet.
            outcome = [complete]
            torch.distributed.broadcast_object_list(outcome, src=0)
            complete = bool(outcome[0])
        self.checkpoint_complete = complete

    def _mark_and_rotate(self, output_dir: Path) -> bool:
        """Mark the checkpoint just written complete, record its step in `incomplete` and delete all but the newest
        `KEPT_CHECKPOINTS` complete checkpoints; whether it was marked."""
        checkpoint = output_dir / f'checkpoint-{self.state.global_step}'
        if not self._try_to_save(lambda: _mark_complete(checkpoint, self.state.global_step)):
            return False
        if self.args.max_train_hours is not None:
            # The step a job killed from now on has reached, for a launcher that counts progress.
            self._try_to_save(lambda: (output_dir / INCOMPLETE).write_text(f'{self.state.global_step}\n'))
        keep = complete_checkpoints(output_dir)[-KEPT_CHECKPOINTS:]
        for path in output_dir.glob('checkpoint-*'):
            if path not in keep:
                # The marker first: a deletion cut off midway leaves a checkpoint that is not taken for complete.
                (path / COMPLETE).unlink(missing_ok=True)
                shutil.rmtree(path, ignore_errors=True)
        return True

    def _try_to_save(self, save: Callable[[], object]) -> bool:
        """Run `save` up to `SAVE_ATTEMPTS` times; a filesystem that fails each time costs this checkpoint, not the run,
        which resumes from its last complete one if it is killed before the next."""
        for attempt in range(1, SAVE_ATTEMPTS + 1):
            try:
                save()
                return True
            except OSError as error:
                logger.warning(f'checkpoint at step {self.state.global_step}, attempt {attempt}: {error}')
                if attempt < SAVE_ATTEMPTS:
                    time.sleep(SAVE_WAIT)
        return False

    def create_optimizer(self, model: PreTrainedModel | None = None) -> torch.optim.Optimizer:
        created = self.optimizer is None
        optimizer = self._create_model_optimizer(model)
        head = self.next_chunk_head
        if created and head is not None:
            optimizer.add_param_group({'params': list(head.parameters()), 'weight_decay': self.args.weight_decay})
            # The Trainer clears only the model's gradients after a step; the head's would otherwise add up.
            optimizer.register_step_post_hook(lambda *_: head.zero_grad())
        return optimizer

    def _clip_grad_norm(self, model: nn.Module) -> torch.Tensor:
        if self.next_chunk_head is None:
            return super()._clip_grad_norm(model)
        parameters = [*model.parameters(), *self.next_chunk_head.parameters()]
        return self.accelerator.clip_grad_norm_(parameters, self.args.max_grad_norm)

    def _create_model_optimizer(self, model: PreTrainedModel | None) -> torch.optim.Optimizer:
        multiplier = self.args.input_lr_multiplier
        if multiplier is None or self.optimizer is not None:
            return super().create_optimizer(model)
        opt_model = self.model if model is None else model
        assert opt_model is not None
        names = {id(p): name for name, p in opt_model.named_parameters()}
        if not any(name.startswith(INPUT_PREFIX) for name in names.values()):
            raise ValueError(f'input_lr_multiplier: the model has no parameter under {INPUT_PREFIX}')
        optimizer = super().create_optimizer(model)
        # Split each group (decayed, not decayed) before any step, when the optimizer holds no state yet; the
        # scheduler, made after this, scales every group from its own starting rate.
        for group in list(optimizer.param_groups):
            inputs = [p for p in group['params'] if names[id(p)].startswith(INPUT_PREFIX)]
            if not inputs:
                continue
            group['params'] = [p for p in group['params'] if not names[id(p)].startswith(INPUT_PREFIX)]
            optimizer.add_param_group({**group, 'params': inputs, 'lr': group['lr'] * multiplier})
        optimizer.param_groups[:] = [group for group in optimizer.param_groups if group['params']]
        return optimizer

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> Any:
        if self.args.block_diffusion_size is not None:
            return self._block_diffusion_loss(inputs['input_ids'], return_outputs)
        if not model.training:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        clean = inputs['input_ids']
        if self.mask_token_id is not None:
            assert self.args.input_mask_rate is not None
            masked = mask_inputs(clean, self.args.input_mask_rate, self.mask_token_id, self.mask_generator)
            inputs = {**inputs, 'input_ids': masked}
        if self.next_chunk_head is None:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        loss, outputs = super().compute_loss(model, inputs, True, num_items_in_batch)
        assert self._last_hidden is not None and isinstance(self.model, StaticLMHeadModel)
        table = self.model.static_table
        assert table is not None
        targets = next_chunk_targets(clean, table, self.args.next_chunk_size)
        auxiliary = next_chunk_loss(self.next_chunk_head(self._last_hidden.float()), targets)
        self._last_hidden = None
        self._next_chunk_losses.append(auxiliary.detach())
        assert self.args.next_chunk_loss_weight is not None
        loss = loss + self.args.next_chunk_loss_weight * auxiliary
        return (loss, outputs) if return_outputs else loss

    def _block_diffusion_loss(self, input_ids: torch.Tensor, return_outputs: bool) -> Any:
        # self.model, not the compiled or wrapped model the Trainer passes: the loss runs the modules itself, so it
        # also enters the mixed-precision autocast itself, which accelerate applies only around the model's forward.
        model = self.model
        assert isinstance(model, StaticLMForCausalLM) and self.mask_token_id is not None
        size = self.args.block_diffusion_size
        assert size is not None
        with self.accelerator.autocast():
            if model.training:
                # Seeded by the step and the micro-batch, so that a run split into jobs draws the masks an unsplit
                # run draws.
                step = self.state.global_step
                self._micro = self._micro + 1 if step == self._micro_step else 0
                self._micro_step = step
                self.mask_generator.manual_seed(self.args.seed * 1_000_003 + step * 1_009 + self._micro)
                rates = self.args.block_diffusion_rates
                loss = block_diffusion_loss(
                    model,
                    input_ids,
                    size,
                    self.mask_token_id,
                    self.mask_generator,
                    (rates[0], rates[1]) if rates else None,
                )
            else:
                loss = block_bound(model, input_ids, size, self.mask_token_id, self.bound_generator)
        return (loss, {'loss': loss}) if return_outputs else loss

    def evaluate(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        if self.args.block_diffusion_size is not None:
            self.bound_generator.manual_seed(self.args.seed)
        return super().evaluate(*args, **kwargs)

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        if 'loss' in logs and self._next_chunk_losses:
            logs['next_chunk_loss'] = torch.stack(self._next_chunk_losses).mean().item()
            self._next_chunk_losses = []
        super().log(logs, start_time)

    def get_decay_parameter_names(self, model: nn.Module) -> list[str]:
        if self.args.decay_all_parameters:
            return [name for name, _ in model.named_parameters()]
        return super().get_decay_parameter_names(model)

    def create_scheduler(
        self, num_training_steps: int, optimizer: torch.optim.Optimizer | None = None
    ) -> torch.optim.lr_scheduler.LRScheduler:
        name = self.args.custom_lr_scheduler
        if self.lr_scheduler is not None or name is None:
            return super().create_scheduler(num_training_steps, optimizer)
        optimizer = optimizer if optimizer is not None else self.optimizer
        if optimizer is None:
            raise RuntimeError('create the optimizer before the scheduler')
        scheduler = build_custom_scheduler(
            name, optimizer, self.args.get_warmup_steps(num_training_steps), num_training_steps
        )
        self.lr_scheduler = scheduler
        self._created_lr_scheduler = True
        return scheduler
