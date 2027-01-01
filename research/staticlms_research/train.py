"""`python -m staticlms_research.train [CONFIG] [--flag value ...]`: `staticlms train` for the research models.

The run is built from staticlms' parts in the order of `staticlms.cli.train.build_trainer`, with
`ResearchTrainingArguments` and `ResearchTrainer`, plus what the research models need: the AutoTP check, blocks of
whole spans for a span_lm model, and the flow standardization fitted on training blocks before training.
"""

import json
import logging
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import transformers
from datasets import Dataset
from transformers import (
    PreTrainedModel,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    set_seed,
)
from transformers.trainer import TRAINER_STATE_NAME
from transformers.trainer_utils import IntervalStrategy

from staticlms.cli import set_up_logging
from staticlms.cli.arguments import (
    TRAIN_GROUPS,
    ArgumentsError,
    ParsedArguments,
)
from staticlms.cli.arguments import parse_arguments as parse_staticlms_arguments
from staticlms.cli.train import (
    build_model,
    build_training_inputs,
    check_global_batch_size,
    end_distributed,
    log_model,
    save_final_model,
)
from staticlms.data import JoinedBlocks, TextDataset
from staticlms.models.static_lm.modeling_static_lm import (
    StaticLMForMaskedLM,
    StaticLMHeadModel,
    require_packing_support,
)
from staticlms.sources import SourceStream
from staticlms.training_args import autotp_size, load_deepspeed_config
from staticlms_research import input_variants
from staticlms_research.backbones import Backbone
from staticlms_research.rescan import ReScanConfig
from staticlms_research.span_lm import SpanLM
from staticlms_research.trainer import COMPLETE, INCOMPLETE, ResearchTrainer, complete_checkpoints
from staticlms_research.training_args import ResearchTrainingArguments
from staticlms_research.transplant import transplant_first_layer

# Named, not __name__: run with python -m, this module is __main__, outside the staticlms_research logger.
logger = logging.getLogger('staticlms_research.train')

FIT_BLOCKS = 256
"""Training blocks handed to `fit_to_data` before training (256, as in the preliminary experiment)."""


IDENTITY = 'run_identity.json'
"""The file in `output_dir` that records the code commit and the arguments a chunked run started with."""

UNRECORDED = ('max_train_hours', 'checkpoint_hours', 'resume_despite_changes', 'resume_from_checkpoint')
"""Training arguments a resumed chunk may change: the time limit and the checkpoint interval are the job's, not the
run's."""


def code_commit() -> str | None:
    """The commit of the checkout this module runs from, with `+dirty` when it has changes; None outside git."""
    here = Path(__file__).parent
    try:
        head = subprocess.run(
            ['git', '-C', str(here), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True
        )
        status = subprocess.run(
            ['git', '-C', str(here), 'status', '--porcelain'], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return head.stdout.strip() + ('+dirty' if status.stdout.strip() else '')


def run_identity(arguments: ParsedArguments) -> dict[str, Any]:
    """The code commit and the parsed arguments of a run, without those a chunk may change (`UNRECORDED`)."""
    model_args, data_args, args = arguments
    training = {key: value for key, value in args.to_dict().items() if key not in UNRECORDED}
    identity = {'commit': code_commit(), 'model': asdict(model_args), 'data': asdict(data_args), 'training': training}
    return json.loads(json.dumps(identity, default=str))


def training_data(data: dict[str, Any]) -> set[str]:
    """The names of the training data that the data arguments `data` read: block directories, the text file, the
    sources' files and the dataset, each by its last path part, so that one data set has one name in any run root."""
    names = {Path(directory).name for directory in data.get('train_blocks') or []}
    if data.get('train_file'):
        names.add(Path(data['train_file']).name)
    for source in data.get('train_sources') or []:
        names |= {Path(path).name for path in source.split('=', 1)[-1].split(',')}
    if data.get('dataset_name'):
        names.add(f'{data["dataset_name"]}:{data.get("dataset_config_name")}')
    return names


def check_unseen_data(init_from: str, data: dict[str, Any]) -> None:
    """Raise unless the run that saved `init_from` recorded what it trained on (its `run_identity.json`) and the data
    arguments `data` of this run read none of it: a run that starts from a model continues on data the model has
    not seen, or its comparison with a run from scratch mixes the start with a second pass over the same data."""
    record = Path(init_from) / IDENTITY
    if not record.is_file():
        raise ValueError(
            f'{init_from} holds no {IDENTITY}, so this run cannot tell which data its start was trained on'
        )
    seen = training_data(json.loads(record.read_text())['data'])
    shared = sorted(seen & training_data(data))
    if not seen or shared:
        raise ValueError(f'this run would read again the training data of its start ({init_from}): {shared or seen}')


def check_same_run(recorded: dict[str, Any], current: dict[str, Any]) -> None:
    """Raise unless a resumed chunk runs the code and arguments its run started with."""
    changed = [
        f'{group}.{key}'
        for group in ('model', 'data', 'training')
        for key in sorted(set(recorded[group]) | set(current[group]))
        if recorded[group].get(key) != current[group].get(key)
    ]
    if recorded['commit'] != current['commit']:
        changed.insert(0, f'commit ({recorded["commit"]} -> {current["commit"]})')
    if changed:
        raise ValueError(
            f'this run started with other code or arguments than this chunk has: {", ".join(changed)}. Resume with '
            f'the recorded ones ({IDENTITY} in output_dir), pass --resume_despite_changes true to resume anyway, or '
            'move output_dir away to start over'
        )


class TimeLimitCallback(TrainerCallback):
    """Save a checkpoint and stop once training has run `hours`, before its last step, and save one after every
    `checkpoint_hours` before that.

    Both happen only at a step the Trainer logs at: a run resumed from a checkpoint between two logging steps would
    log the mean loss of the steps since the resume in place of the mean over `logging_steps`, and the steps before it
    nowhere. Under DDP the processes take the decision of any of them, since each reads its own clock and a process
    that saves or stops alone leaves the others waiting at their next collective operation.
    """

    def __init__(self, trainer: ResearchTrainer, hours: float, checkpoint_hours: float | None = None) -> None:
        self.trainer = trainer
        self.seconds = hours * 3600
        self.checkpoint_seconds = None if checkpoint_hours is None else checkpoint_hours * 3600
        self.start = self.saved = time.monotonic()

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        self.start = self.saved = time.monotonic()

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        if state.global_step >= state.max_steps:
            return
        if args.logging_strategy == IntervalStrategy.STEPS and state.global_step % state.logging_steps:
            return
        now = time.monotonic()
        decision = 2 if now - self.start > self.seconds else 0  # 2: save and stop, 1: save
        if not decision and self.checkpoint_seconds is not None and now - self.saved > self.checkpoint_seconds:
            decision = 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            agreed = torch.tensor([decision], device=args.device)
            torch.distributed.all_reduce(agreed, op=torch.distributed.ReduceOp.MAX)
            decision = int(agreed.item())
        if decision:
            control.should_save = True
        if decision == 2:
            control.should_training_stop = True

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any) -> None:
        if self.trainer.checkpoint_complete:  # a failed save leaves the next one due at once
            self.saved = time.monotonic()


SNAPSHOT = 'snapshot-{}'
"""The directory in output_dir of the weights saved at a step of `weight_snapshot_fractions`."""
KEPT = 'kept-checkpoint-{}'
"""The directory in output_dir of the copy of the checkpoint saved at a step of `kept_checkpoint_fractions`."""


def fraction_steps(fractions: list[float] | None, max_steps: int, logging_steps: int) -> set[int]:
    """The step of each fraction of the run, rounded down to a logging step, so that a run resumed from a checkpoint
    there logs what the run it branches from logged."""
    return {max(logging_steps, int(f * max_steps) // logging_steps * logging_steps) for f in fractions or ()}


class KeepCallback(TrainerCallback):
    """Save the weights at `weight_snapshot_fractions` of the run (`SNAPSHOT`), and a checkpoint at
    `kept_checkpoint_fractions` copied to `KEPT`, a full resume state that no rotation deletes: a later run restarts
    from it with `--resume_from_checkpoint`."""

    def __init__(self, trainer: ResearchTrainer) -> None:
        self.trainer = trainer
        self.output_dir = Path(str(trainer.args.output_dir))

    def steps(self, state: TrainerState) -> tuple[set[int], set[int]]:
        args = self.trainer.args
        logging = state.logging_steps if args.logging_strategy == IntervalStrategy.STEPS else 1
        return (
            fraction_steps(args.weight_snapshot_fractions, state.max_steps, logging),
            fraction_steps(args.kept_checkpoint_fractions, state.max_steps, logging),
        )

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        # A job killed between the checkpoint of a kept step and its copy resumes from that checkpoint.
        for step in self.steps(state)[1]:
            if step <= state.global_step:
                self.keep(step, state)

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        snapshots, kept = self.steps(state)
        if state.global_step in snapshots:
            self.trainer.save_model(str(self.output_dir / SNAPSHOT.format(state.global_step)))
        if state.global_step in kept:
            control.should_save = True

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any) -> None:
        if state.global_step in self.steps(state)[1]:
            self.keep(state.global_step, state)

    def keep(self, step: int, state: TrainerState) -> None:
        kept, checkpoint = self.output_dir / KEPT.format(step), self.output_dir / f'checkpoint-{step}'
        if not state.is_world_process_zero or kept.exists():
            return
        if not (checkpoint / COMPLETE).exists():
            logger.warning(f'no kept state at step {step}: its checkpoint was not written')
            return
        partial = kept.with_name(kept.name + '.partial')
        shutil.rmtree(partial, ignore_errors=True)
        shutil.copytree(checkpoint, partial)
        partial.rename(kept)  # a copy cut off by a kill is never taken for a kept state


def parse_arguments(argv: list[str]) -> ParsedArguments:
    """`staticlms.cli.arguments.parse_arguments` with `ResearchTrainingArguments`."""
    return parse_staticlms_arguments(argv, TRAIN_GROUPS | {'training': ResearchTrainingArguments})


def check_autotp(model: PreTrainedModel, deepspeed_config: dict[str, Any] | None) -> None:
    """Reject DeepSpeed AutoTP for a model it has not been checked with or cannot split."""
    tensor_parallel = autotp_size(deepspeed_config)
    if tensor_parallel == 1:
        return
    config = model.config
    if config.model_type != ReScanConfig.model_type:
        raise ValueError(
            f'DeepSpeed AutoTP has only been checked with the rescan decoder, not model_type={config.model_type!r}; '
            'use DDP or ZeRO'
        )
    if config.backbone != Backbone.TRANSFORMER or config.num_hidden_layers == 0:
        raise ValueError(
            'DeepSpeed AutoTP splits the attention and MLP layers of Transformer blocks, but backbone='
            f'{config.backbone!r} with num_hidden_layers={config.num_hidden_layers} has none; use DDP or ZeRO'
        )
    if config.num_attention_heads % tensor_parallel:
        raise ValueError(
            f'AutoTP gives each rank whole attention heads: num_attention_heads ({config.num_attention_heads}) must '
            f'be divisible by tensor_parallel.autotp_size ({tensor_parallel})'
        )


def check_whole_spans(block_size: int | None, span_length: int) -> None:
    """Reject a `block_size` that would cut a span of a `span_lm` model; unset, the model's length is taken as is."""
    if block_size is not None and block_size % span_length:
        raise ValueError(f'block_size {block_size} must be a multiple of the span_length of the model ({span_length})')


def fit_sample(train_dataset: TextDataset, seed: int) -> torch.Tensor:
    """`(FIT_BLOCKS, block_size)` training blocks drawn with `seed`; with `streaming`, through a shuffle buffer of
    1,000 blocks from the start of the stream."""
    if isinstance(train_dataset, Dataset):
        shuffled = train_dataset.shuffle(seed=seed, keep_in_memory=True)
    else:
        shuffled = train_dataset.shuffle(seed=seed)
    return torch.tensor([block['input_ids'] for block in shuffled.take(FIT_BLOCKS)])


def build_trainer(arguments: ParsedArguments) -> ResearchTrainer:
    """Build the model, datasets and trainer described by `arguments`.

    Returns:
        A trainer ready for `train()`.
    """
    model_args, data_args, args = arguments
    assert isinstance(args, ResearchTrainingArguments)
    downstream_specs = None
    if args.downstream_eval_suite is not None:
        from staticlms_research.downstream import SUITES  # needs the downstream extra

        if args.downstream_eval_suite not in SUITES:
            raise ValueError(
                f'unknown downstream_eval_suite {args.downstream_eval_suite!r}, choose from {sorted(SUITES)}'
            )
        downstream_specs = SUITES[args.downstream_eval_suite]
    set_seed(args.seed)
    model = build_model(model_args, data_args.mlm)
    if args.init_from is not None:
        check_unseen_data(args.init_from, asdict(data_args))
        start = type(model).from_pretrained(args.init_from)
        # Strict: a missing, unexpected or reshaped tensor is an error.
        model.load_state_dict(start.state_dict())
    if args.transplant_from is not None:
        taken = transplant_first_layer(
            model, args.transplant_from, bool(args.freeze_transplant), bool(args.transplant_layer_only)
        )
        logger.info(f'took {len(taken)} tensors from {args.transplant_from}, frozen: {args.freeze_transplant}')
    if data_args.packing:
        if args.next_chunk_loss_weight is not None:
            # A packed row holds several documents and padding, which a chunk would read across.
            raise ValueError('next_chunk_loss_weight reads chunks of whole blocks; set packing: false')
        if args.block_diffusion_size is not None:
            raise ValueError('block_diffusion_size reads whole blocks without packed documents; set packing: false')
        require_packing_support(model, StaticLMHeadModel)
    check_autotp(model, load_deepspeed_config(args.deepspeed))
    log_model(model, logger)
    if isinstance(model, SpanLM):
        check_whole_spans(data_args.block_size, model.config.span_length)
        if data_args.train_sources is not None:
            raise ValueError('a span_lm model is fitted on a sample of stored training blocks, not train_sources')
        if data_args.join_token_blocks:
            raise ValueError('a span_lm model is fitted on a sample of stored training blocks, not joined ones')
    inputs = build_training_inputs(model, model_args, data_args, args)
    train_dataset = inputs.train_dataset
    count = data_args.max_train_samples
    if count is not None and isinstance(train_dataset, Dataset | JoinedBlocks) and len(train_dataset) < count:
        # first_blocks takes what there is; a budget must not shrink without a word.
        raise ValueError(f'max_train_samples is {count} blocks, but the training data hold {len(train_dataset)}')
    if isinstance(model, SpanLM):
        assert not isinstance(train_dataset, SourceStream | JoinedBlocks)
        model.fit_to_data(fit_sample(train_dataset, args.seed))
    trainer = ResearchTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=inputs.eval_dataset,
        data_collator=inputs.data_collator,
        # Saved next to the weights, so that AutoTokenizer.from_pretrained reads the model directory.
        processing_class=inputs.tokenizer,
    )
    if args.max_train_hours is not None:
        trainer.add_callback(TimeLimitCallback(trainer, args.max_train_hours, args.checkpoint_hours))
    if args.weight_snapshot_fractions or args.kept_checkpoint_fractions:
        trainer.add_callback(KeepCallback(trainer))
    if args.encoder_probe_steps is not None:
        if not isinstance(model, StaticLMForMaskedLM):
            raise ValueError(
                f'encoder_probe_steps probes the body of a masked language model, not {type(model).__name__}'
            )
        from staticlms_research.probes import EncoderProbeCallback

        trainer.add_callback(EncoderProbeCallback(trainer, args.encoder_probe_steps))
    if downstream_specs is not None:
        from staticlms_research.downstream import DownstreamEvalCallback

        trainer.add_callback(
            DownstreamEvalCallback(
                trainer,
                downstream_specs,
                args.downstream_eval_steps or 1,
                batch_size=64 if args.downstream_eval_batch_size is None else args.downstream_eval_batch_size,
                first_step=args.downstream_eval_first_step,
            )
        )
    check_global_batch_size(trainer)
    return trainer


ABSENT_CHECKS = 3
ABSENT_WAIT = 10.0
"""A run directory found absent is looked for this many times, this many seconds apart, before the run starts over: an
automounted volume that does not answer for a moment must not be taken for a run with no checkpoint."""


def settled_is_dir(path: Path) -> bool:
    """Whether `path` is a directory, found absent `ABSENT_CHECKS` times in a row before it is said not to be one; a
    filesystem error other than absence is retried as often and then raised."""
    for attempt in range(ABSENT_CHECKS):
        try:
            if path.is_dir():
                return True
            path.stat()  # a dangling symlink or a file raises or returns here
        except FileNotFoundError:
            pass
        except OSError:
            if attempt == ABSENT_CHECKS - 1:
                raise
        else:
            return False
        if attempt < ABSENT_CHECKS - 1:
            time.sleep(ABSENT_WAIT)
    return False


def train(arguments: ParsedArguments) -> Path:
    """Train a model and save it at the root of `output_dir`, as `staticlms train` does.

    With `max_train_hours`, a run stopped by the time limit leaves its checkpoint and the file `incomplete` in
    `output_dir` instead of a saved model, and a later call with the same arguments and code resumes it from that
    checkpoint (`run_identity.json` records them; `resume_despite_changes` overrides the check). A finished run
    deletes its checkpoints.

    Returns:
        `output_dir`, the directory of the saved model (or of the checkpoint of a stopped run).
    """
    args = arguments.training_args
    assert isinstance(args, ResearchTrainingArguments) and args.output_dir is not None
    output_dir = Path(args.output_dir)
    # Looked for before the Trainer, which creates output_dir: an empty one would read as a run with no checkpoint.
    existing = args.max_train_hours is not None and settled_is_dir(output_dir)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        # One decision for all processes: they would otherwise start from different steps.
        agreed = [existing]
        torch.distributed.broadcast_object_list(agreed, src=0)
        existing = bool(agreed[0])
    trainer = build_trainer(arguments)
    if (
        args.should_save  # alone: it writes run_identity.json after this, which another process could see first
        and args.max_train_hours is not None
        and not existing
        and ((output_dir / IDENTITY).exists() or any(output_dir.glob('checkpoint-*')))
    ):
        raise ValueError(
            f'{output_dir} was absent when the run started and holds a run now: the volume did not answer for a '
            'while. Start the job again'
        )
    resume = args.resume_from_checkpoint
    if existing:
        complete = complete_checkpoints(output_dir)
        unmarked = sorted(set(output_dir.glob('checkpoint-*')) - set(complete))
        if resume is None and not complete and any((path / TRAINER_STATE_NAME).exists() for path in unmarked):
            raise ValueError(
                f'{output_dir} holds checkpoints without the mark of a complete one ({COMPLETE}) and none with it: '
                'written by older code, or cut off just before the mark. Check one and resume it with '
                '--resume_from_checkpoint, or move output_dir away to start over'
            )
        if complete:
            # A later chunk of a run started from resume_from_checkpoint (a kept state) resumes from its own checkpoint.
            if resume is not None and Path(resume) != complete[-1]:
                logger.warning(f'resuming from {complete[-1]}, the newest complete checkpoint, not from {resume}')
            resume = str(complete[-1])
            logger.info(f'resuming from {resume}')
        if unmarked:
            logger.warning(f'not resuming from checkpoints whose write was cut off: {[str(p) for p in unmarked]}')
    if args.max_train_hours is not None:
        identity = run_identity(arguments)
        if (output_dir / IDENTITY).exists():
            recorded = json.loads((output_dir / IDENTITY).read_text())
            if args.resume_despite_changes:
                logger.warning('resuming with --resume_despite_changes; the run started with %s', recorded)
            else:
                check_same_run(recorded, identity)
        elif args.should_save:  # the main process writes the run's files, under DDP too
            output_dir.mkdir(parents=True, exist_ok=True)
            # Renamed into place: another process of a DDP run that finds the file reads all of it, not an empty one.
            partial = output_dir / f'{IDENTITY}.partial'
            with partial.open('w') as file:
                file.write(json.dumps(identity, indent=2) + '\n')
                file.flush()
                os.fsync(file.fileno())
            partial.replace(output_dir / IDENTITY)
        # Written before training, so that a job killed before it stops on its own still leaves a resumable run; a
        # later chunk keeps the step of the last complete checkpoint there.
        if args.should_save and not (output_dir / INCOMPLETE).exists():
            (output_dir / INCOMPLETE).write_text('started\n')
    trainer.train(resume_from_checkpoint=resume)
    if trainer.state.global_step < trainer.state.max_steps:
        # incomplete holds the step of the stop's checkpoint, written once it was complete.
        logger.info(f'stopped by max_train_hours at step {trainer.state.global_step} of {trainer.state.max_steps}')
        return output_dir
    saved = save_final_model(trainer)
    # After the save: a save that fails or is killed leaves the run resumable from its last checkpoint.
    if not args.should_save:
        return saved
    (output_dir / INCOMPLETE).unlink(missing_ok=True)
    if args.max_train_hours is not None:
        # The checkpoints only served to resume; the finished model is saved at the root.
        for checkpoint in output_dir.glob('checkpoint-*'):
            shutil.rmtree(checkpoint)
    return saved


def main(argv: list[str] | None = None) -> None:
    """Train from a flat YAML, JSON or TOML file plus flags, as `staticlms train` does."""
    input_variants.register()
    try:
        arguments = parse_arguments(sys.argv[1:] if argv is None else argv)
    except ArgumentsError as error:
        sys.exit(f'error: {error}')
    training_args = arguments.training_args
    if training_args.should_log:
        # The default of training_args.log_level is passive, so we set log level at info here to have that default.
        transformers.utils.logging.set_verbosity_info()
    set_up_logging(training_args.get_process_log_level(), ('staticlms', 'staticlms_research'))
    train(arguments)
    end_distributed()


if __name__ == '__main__':
    main()
