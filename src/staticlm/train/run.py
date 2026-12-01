import logging
from itertools import islice
from pathlib import Path
from typing import Any

import fire
import torch
from transformers import default_data_collator, set_seed

from staticlm.common.utils.cli_utils import load_cli_config
from staticlm.common.utils.logging_utils import configure_cli_logging
from staticlm.data.window_dataset import ContiguousWindowDataset, EpochWindowDataset, RandomWindowDataset
from staticlm.experimental import SpanLM
from staticlm.models.static_table import load_static_table
from staticlm.train.arguments import TrainConfig
from staticlm.train.records import RunRecordsCallback
from staticlm.train.tracking import check_trackers_installed, default_run_name, finish_wandb_run, tracking_environment
from staticlm.train.trainer import StaticLMTrainer

logger = logging.getLogger(__name__)

FINAL_DIR = 'final'
FIT_WINDOWS = 256
"""Training windows handed to `fit_to_data` before training (256, as in the preliminary experiment)."""


def build_trainer(config: TrainConfig) -> StaticLMTrainer:
    """Build the model, datasets and trainer described by `config`.

    Args:
        config: Validated training configuration.

    Returns:
        A trainer ready for `train()`.
    """
    args = config.training_arguments()
    assert isinstance(args.report_to, list) and args.output_dir is not None  # both resolved by __post_init__
    check_trackers_installed(args.report_to)
    environment = tracking_environment(
        args.report_to, args.output_dir, args.run_name, config.tracking.wandb_environment()
    )
    set_seed(args.seed)
    table = load_static_table(config.table.source, config.table.path, config.table.random_seed)
    model = config.model.build(table)
    num_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'{config.model.model_dump(mode="json")}: {num_parameters} trainable parameters')
    window_length = config.model.max_position_embeddings
    window_dataset = EpochWindowDataset if config.data.train_windows == 'epoch' else RandomWindowDataset
    train_dataset = window_dataset(config.data.train_file, window_length, seed=args.seed)
    if isinstance(model, SpanLM):
        # A separate pass over the window stream; the Trainer's own iterator starts from the beginning again.
        model.fit_to_data(torch.stack([sample['input_ids'] for sample in islice(train_dataset, FIT_WINDOWS)]))
    eval_dataset = None
    if config.data.eval_file is not None:
        eval_dataset = ContiguousWindowDataset(config.data.eval_file, window_length, config.data.max_eval_windows)
    trainer = StaticLMTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=default_data_collator,
        environment=environment,
    )
    global_batch_size = config.training.get('global_batch_size')
    if global_batch_size is not None and trainer.get_total_train_batch_size(args) != global_batch_size:
        # WORLD_SIZE missed the GPUs, as in a single process that sees several GPUs and wraps the model in
        # nn.DataParallel.
        raise ValueError(
            f'global_batch_size ({global_batch_size}) gave per_device_train_batch_size '
            f'{args.per_device_train_batch_size}, but the Trainer runs {trainer.get_total_train_batch_size(args)} '
            f'windows per step ({args.n_gpu} GPUs in one process); start one process per GPU with torchrun or '
            'accelerate launch'
        )
    if config.records.enabled:
        trainer.add_callback(
            RunRecordsCallback(
                config.model_dump(mode='json'),
                config.records.environment,
                config.records.exclude,
                config.records.max_patch_bytes,
                trackers=trainer.callback_handler.callbacks,
                tracker_extras=config.tracking.extra_run_meta,
            )
        )
    return trainer


def train(config: TrainConfig) -> Path:
    """Train a model and save the final weights with `save_pretrained`.

    Args:
        config: Validated training configuration.

    Returns:
        Directory of the saved model (`<output_dir>/final`).
    """
    trainer = build_trainer(config)
    assert isinstance(trainer.args.report_to, list)  # resolved by __post_init__
    with finish_wandb_run(trainer.args.report_to):
        trainer.train(resume_from_checkpoint=trainer.args.resume_from_checkpoint)
    output_dir = trainer.args.output_dir
    assert output_dir is not None  # TrainingArguments fills in a default
    final_dir = Path(output_dir) / FINAL_DIR
    trainer.save_model(str(final_dir))
    logger.info(f'Saved model to {final_dir}')
    return final_dir


def main(config_file_path: str | Path | None = None, **kwargs: Any) -> None:
    """Train from a config file plus command-line overrides such as `--training.max_steps=50`.

    Unless the config sets `training.run_name`, the run is named `<config file stem>_<date-time>_<job id>`.
    """
    raw = load_cli_config(config_file_path, **kwargs)
    raw.setdefault('training', {}).setdefault('run_name', default_run_name(config_file_path))
    train(TrainConfig.model_validate(raw))


def cli() -> None:
    configure_cli_logging()
    fire.Fire(main)
