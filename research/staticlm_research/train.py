"""`python -m staticlm_research.train [CONFIG_FILE] [--flag value ...]`: `staticlm-train` for the research models.

The run is built from staticlm's parts in the order of `staticlm.train.run.build_trainer`, with
`ResearchTrainingArguments` and `ResearchTrainer`, plus what the research models need: the AutoTP check, blocks of
whole spans for a span_lm model, and the flow standardization fitted on training blocks before training.
"""

import logging
import sys
from functools import partial
from pathlib import Path
from typing import Any

import torch
import transformers
from datasets import Dataset
from transformers import AutoTokenizer, HfArgumentParser, PreTrainedModel, set_seed
from transformers.hf_argparser import DataClassType

from staticlm.data.language_modeling import (
    TextDataset,
    first_blocks,
    load_raw_dataset,
    resolve_block_size,
    tokenize_into_blocks,
)
from staticlm.models.static_lm.modeling_static_lm import StaticLMHeadModel
from staticlm.train.arguments import DataTrainingArguments, ModelArguments, ParsedArguments, read_arguments
from staticlm.train.distributed import autotp_size, load_deepspeed_config
from staticlm.train.run import FINAL_DIR, build_collator, build_model
from staticlm_research.backbones import Backbone
from staticlm_research.rescan import ReScanConfig
from staticlm_research.span_lm import SpanLM
from staticlm_research.trainer import ResearchTrainer
from staticlm_research.training_args import ResearchTrainingArguments

# Named, not __name__: run with python -m, this module is __main__, outside the staticlm_research logger.
logger = logging.getLogger('staticlm_research.train')

FIT_BLOCKS = 256
"""Training blocks handed to `fit_to_data` before training (256, as in the preliminary experiment)."""


def parse_arguments(argv: list[str]) -> ParsedArguments:
    """`staticlm.train.arguments.parse_arguments` with `ResearchTrainingArguments`."""
    parser = HfArgumentParser(
        [DataClassType(cls) for cls in (ModelArguments, DataTrainingArguments, ResearchTrainingArguments)]
    )
    given = read_arguments(parser, argv)
    if 'global_batch_size' in given and 'per_device_train_batch_size' in given:
        raise ValueError('set global_batch_size or per_device_train_batch_size, not both')
    model_args, data_args, training_args = parser.parse_dict(given)
    return ParsedArguments(model_args, data_args, training_args)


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
    set_seed(args.seed)
    model = build_model(model_args, data_args.mlm)
    if data_args.packing:
        if not isinstance(model, StaticLMHeadModel):
            raise ValueError(f'packing supports static_lm models, not model_type={model.config.model_type!r}')
        model.model.check_packing()  # before tokenizing, not at the first step
    check_autotp(model, load_deepspeed_config(args.deepspeed))
    num_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'{model.config.model_type}: {num_parameters} trainable parameters')
    if isinstance(model, StaticLMHeadModel):
        logger.info(f'output layer: {model.output_cost()}')
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.static_model_name_or_path, revision=model_args.static_model_revision
    )
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError(
            f'the tokenizer of {model_args.static_model_name_or_path} has {len(tokenizer)} tokens, but its static '
            f'table has {model.config.vocab_size} rows; the two must cover one vocabulary'
        )
    # Before tokenizing, so that a packed collator stops a tokenizer without a pad token at once.
    data_collator = build_collator(tokenizer, data_args)
    block_size = resolve_block_size(data_args.block_size, model.config.get_text_config().max_position_embeddings)
    if isinstance(model, SpanLM):
        check_whole_spans(data_args.block_size, model.config.span_length)
    # labels as in run_clm.py; for run_mlm.py's masked language model and for packed rows the collator makes them.
    blocks = partial(
        tokenize_into_blocks,
        tokenizer=tokenizer,
        block_size=block_size,
        args=data_args,
        labels=not (data_args.mlm or data_args.packing),
    )
    with args.main_process_first(desc='tokenizing and grouping the texts'):
        train_dataset = first_blocks(blocks(load_raw_dataset(data_args, 'train')), data_args.max_train_samples)
        eval_dataset = None
        if args.do_eval:
            eval_dataset = first_blocks(blocks(load_raw_dataset(data_args, 'validation')), data_args.max_eval_samples)
    if isinstance(model, SpanLM):
        model.fit_to_data(fit_sample(train_dataset, args.seed))
    if data_args.packing:
        # The collator reads seq_lengths, which the model's forward does not take and the Trainer would drop.
        args.remove_unused_columns = False
    trainer = ResearchTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        # Saved next to the weights, so that AutoTokenizer.from_pretrained reads the model directory.
        processing_class=tokenizer,
    )
    if args.global_batch_size is not None and trainer.get_total_train_batch_size(args) != args.global_batch_size:
        # WORLD_SIZE missed the GPUs, as in a single process that sees several GPUs and wraps the model in
        # nn.DataParallel.
        raise ValueError(
            f'global_batch_size ({args.global_batch_size}) gave per_device_train_batch_size '
            f'{args.per_device_train_batch_size}, but the Trainer runs {trainer.get_total_train_batch_size(args)} '
            f'blocks per step ({args.n_gpu} GPUs in one process); start one process per GPU with torchrun or '
            'accelerate launch'
        )
    return trainer


def train(arguments: ParsedArguments) -> Path:
    """Train a model and save the final weights with `save_pretrained`.

    Returns:
        Directory of the saved model (`<output_dir>/final`).
    """
    trainer = build_trainer(arguments)
    trainer.train(resume_from_checkpoint=trainer.args.resume_from_checkpoint)
    output_dir = trainer.args.output_dir
    assert output_dir is not None  # TrainingArguments fills in a default
    final_dir = Path(output_dir) / FINAL_DIR
    trainer.save_model(str(final_dir))
    logger.info(f'Saved model to {final_dir}')
    return final_dir


def main(argv: list[str] | None = None) -> None:
    """Train from a flat YAML, JSON or TOML file plus flags, as `staticlm-train` does."""
    arguments = parse_arguments(sys.argv[1:] if argv is None else argv)
    training_args = arguments.training_args
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    if training_args.should_log:
        # The default of training_args.log_level is passive, so we set log level at info here to have that default.
        transformers.utils.logging.set_verbosity_info()
    log_level = training_args.get_process_log_level()
    for name in ('staticlm', 'staticlm_research'):
        logging.getLogger(name).setLevel(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()
    train(arguments)


if __name__ == '__main__':
    main()
