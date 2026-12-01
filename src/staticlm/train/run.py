import logging
import sys
from functools import partial
from pathlib import Path
from typing import Any

import torch
import transformers
from datasets import Dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollator,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    default_data_collator,
    set_seed,
)

from staticlm.data.language_modeling import (
    TextDataset,
    first_blocks,
    load_raw_dataset,
    resolve_block_size,
    tokenize_into_blocks,
)
from staticlm.data.packing import PackedCausalLMCollator, PackedMaskedLMCollator
from staticlm.experimental import Backbone, ReScanConfig, SpanLM
from staticlm.models.static_lm.configuration_static_lm import StaticLMConfig
from staticlm.models.static_lm.modeling_static_lm import StaticLMHeadModel
from staticlm.models.static_table import TableSource, load_static_table
from staticlm.train.arguments import DataTrainingArguments, ModelArguments, ParsedArguments, parse_arguments
from staticlm.train.distributed import autotp_size, load_deepspeed_config
from staticlm.train.records import MetaField, RunRecordsCallback
from staticlm.train.tracking import TrackerExtra, check_trackers_installed
from staticlm.train.trainer import StaticLMTrainer

logger = logging.getLogger(__name__)

FINAL_DIR = 'final'
FIT_BLOCKS = 256
"""Training blocks handed to `fit_to_data` before training (256, as in the preliminary experiment)."""


def _check_known_keys(config: transformers.PreTrainedConfig, source: str) -> None:
    # The loader turns any key into an attribute, so a misspelled field would silently keep its default.
    unknown = config.to_dict().keys() - type(config)().to_dict().keys()
    if unknown:
        raise ValueError(f'{source} has keys that {type(config).__name__} lacks: {sorted(unknown)}')


def check_same_vocabulary(model_args: ModelArguments, rows: int, output_rows: int) -> None:
    """Raise `ValueError` unless the output static model has the vocabulary of the input one: as many rows, and a
    tokenizer that gives every token the same id."""
    if output_rows != rows:
        raise ValueError(
            f'{model_args.output_static_model_name_or_path} has {output_rows} rows, but '
            f'{model_args.static_model_name_or_path} has {rows}; the two tables must share one vocabulary'
        )
    vocabularies = [
        AutoTokenizer.from_pretrained(name, revision=revision).get_vocab()
        for name, revision in (
            (model_args.static_model_name_or_path, model_args.static_model_revision),
            (model_args.output_static_model_name_or_path, model_args.output_static_model_revision),
        )
    ]
    differing = sorted(
        t for t in vocabularies[0].keys() | vocabularies[1].keys() if len({v.get(t) for v in vocabularies}) > 1
    )
    if differing:
        raise ValueError(
            f'the tokenizers of {model_args.static_model_name_or_path} and {model_args.output_static_model_name_or_path} '
            f'give {len(differing)} tokens different ids, for example {differing[:5]}'
        )


def build_model(model_args: ModelArguments, mlm: bool) -> PreTrainedModel:
    """A new model holding the static table, from `config_name` (or the default config of `model_type`): the
    `AutoModelForMaskedLM` model with `mlm`, else the `AutoModelForCausalLM` one.

    The table sets the config's `vocab_size` and `embedding_size`; `config_overrides` applies on top of the config and
    `text_config_overrides` on top of a `static_lm` model's `text_config`. A `static_lm` config records where the table
    came from. A separate output table (`output_static_model_name_or_path`) sets `output_embedding_size` likewise.
    """
    table = load_static_table(
        TableSource.MODEL2VEC,
        model_args.static_model_name_or_path,
        model_args.static_table_random_seed,
        revision=model_args.static_model_revision,
    )
    output_table = None
    if model_args.output_static_model_name_or_path is not None:
        output_table = load_static_table(
            TableSource.MODEL2VEC,
            model_args.output_static_model_name_or_path,
            revision=model_args.output_static_model_revision,
        )
        check_same_vocabulary(model_args, len(table), len(output_table))
    elif model_args.output_static_model_revision is not None:
        raise ValueError('output_static_model_revision needs output_static_model_name_or_path')
    if model_args.config_name is not None:
        config = AutoConfig.from_pretrained(model_args.config_name)
        _check_known_keys(config, model_args.config_name)
        if isinstance(config, StaticLMConfig):
            _check_known_keys(config.get_text_config(), f'text_config of {model_args.config_name}')
    else:
        config = AutoConfig.for_model(model_args.model_type)
    if model_args.config_overrides is not None:
        config.update_from_string(model_args.config_overrides)
    if model_args.text_config_overrides is not None:
        if not isinstance(config, StaticLMConfig):
            raise ValueError(f'text_config_overrides needs a static_lm model, got model_type={config.model_type!r}')
        config.get_text_config().update_from_string(model_args.text_config_overrides)
    config.vocab_size, config.embedding_size = table.shape
    tables = {'static_table': table}
    if isinstance(config, StaticLMConfig):
        config.static_model_name_or_path = model_args.static_model_name_or_path
        config.static_model_revision = model_args.static_model_revision
        if output_table is not None:
            width = output_table.shape[1]
            if config.output_embedding_size not in (None, width):
                raise ValueError(
                    f'{model_args.output_static_model_name_or_path} has width {width}, but the model config states '
                    f'output_embedding_size={config.output_embedding_size}'
                )
            config.output_embedding_size = width
            config.output_static_model_name_or_path = model_args.output_static_model_name_or_path
            config.output_static_model_revision = model_args.output_static_model_revision
            tables['output_static_table'] = output_table
        elif config.output_embedding_size is not None:
            raise ValueError(
                f'the model config states output_embedding_size={config.output_embedding_size}, a separate output '
                'table, but output_static_model_name_or_path is not set'
            )
    elif output_table is not None:
        raise ValueError(
            f'output_static_model_name_or_path needs a static_lm model, got model_type={config.model_type!r}'
        )
    config.validate()
    auto_class = AutoModelForMaskedLM if mlm else AutoModelForCausalLM
    model: PreTrainedModel = auto_class.from_config(config, **tables)
    return model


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


def fit_sample(train_dataset: TextDataset, seed: int) -> torch.Tensor:
    """`(FIT_BLOCKS, block_size)` training blocks drawn with `seed`; with `streaming`, through a shuffle buffer of
    1,000 blocks from the start of the stream."""
    if isinstance(train_dataset, Dataset):
        shuffled = train_dataset.shuffle(seed=seed, keep_in_memory=True)
    else:
        shuffled = train_dataset.shuffle(seed=seed)
    return torch.tensor([block['input_ids'] for block in shuffled.take(FIT_BLOCKS)])


def build_collator(tokenizer: PreTrainedTokenizerBase, data_args: DataTrainingArguments) -> DataCollator:
    """The collator of the blocks, or of the packed rows with `packing`."""
    if data_args.packing:
        if data_args.mlm:
            return PackedMaskedLMCollator(tokenizer, data_args.mlm_probability)
        return PackedCausalLMCollator(tokenizer, data_args.packing_mask_document_starts)
    if data_args.mlm:
        # The blocks hold no special_tokens_mask, so the collator finds [CLS], [SEP], [UNK] and the other special
        # tokens through the tokenizer and never masks them. run_mlm.py keeps the tokenizer's special_tokens_mask,
        # which marks only the [CLS] and [SEP] it adds, so [UNK] and a [MASK] written in the text could be masked.
        return DataCollatorForLanguageModeling(tokenizer, mlm=True, mlm_probability=data_args.mlm_probability)
    return default_data_collator


def build_trainer(arguments: ParsedArguments) -> StaticLMTrainer:
    """Build the model, datasets and trainer described by `arguments`.

    Returns:
        A trainer ready for `train()`.
    """
    model_args, data_args, args, given = arguments
    assert isinstance(args.report_to, list)  # resolved by __post_init__
    check_trackers_installed(args.report_to)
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
    block_size = resolve_block_size(
        data_args.block_size,
        model.config.get_text_config().max_position_embeddings,
        model.config.span_length if isinstance(model, SpanLM) else 1,
    )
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
    trainer = StaticLMTrainer(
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
    if args.save_run_records:
        trainer.add_callback(
            RunRecordsCallback(
                given,
                args.run_records_environment,
                [MetaField(section) for section in args.run_records_exclude],
                args.run_records_max_patch_bytes,
                trackers=trainer.callback_handler.callbacks,
                tracker_extras=[TrackerExtra(extra) for extra in args.tracker_extra_run_meta],
            )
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
    """`staticlm-train [CONFIG_FILE] [--flag value ...]`: train from a flat YAML, JSON or TOML file plus flags."""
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
    logging.getLogger('staticlm').setLevel(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()
    train(arguments)
