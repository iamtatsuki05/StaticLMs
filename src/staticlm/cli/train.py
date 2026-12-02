import logging
import sys
from functools import partial
from pathlib import Path

import transformers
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

from staticlm.cli.arguments import (
    ArgumentsError,
    DataTrainingArguments,
    ModelArguments,
    ParsedArguments,
    parse_arguments,
)
from staticlm.data import (
    first_blocks,
    load_raw_dataset,
    resolve_block_size,
    tokenize_into_blocks,
)
from staticlm.data_collator import PackedCausalLMCollator, PackedMaskedLMCollator
from staticlm.models.static_lm.configuration_static_lm import StaticLMConfig, check_known_keys
from staticlm.models.static_lm.modeling_static_lm import (
    StaticLMForCausalLM,
    StaticLMForMaskedLM,
    StaticLMHeadModel,
    StaticLMPreTrainedModel,
)
from staticlm.static_table import load_static_table
from staticlm.trainer import StaticLMTrainer

logger = logging.getLogger(__name__)


def build_model(model_args: ModelArguments, mlm: bool) -> PreTrainedModel:
    """A new model holding the static table, from `config_name` (or the default config of `model_type`): the
    `AutoModelForMaskedLM` model with `mlm`, else the `AutoModelForCausalLM` one.

    `config_overrides` applies on top of the config and `text_config_overrides` on top of a `static_lm` model's
    `text_config`. A `static_lm` model is built with `from_model2vec`, which reads the tables, sets the sizes and
    records where the tables came from. Another model type, such as a research model, gets the table's
    `vocab_size` and `embedding_size` and the table alone.
    """
    if model_args.output_static_model_revision is not None and model_args.output_static_model_name_or_path is None:
        raise ValueError('output_static_model_revision needs output_static_model_name_or_path')
    if model_args.config_name is not None:
        config = AutoConfig.from_pretrained(model_args.config_name)
        check_known_keys(type(config), config.to_dict(), model_args.config_name)
        if isinstance(config, StaticLMConfig):
            text_config = config.get_text_config()
            check_known_keys(type(text_config), text_config.to_dict(), f'text_config of {model_args.config_name}')
    else:
        config = AutoConfig.for_model(model_args.model_type)
    if model_args.config_overrides is not None:
        config.update_from_string(model_args.config_overrides)
    if model_args.text_config_overrides is not None:
        if not isinstance(config, StaticLMConfig):
            raise ValueError(f'text_config_overrides needs a static_lm model, got model_type={config.model_type!r}')
        config.get_text_config().update_from_string(model_args.text_config_overrides)
    if isinstance(config, StaticLMConfig):
        if config.output_embedding_size is not None and model_args.output_static_model_name_or_path is None:
            raise ValueError(
                f'the model config states output_embedding_size={config.output_embedding_size}, a separate output '
                'table, but output_static_model_name_or_path is not set'
            )
        model_class = StaticLMForMaskedLM if mlm else StaticLMForCausalLM
        return model_class.from_model2vec(
            model_args.static_model_name_or_path,
            revision=model_args.static_model_revision,
            output_model_name_or_path=model_args.output_static_model_name_or_path,
            output_revision=model_args.output_static_model_revision,
            random_seed=model_args.static_table_random_seed,
            config=config,
        )
    if model_args.output_static_model_name_or_path is not None:
        raise ValueError(
            f'output_static_model_name_or_path needs a static_lm model, got model_type={config.model_type!r}'
        )
    table = load_static_table(
        model_args.static_model_name_or_path,
        revision=model_args.static_model_revision,
        random_seed=model_args.static_table_random_seed,
    )
    config.vocab_size, config.embedding_size = table.shape
    config.validate()
    auto_class = AutoModelForMaskedLM if mlm else AutoModelForCausalLM
    model: PreTrainedModel = auto_class.from_config(config, static_table=table)
    return model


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


def log_output_cost(model: PreTrainedModel) -> None:
    """Log what the output layer of a `static_lm` model costs (`StaticLMHeadModel.output_cost`), or that it has no
    `cost()`, as an output layer registered outside staticlm may not."""
    if not isinstance(model, StaticLMHeadModel):
        return
    try:
        logger.info(f'output layer: {model.output_cost()}')
    except NotImplementedError:
        logger.info(f'output layer: {type(model.lm_head).__name__} has no cost()')


def build_trainer(arguments: ParsedArguments) -> StaticLMTrainer:
    """Build the model, datasets and trainer described by `arguments`.

    Returns:
        A trainer ready for `train()`.
    """
    model_args, data_args, args = arguments
    set_seed(args.seed)
    model = build_model(model_args, data_args.mlm)
    if data_args.packing:
        if not isinstance(model, StaticLMHeadModel):
            raise ValueError(f'packing supports static_lm models, not model_type={model.config.model_type!r}')
        model.model.check_packing()  # before tokenizing, not at the first step
    num_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'{model.config.model_type}: {num_parameters} trainable parameters')
    log_output_cost(model)
    # A static_lm model records the commit its table was read at; its tokenizer is read there too.
    revision = getattr(model.config, 'static_model_revision', model_args.static_model_revision)
    tokenizer = AutoTokenizer.from_pretrained(model_args.static_model_name_or_path, revision=revision)
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError(
            f'the tokenizer of {model_args.static_model_name_or_path} has {len(tokenizer)} tokens, but its static '
            f'table has {model.config.vocab_size} rows; the two must cover one vocabulary'
        )
    if data_args.add_special_tokens and model.can_generate():
        # Every text of the training data ends in [SEP], so generate stops where the model writes one.
        model.generation_config.eos_token_id = tokenizer.sep_token_id
    # Before tokenizing, so that a packed collator stops a tokenizer without a pad token at once.
    data_collator = build_collator(tokenizer, data_args)
    block_size = resolve_block_size(data_args.block_size, model.config.get_text_config().max_position_embeddings)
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
        card_datasets=card_datasets(data_args),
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


def card_datasets(data_args: DataTrainingArguments) -> list[str] | None:
    """The training dataset for the model card: `dataset_name` when it names a Hub dataset. A local directory is left
    out, since a push would publish the card."""
    dataset = data_args.dataset_name
    return None if dataset is None or Path(dataset).exists() else [dataset]


def save_final_model(trainer: StaticLMTrainer) -> Path:
    """Save the trained model and its tokenizer at the root of `output_dir`, as `run_clm.py` does, with the model
    card of a staticlm model (`StaticLMTrainer.create_model_card`).

    With `push_to_hub`, `save_model` uploads `output_dir` after `Trainer.push_to_hub` writes the card, the same card
    as the one written here. A research model gets no card: the Trainer's card for it would name its config file, a
    local path, as the base model.

    Returns:
        `output_dir`.
    """
    trainer.save_model()
    if isinstance(trainer.model, StaticLMPreTrainedModel):
        trainer.create_model_card()
    output_dir = trainer.args.output_dir
    assert output_dir is not None  # TrainingArguments fills in a default
    logger.info(f'Saved model to {output_dir}')
    return Path(output_dir)


def train(arguments: ParsedArguments) -> Path:
    """Train a model and save it, with its tokenizer and model card, at the root of `output_dir`.

    Returns:
        `output_dir`, the directory of the saved model.
    """
    trainer = build_trainer(arguments)
    trainer.train(resume_from_checkpoint=trainer.args.resume_from_checkpoint)
    return save_final_model(trainer)


def main(argv: list[str] | None = None) -> None:
    """`staticlm-train [CONFIG_FILE] [--flag value ...]`: train from a flat YAML, JSON or TOML file plus flags."""
    try:
        arguments = parse_arguments(sys.argv[1:] if argv is None else argv)
    except ArgumentsError as error:
        sys.exit(f'error: {error}')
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
