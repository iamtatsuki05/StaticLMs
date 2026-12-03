import contextlib
import json
import logging
import time
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from staticlm.cli.arguments import EvalArguments
from staticlm.data import (
    DataArguments,
    first_blocks,
    load_raw_dataset,
    resolve_block_size,
    tokenize_into_blocks,
)
from staticlm.data_collator import PackedCausalLMCollator
from staticlm.evaluation import (
    EvaluationResult,
    NoBlocksError,
    PerBlockMetrics,
    Rows,
    _score_blocks,
    causal_lm_metrics,
    continuation_metrics,
    evaluate_language_model,
    token_cross_entropy,
)
from staticlm.generator import GenerationBackend, StaticLMGenerator
from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM

logger = logging.getLogger(__name__)


def _autocast(device: torch.device, bf16: bool) -> contextlib.AbstractContextManager[Any]:
    if device.type == 'cuda' and bf16:
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _causal_lm_metrics(model: StaticLMForCausalLM, batch: torch.Tensor, args: EvalArguments) -> PerBlockMetrics:
    return causal_lm_metrics(model, batch)


def _lm_generation(
    model: StaticLMForCausalLM, evaluator: StaticLMForCausalLM, batch: torch.Tensor, args: EvalArguments
) -> PerBlockMetrics:
    prefix_length, max_new_tokens = args.prefix_length, args.max_new_tokens
    yield from continuation_metrics('gold', batch, batch, evaluator, prefix_length, max_new_tokens)
    for temperature in args.temperatures:
        # top_k=0 turns off transformers' default top_k=50, so each token is drawn from the full softmax as in flow.py.
        tokens = model.generate(
            batch[:, :prefix_length],
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_k=0,
        )
        yield from continuation_metrics(
            f'sample_t{temperature}', tokens, batch, evaluator, prefix_length, max_new_tokens
        )


type Generators = Mapping[type[PreTrainedModel], Callable[..., PerBlockMetrics]]
type Metrics = Mapping[type[PreTrainedModel], tuple[Callable[..., None], Callable[..., PerBlockMetrics]]]

GENERATORS: Generators = {StaticLMForCausalLM: _lm_generation}
"""Model class -> generation metrics `(model, evaluator, batch, args)`."""

METRICS: Metrics = {StaticLMForCausalLM: (lambda args: None, _causal_lm_metrics)}
"""Model class -> (check of the arguments, per-block metrics `(model, batch, args)`)."""


def evaluate(
    args: EvalArguments, data_args: DataArguments, metrics: Metrics = METRICS, generators: Generators = GENERATORS
) -> EvaluationResult:
    """Score a trained model on the first blocks of the validation data and write the result as JSON.

    The blocks are cut from the validation split with the tokenizer saved with the model, as `staticlm train` cuts
    them, and scored with `staticlm.evaluation.evaluate_language_model`. See `docs/en/guides/training.md` for the
    schema.

    With `args.backend`, the model is loaded with `StaticLMGenerator.from_pretrained` and the blocks are scored by
    `_backend_metrics` instead: `args` get the check of `metrics[StaticLMForCausalLM]`, the class every backend runs,
    and `generators` do not apply.

    Args:
        args: Model and metric settings.
        data_args: The validation data and its blocks.
        metrics: The model classes scored, with a check of `args` and the per-block metrics of each.
        generators: The model classes that generate with `evaluator_name_or_path`, with the metrics of the text.

    Returns:
        The result that was written to `args.output_file`.
    """
    if args.backend is not None:
        check_arguments, _ = metrics[StaticLMForCausalLM]
        check_arguments(args)
        return _evaluate_backend(args.backend, args, data_args)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # StaticLMForCausalLM.from_pretrained refuses a masked language model's checkpoint by its weights.
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, device_map=device).eval()
    if type(model) not in metrics:
        scored = sorted(model_class.__name__ for model_class in metrics)
        raise ValueError(
            f'{args.model_name_or_path} loads as a {type(model).__name__}, but staticlm eval scores causal language '
            f'models: {scored}'
        )
    check_arguments, per_block_metrics = metrics[type(model)]
    check_arguments(args)
    block_size = resolve_block_size(data_args.block_size, model.config.get_text_config().max_position_embeddings)
    generation_metrics = None
    if args.evaluator_name_or_path is not None:
        if type(model) not in generators:
            raise ValueError(f'evaluator_name_or_path scores the text of language models, not {type(model).__name__}')
        evaluator = AutoModelForCausalLM.from_pretrained(args.evaluator_name_or_path, device_map=device).eval()
        if not isinstance(evaluator, StaticLMForCausalLM):
            raise ValueError(f'evaluator_name_or_path must hold a static_lm model, got {type(evaluator).__name__}')
        end = args.prefix_length + args.max_new_tokens
        evaluator_length = evaluator.config.get_text_config().max_position_embeddings
        if end > min(block_size, evaluator_length):
            # The reference continuation comes from the same block, and the evaluator reads the whole of it.
            raise ValueError(
                f'prefix_length + max_new_tokens is {end}, but the blocks hold {block_size} tokens and the evaluator '
                f'has max_position_embeddings={evaluator_length}'
            )
        generation_metrics = partial(generators[type(model)], model, evaluator, args=args)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    data_collator = None
    if data_args.packing:  # evaluate_language_model checks these too, but only after the data is tokenized
        if type(model) is not StaticLMForCausalLM:
            raise ValueError(f'packing supports static_lm models, not {type(model).__name__}')
        model.model.check_packing()
        if generation_metrics is not None:
            raise ValueError('generation continues one text from a block, which a packed row is not; unset packing')
        data_collator = PackedCausalLMCollator(tokenizer, data_args.packing_mask_document_starts)

    def block_metrics(batch: torch.Tensor) -> PerBlockMetrics:
        yield from per_block_metrics(model, batch, args)
        if generation_metrics is not None:
            yield from generation_metrics(batch)

    def score(dataset: Rows) -> EvaluationResult:
        with _autocast(device, args.bf16):
            return evaluate_language_model(
                model,
                dataset,
                batch_size=args.per_device_eval_batch_size,
                bootstrap_samples=args.bootstrap_samples,
                seed=args.seed,
                data_collator=data_collator,
                metrics=None if data_args.packing else block_metrics,
            )

    return _score_and_write(score, args, data_args, tokenizer, block_size)


def _backend_metrics(backend: GenerationBackend, input_ids: torch.Tensor) -> PerBlockMetrics:
    """The metrics of blocks `(B, T)` scored by `backend`, fed one token at a time with its cache as
    `StaticLMGenerator` feeds it, the next token being the block's own.

    Yields `ce`, defined as by `staticlm.evaluation.causal_lm_metrics`, and `decode_step_ms`: the mean wall time of a
    `backend.logits` call of the batch over the steps after the first, whose contexts are 2 to `T - 1` tokens. The
    first step, on an empty cache, is left out. The time is per batch, the same for every block of it.
    """
    ids = input_ids.numpy()
    batch, length = ids.shape
    backend.reset()
    losses = torch.zeros(batch)
    seconds = []
    for t in range(length - 1):
        start = time.perf_counter()
        scores = backend.logits(ids[:, t : t + 1], np.full((batch, 1), t, dtype=np.int64))
        seconds.append(time.perf_counter() - start)
        losses += token_cross_entropy(torch.from_numpy(scores)[:, None], input_ids[:, t + 1 : t + 2])[:, 0]
    yield 'ce', losses / (length - 1)
    yield 'decode_step_ms', torch.full((batch,), 1000 * float(np.mean(seconds[1:])))


def _evaluate_backend(backend: str, args: EvalArguments, data_args: DataArguments) -> EvaluationResult:
    if data_args.packing:
        raise ValueError('backend scores blocks, not packed rows; unset packing')
    settings = args.backend_settings()
    # Refuses a masked language model, and a generation config it does not apply, with its own message.
    generator = StaticLMGenerator.from_pretrained(args.model_name_or_path, backend=backend, model_kwargs=settings)
    block_size = resolve_block_size(data_args.block_size, generator.max_positions)
    if block_size < 3:
        raise ValueError(
            f'backend times the steps after the first of a block, so needs block_size 3 or more, got {block_size}'
        )

    def score(dataset: Rows) -> EvaluationResult:
        result = _score_blocks(
            dataset,
            lambda batch: _backend_metrics(generator.backend, batch['input_ids']),
            model_name_or_path=args.model_name_or_path,
            device=torch.device('cpu'),
            batch_size=args.per_device_eval_batch_size,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
        return result.model_copy(update={'backend': backend, 'backend_settings': settings})

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    return _score_and_write(score, args, data_args, tokenizer, block_size)


def _score_and_write(
    score: Callable[[Rows], EvaluationResult],
    args: EvalArguments,
    data_args: DataArguments,
    tokenizer: PreTrainedTokenizerBase,
    block_size: int,
) -> EvaluationResult:
    raw = load_raw_dataset(data_args, 'validation')
    dataset = first_blocks(
        tokenize_into_blocks(raw, tokenizer, block_size, data_args, labels=False), data_args.max_eval_samples
    )
    try:
        result = score(dataset)
    except NoBlocksError as error:
        raise ValueError(f'the validation data holds no block of {block_size} tokens') from error
    result = EvaluationResult.model_validate(
        result.model_dump()
        | {
            'dataset_name': data_args.dataset_name,
            'dataset_config_name': data_args.dataset_config_name,
            'validation_file': data_args.validation_file,
            'block_size': block_size,
            'packing_strategy': data_args.packing_strategy if data_args.packing else None,
        }
    )
    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(result.model_dump(mode='json'), indent=2))
    logger.info(json.dumps({name: round(m['mean'], 4) for name, m in result.metrics.items()}))
    return result
