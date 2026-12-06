import json
import logging
import time
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from staticlm.backend.onnx import OnnxBackend
from staticlm.backend.recurrent_onnx import RecurrentOnnxBackend
from staticlm.cli.arguments import EvalArguments
from staticlm.data import DataArguments, load_blocks, resolve_block_size
from staticlm.data_collator import PackedCausalLMCollator
from staticlm.evaluation import (
    EvaluationResult,
    NoBlocksError,
    PerBlockMetrics,
    Rows,
    causal_lm_metrics,
    continuation_metrics,
    evaluate_language_model,
    score_blocks,
    token_cross_entropy,
)
from staticlm.generator import GenerationBackend, StaticLMGenerator, TorchBackend
from staticlm.models.static_lm.configuration_static_lm import StaticLMConfig
from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM, require_packing_support

logger = logging.getLogger(__name__)


def _causal_lm_metrics(model: StaticLMForCausalLM, batch: torch.Tensor, args: EvalArguments) -> PerBlockMetrics:
    return causal_lm_metrics(model, batch)


def _lm_generation(
    model: StaticLMForCausalLM, evaluator: StaticLMForCausalLM, batch: torch.Tensor, args: EvalArguments
) -> PerBlockMetrics:
    prefix_length, max_new_tokens = args.prefix_length, args.max_new_tokens
    yield from continuation_metrics('gold', batch, batch, evaluator, prefix_length, max_new_tokens)
    for temperature in args.temperatures:
        # As in flow.py, each token is drawn from the full softmax (top_k=0 turns off transformers' default top_k=50),
        # and every row gets max_new_tokens of them: the reference runs on past a text's [SEP] into the next text, so a
        # row that stopped at the checkpoint's eos_token_id would be scored on padding.
        tokens = model.generate(
            batch[:, :prefix_length],
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_k=0,
            eos_token_id=None,
        )
        yield from continuation_metrics(
            f'sample_t{temperature}', tokens, batch, evaluator, prefix_length, max_new_tokens
        )


class ModelScoring(NamedTuple):
    """How `evaluate` scores a model class."""

    per_block_metrics: Callable[..., PerBlockMetrics]
    """The metrics of a batch of blocks, `(model, batch, args)`."""
    check_arguments: Callable[..., None] | None = None
    """Refuses `args` the class cannot be scored with, before the data is read."""


type Generators = Mapping[type[PreTrainedModel], Callable[..., PerBlockMetrics]]
type Metrics = Mapping[type[PreTrainedModel], ModelScoring]

GENERATORS: Generators = {StaticLMForCausalLM: _lm_generation}
"""Model class -> generation metrics `(model, evaluator, batch, args)`."""

METRICS: Metrics = {StaticLMForCausalLM: ModelScoring(_causal_lm_metrics)}
"""Model class -> how it is scored."""


def evaluate(
    args: EvalArguments, data_args: DataArguments, metrics: Metrics = METRICS, generators: Generators = GENERATORS
) -> EvaluationResult:
    """Score a trained model on the first blocks of the validation data and write the result as JSON.

    The blocks are cut from the validation split with the tokenizer saved with the model, as `staticlm train` cuts
    them, and scored with `staticlm.evaluation.evaluate_language_model`. See `docs/en/guides/training.md` for the
    schema.

    With `args.backend`, the model is loaded with `StaticLMGenerator.from_pretrained` and the blocks are scored by
    `_backend_metrics` instead: `args` get the check of `metrics[StaticLMForCausalLM]`, the class every backend runs,
    and `generators` do not apply. `decode_step_ms` has one value per batch, and a last batch smaller than the others
    is left out of it.

    Args:
        args: Model and metric settings.
        data_args: The validation data and its blocks.
        metrics: The model classes scored, with a check of `args` and the per-block metrics of each.
        generators: The model classes that generate with `evaluator_name_or_path`, with the metrics of the text.

    Returns:
        The result that was written to `args.output_file`.
    """
    if args.backend is not None:
        return _evaluate_backend(args.backend, args, data_args, metrics[StaticLMForCausalLM].check_arguments)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # StaticLMForCausalLM.from_pretrained refuses a masked language model's checkpoint by its weights.
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, device_map=device).eval()
    if type(model) not in metrics:
        scored = sorted(model_class.__name__ for model_class in metrics)
        raise ValueError(
            f'{args.model_name_or_path} loads as a {type(model).__name__}, but staticlm eval scores causal language '
            f'models: {scored}'
        )
    per_block_metrics, check_arguments = metrics[type(model)]
    if check_arguments is not None:
        check_arguments(args)
    block_size = resolve_block_size(
        data_args.block_size, getattr(model.config.get_text_config(), 'max_position_embeddings', None)
    )
    generation_metrics = None
    if args.evaluator_name_or_path is not None:
        if type(model) not in generators:
            raise ValueError(f'evaluator_name_or_path scores the text of language models, not {type(model).__name__}')
        evaluator = AutoModelForCausalLM.from_pretrained(args.evaluator_name_or_path, device_map=device).eval()
        if not isinstance(evaluator, StaticLMForCausalLM):
            raise ValueError(f'evaluator_name_or_path must hold a static_lm model, got {type(evaluator).__name__}')
        end = args.prefix_length + args.max_new_tokens
        evaluator_length = getattr(evaluator.config.get_text_config(), 'max_position_embeddings', None)
        if end > min(block_size, block_size if evaluator_length is None else evaluator_length):
            # The reference continuation comes from the same block, and the evaluator reads the whole of it.
            raise ValueError(
                f'prefix_length + max_new_tokens is {end}, but the blocks hold {block_size} tokens and the evaluator '
                f'has max_position_embeddings={evaluator_length}'
            )
        generation_metrics = partial(generators[type(model)], model, evaluator, args=args)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    data_collator = None
    if data_args.packing:  # evaluate_language_model checks these too, but only after the data is tokenized
        require_packing_support(model, StaticLMForCausalLM)
        if generation_metrics is not None:
            raise ValueError('generation continues one text from a block, which a packed row is not; unset packing')
        data_collator = PackedCausalLMCollator(tokenizer, data_args.packing_mask_document_starts)

    def block_metrics(batch: torch.Tensor) -> PerBlockMetrics:
        yield from per_block_metrics(model, batch, args)
        if generation_metrics is not None:
            yield from generation_metrics(batch)

    def score(dataset: Rows) -> EvaluationResult:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda' and args.bf16):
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

    Yields `ce` `(B,)`, defined as by `staticlm.evaluation.causal_lm_metrics`, and `decode_step_ms` `(1,)`, one value
    for the batch: the mean wall time of a `backend.logits` call over the steps after the first, whose contexts are 2
    to `T - 1` tokens. The first step, on an empty cache, is left out.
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
    yield 'decode_step_ms', torch.tensor([1000 * float(np.mean(seconds[1:]))])


THREAD_COUNTS: dict[type[GenerationBackend], Callable[[Any], int]] = {
    TorchBackend: lambda backend: torch.get_num_threads(),
    OnnxBackend: lambda backend: backend.session.get_session_options().intra_op_num_threads,
    RecurrentOnnxBackend: lambda backend: backend.sessions['step'].get_session_options().intra_op_num_threads,
}
"""Backend class -> the thread count a loaded backend runs with, which `staticlm eval --backend` records."""


def _evaluate_backend(
    backend: str,
    args: EvalArguments,
    data_args: DataArguments,
    check_arguments: Callable[..., None] | None,
) -> EvaluationResult:
    if data_args.packing:
        raise ValueError('backend scores blocks, not packed rows; unset packing')
    model_type = AutoConfig.from_pretrained(args.model_name_or_path).model_type
    if model_type != StaticLMConfig.model_type:
        raise ValueError(
            f'{args.model_name_or_path} holds a {model_type} model, but staticlm eval --backend scores '
            f'{StaticLMConfig.model_type} causal language models (StaticLMForCausalLM)'
        )
    if check_arguments is not None:
        check_arguments(args)
    settings = args.backend_settings()
    # Refuses a masked language model, and a generation config it does not apply, with its own message.
    generator = StaticLMGenerator.from_pretrained(args.model_name_or_path, backend=backend, model_kwargs=settings)
    block_size = resolve_block_size(data_args.block_size, generator.max_positions)
    if block_size < 3:
        raise ValueError(
            f'backend times the steps after the first of a block, so needs block_size 3 or more, got {block_size}'
        )

    batches = 0

    def batch_metrics(batch: dict[str, torch.Tensor]) -> PerBlockMetrics:
        nonlocal batches
        batches += 1
        # A last batch smaller than the others times fewer rows per step; the only batch is kept.
        smaller = batches > 1 and len(batch['input_ids']) < args.per_device_eval_batch_size
        for name, values in _backend_metrics(generator.backend, batch['input_ids']):
            if not (name == 'decode_step_ms' and smaller):
                yield name, values

    threads = THREAD_COUNTS.get(type(generator.backend))

    def score(dataset: Rows) -> EvaluationResult:
        result = score_blocks(
            dataset,
            batch_metrics,
            model_name_or_path=args.model_name_or_path,
            device=torch.device('cpu'),
            batch_size=args.per_device_eval_batch_size,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
        return result.model_copy(
            update={
                'backend': backend,
                'backend_settings': settings,
                'backend_batch_size': args.per_device_eval_batch_size,
                'backend_num_threads': None if threads is None else threads(generator.backend),
            }
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    return _score_and_write(score, args, data_args, tokenizer, block_size)


def _score_and_write(
    score: Callable[[Rows], EvaluationResult],
    args: EvalArguments,
    data_args: DataArguments,
    tokenizer: PreTrainedTokenizerBase,
    block_size: int,
) -> EvaluationResult:
    dataset = load_blocks(data_args, 'validation', tokenizer, block_size, data_args.max_eval_samples)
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
            'validation_blocks': data_args.validation_blocks,
            'join_token_blocks': data_args.join_token_blocks or None,
            'block_size': block_size,
            'packing_strategy': data_args.packing_strategy if data_args.packing else None,
        }
    )
    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(result.model_dump(mode='json'), indent=2))
    logger.info(json.dumps({name: round(m['mean'], 4) for name, m in result.metrics.items()}))
    return result
