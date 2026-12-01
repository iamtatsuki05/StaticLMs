import contextlib
import json
import logging
import sys
from collections.abc import Callable
from functools import partial
from itertools import chain
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, default_data_collator

from staticlm.data.language_modeling import (
    DataArguments,
    first_blocks,
    load_raw_dataset,
    resolve_block_size,
    tokenize_into_blocks,
)
from staticlm.data.packing import PackedCausalLMCollator
from staticlm.eval.arguments import EvalArguments, parse_arguments
from staticlm.eval.metrics import PerBlockMetrics, bootstrap_interval, continuation_metrics, token_cross_entropy
from staticlm.experimental.evaluation import flow_generation, rescan_metrics, span_metrics
from staticlm.experimental.rescan.modeling_rescan import ReScanDecoder
from staticlm.experimental.span_lm.modeling_span_lm import SpanLM
from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM

logger = logging.getLogger(__name__)


def _autocast(device: torch.device, bf16: bool) -> contextlib.AbstractContextManager[Any]:
    if device.type == 'cuda' and bf16:
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _check_decoder_options(args: EvalArguments) -> None:
    if args.noise_ratios or args.greedy:
        raise ValueError(
            'noise_ratios and greedy score the ReScan decoder from its sentence vector; a language model has none. '
            'Set noise_ratios: [] and greedy: false'
        )


def _causal_lm_metrics(model: StaticLMForCausalLM, batch: torch.Tensor, args: EvalArguments) -> PerBlockMetrics:
    # `logits[:, t]` predicts token `t + 1`, so the first token of each block is not scored.
    logits = model(batch).logits
    assert logits is not None
    yield 'ce', token_cross_entropy(logits[:, :-1], batch[:, 1:]).mean(dim=1)


def _packed_causal_lm_metrics(model: StaticLMForCausalLM, batch: dict[str, torch.Tensor]) -> PerBlockMetrics:
    """`ce` of each packed row that has a scored token (`_scored_rows`): the mean over the tokens its `labels` score,
    each predicted within its own text."""
    logits = model(batch['input_ids'], document_ids=batch['document_ids']).logits
    assert logits is not None
    labels = batch['labels'][:, 1:]
    scored = labels != -100
    losses = token_cross_entropy(logits[:, :-1], labels)  # 0 at the labels -100
    rows = _scored_rows(batch)
    yield 'ce', losses.sum(dim=1)[rows] / scored.sum(dim=1)[rows]


def _scored_rows(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    # A row of one-token texts, whose only tokens start a text, has no scored token and no mean.
    return (batch['labels'][:, 1:] != -100).any(dim=1)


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


GENERATORS: dict[type[PreTrainedModel], Callable[..., PerBlockMetrics]] = {
    StaticLMForCausalLM: _lm_generation,
    SpanLM: flow_generation,
}
"""Model class -> generation metrics `(model, evaluator, batch, args)`."""


# Model class -> (check of the arguments, per-block metrics `(model, batch, args)`).
METRICS: dict[type[PreTrainedModel], tuple[Callable[[EvalArguments], None], Callable[..., PerBlockMetrics]]] = {
    ReScanDecoder: (lambda args: None, rescan_metrics),
    StaticLMForCausalLM: (_check_decoder_options, _causal_lm_metrics),
    SpanLM: (_check_decoder_options, span_metrics),
}


@torch.no_grad()
def evaluate(args: EvalArguments, data_args: DataArguments) -> dict[str, Any]:
    """Score a trained model on the first blocks of the validation data and write the result as JSON.

    The blocks are cut from the validation split with the tokenizer saved with the model, as `staticlm-train` cuts
    them. Every metric is computed per block and reported as the mean over blocks with a 95% bootstrap interval. See
    `docs/training.md` for the schema.

    Args:
        args: Model and metric settings.
        data_args: The validation data and its blocks.

    Returns:
        The result that was written to `args.output_file`.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    config = AutoConfig.from_pretrained(args.model_name_or_path)
    scored = sorted(model_class.__name__ for model_class in METRICS)
    # AutoModelForCausalLM would load a masked language model's checkpoint into StaticLMForCausalLM with a warning,
    # dropping its head, and the metrics would mean nothing.
    if not set(config.architectures or []) & set(scored):
        raise ValueError(
            f'{args.model_name_or_path} holds a {config.architectures} checkpoint, but staticlm-eval scores causal '
            f'language models: {scored}'
        )
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, config=config, device_map=device).eval()
    check_arguments, per_block_metrics = METRICS[type(model)]
    check_arguments(args)
    block_size = resolve_block_size(
        data_args.block_size,
        model.config.get_text_config().max_position_embeddings,
        model.config.span_length if isinstance(model, SpanLM) else 1,
    )
    generation_metrics = None
    if args.evaluator_name_or_path is not None:
        if type(model) not in GENERATORS:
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
        generation_metrics = partial(GENERATORS[type(model)], model, evaluator, args=args)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    collate_fn: Callable[..., dict[str, torch.Tensor]] = default_data_collator
    if data_args.packing:
        if type(model) is not StaticLMForCausalLM:
            raise ValueError(f'packing supports static_lm models, not {type(model).__name__}')
        model.model.check_packing()
        if generation_metrics is not None:
            raise ValueError('generation continues one text from a block, which a packed row is not; unset packing')
        collate_fn = PackedCausalLMCollator(tokenizer, data_args.packing_mask_document_starts)
    raw = load_raw_dataset(data_args, 'validation')
    dataset = first_blocks(
        tokenize_into_blocks(raw, tokenizer, block_size, data_args, labels=False), data_args.max_eval_samples
    )
    num_blocks = 0
    per_block: dict[str, list[torch.Tensor]] = {}
    for batch in DataLoader(dataset, batch_size=args.per_device_eval_batch_size, collate_fn=collate_fn):
        batch = {name: values.to(device) for name, values in batch.items()}
        input_ids = batch['input_ids']
        num_blocks += int(_scored_rows(batch).sum()) if data_args.packing else len(input_ids)
        with _autocast(device, args.bf16):
            if data_args.packing:
                metrics_of_batch = _packed_causal_lm_metrics(model, batch)
            else:
                metrics_of_batch = per_block_metrics(model, input_ids, args)
            if generation_metrics is not None:
                metrics_of_batch = chain(metrics_of_batch, generation_metrics(input_ids))
            for name, values in metrics_of_batch:
                per_block.setdefault(name, []).append(values.float().cpu())
    if not num_blocks:
        raise ValueError(f'the validation data holds no block of {block_size} tokens')
    metrics = {
        name: bootstrap_interval(torch.cat(chunks).numpy(), args.bootstrap_samples, args.seed)
        for name, chunks in per_block.items()
    }
    result = {
        'model_name_or_path': args.model_name_or_path,
        'dataset_name': data_args.dataset_name,
        'dataset_config_name': data_args.dataset_config_name,
        'validation_file': data_args.validation_file,
        'num_blocks': num_blocks,
        'block_size': block_size,
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        'metrics': metrics,
    }
    if data_args.packing:
        # Packed rows are scored within each text, so their ce is not comparable with that of blocks.
        result['packing_strategy'] = data_args.packing_strategy
        result['packing_mask_document_starts'] = data_args.packing_mask_document_starts
    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(result, indent=2))
    logger.info(json.dumps({name: round(m['mean'], 4) for name, m in metrics.items()}))
    return result


def main(argv: list[str] | None = None) -> None:
    """`staticlm-eval [CONFIG_FILE] [--flag value ...]`: evaluate from a flat YAML, JSON or TOML file plus flags."""
    args, data_args = parse_arguments(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logging.getLogger('staticlm').setLevel(logging.INFO)
    evaluate(args, data_args)
