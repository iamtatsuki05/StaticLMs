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
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel

from staticlm.data.window_dataset import ContiguousWindowDataset
from staticlm.eval.arguments import EvalArguments, parse_arguments
from staticlm.eval.metrics import PerWindowMetrics, bootstrap_interval, continuation_metrics, token_cross_entropy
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


def _causal_lm_metrics(model: StaticLMForCausalLM, batch: torch.Tensor, args: EvalArguments) -> PerWindowMetrics:
    # `logits[:, t]` predicts token `t + 1`, so the first token of each window is not scored.
    logits = model(batch).logits
    assert logits is not None
    yield 'ce', token_cross_entropy(logits[:, :-1], batch[:, 1:]).mean(dim=1)


def _lm_generation(
    model: StaticLMForCausalLM, evaluator: StaticLMForCausalLM, batch: torch.Tensor, args: EvalArguments
) -> PerWindowMetrics:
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


GENERATORS: dict[type[PreTrainedModel], Callable[..., PerWindowMetrics]] = {
    StaticLMForCausalLM: _lm_generation,
    SpanLM: flow_generation,
}
"""Model class -> generation metrics `(model, evaluator, batch, args)`."""


# Model class -> (check of the arguments, per-window metrics `(model, batch, args)`).
METRICS: dict[type[PreTrainedModel], tuple[Callable[[EvalArguments], None], Callable[..., PerWindowMetrics]]] = {
    ReScanDecoder: (lambda args: None, rescan_metrics),
    StaticLMForCausalLM: (_check_decoder_options, _causal_lm_metrics),
    SpanLM: (_check_decoder_options, span_metrics),
}


@torch.no_grad()
def evaluate(args: EvalArguments) -> dict[str, Any]:
    """Score a trained model on contiguous windows and write the result as JSON.

    Every metric is computed per window and reported as the mean over windows with a 95%
    bootstrap interval. See `docs/training.md` for the schema.

    Args:
        args: Settings.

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
    check_arguments, per_window_metrics = METRICS[type(model)]
    check_arguments(args)
    length = model.config.get_text_config().max_position_embeddings
    generation_metrics = None
    if args.evaluator_name_or_path is not None:
        if type(model) not in GENERATORS:
            raise ValueError(f'evaluator_name_or_path scores the text of language models, not {type(model).__name__}')
        evaluator = AutoModelForCausalLM.from_pretrained(args.evaluator_name_or_path, device_map=device).eval()
        if not isinstance(evaluator, StaticLMForCausalLM):
            raise ValueError(f'evaluator_name_or_path must hold a static_lm model, got {type(evaluator).__name__}')
        end = args.prefix_length + args.max_new_tokens
        evaluator_length = evaluator.config.get_text_config().max_position_embeddings
        if end > min(length, evaluator_length):
            # The reference continuation comes from the same window, and the evaluator reads the whole of it.
            raise ValueError(
                f'prefix_length + max_new_tokens is {end}, but the windows hold {length} tokens and the evaluator '
                f'has max_position_embeddings={evaluator_length}'
            )
        generation_metrics = partial(GENERATORS[type(model)], model, evaluator, args=args)
    dataset = ContiguousWindowDataset(args.validation_file, length, args.max_eval_samples)
    per_window: dict[str, list[torch.Tensor]] = {}
    for batch in DataLoader(dataset, batch_size=args.per_device_eval_batch_size):
        input_ids = batch['input_ids'].to(device)
        with _autocast(device, args.bf16):
            metrics_of_batch = per_window_metrics(model, input_ids, args)
            if generation_metrics is not None:
                metrics_of_batch = chain(metrics_of_batch, generation_metrics(input_ids))
            for name, values in metrics_of_batch:
                per_window.setdefault(name, []).append(values.float().cpu())
    metrics = {
        name: bootstrap_interval(torch.cat(chunks).numpy(), args.bootstrap_samples, args.seed)
        for name, chunks in per_window.items()
    }
    result = {
        'model_name_or_path': args.model_name_or_path,
        'validation_file': args.validation_file,
        'num_windows': len(dataset),
        'window_length': length,
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        'metrics': metrics,
    }
    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(result, indent=2))
    logger.info(json.dumps({name: round(m['mean'], 4) for name, m in metrics.items()}))
    return result


def main(argv: list[str] | None = None) -> None:
    """`staticlm-eval [CONFIG_FILE] [--flag value ...]`: evaluate from a flat YAML/JSON file plus flags."""
    args = parse_arguments(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logging.getLogger('staticlm').setLevel(logging.INFO)
    evaluate(args)
