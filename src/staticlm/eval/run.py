import contextlib
import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import fire
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import DataLoader
from transformers import AutoModel

from staticlm.common.utils.cli_utils import load_cli_config
from staticlm.common.utils.logging_utils import configure_cli_logging
from staticlm.data.window_dataset import ContiguousWindowDataset
from staticlm.eval.metrics import bag_overlap, bigram_overlap, bootstrap_interval, quarter_means, token_cross_entropy
from staticlm.model.base import StaticTableModel
from staticlm.model.configuration_span_lm import REGRESSED_PLANS
from staticlm.model.modeling_rescan import ReScanDecoder
from staticlm.model.modeling_span_lm import SpanLM
from staticlm.model.modeling_static_lm import StaticLM

logger = logging.getLogger(__name__)


class EvalArguments(BaseModel):
    """Settings for `evaluate`.

    Attributes:
        model_path: Directory written by `save_pretrained`, or a Hub id.
        eval_file: `.bin` token file. Windows of `max_positions` tokens are taken from its start.
        output_file: Where to write the JSON result.
        max_windows: Number of windows to score.
        batch_size: Windows per forward pass.
        bf16: Run under bfloat16 autocast on CUDA. Ignored on CPU.
        noise_ratios: For each ratio, also score with noise of that relative length on the sentence vector. ReScan
            decoder only; must be empty for the language models.
        greedy: Also decode greedily from the true sentence vector and score word overlap. ReScan decoder only;
            must be false for the language models.
        bootstrap_samples: Resamples for the confidence intervals.
        seed: Seed for the noise and the bootstrap.
    """

    model_config = ConfigDict(extra='forbid')

    model_path: str
    eval_file: Path
    output_file: Path
    max_windows: int = Field(4000, ge=1)
    batch_size: int = Field(256, ge=1)
    bf16: bool = True
    noise_ratios: list[float] = [0.2, 0.5]
    greedy: bool = True
    bootstrap_samples: int = Field(1000, ge=1)
    seed: int = 0


def _autocast(device: torch.device, bf16: bool) -> contextlib.AbstractContextManager[Any]:
    if device.type == 'cuda' and bf16:
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _token_ce(model: ReScanDecoder, batch: torch.Tensor, noise_std: float = 0.0) -> torch.Tensor:
    logits = model(batch, noise_std=noise_std).logits
    assert logits is not None
    return token_cross_entropy(logits, batch)


PerWindowMetrics = Iterator[tuple[str, torch.Tensor]]


def _rescan_metrics(model: ReScanDecoder, batch: torch.Tensor, args: EvalArguments) -> PerWindowMetrics:
    ce = _token_ce(model, batch)
    yield 'ce', ce.mean(dim=1)
    for i, quarter in enumerate(quarter_means(ce)):
        yield f'ce_q{i}', quarter
    for ratio in args.noise_ratios:
        yield f'ce_noise{ratio}', _token_ce(model, batch, ratio).mean(dim=1)
    if args.greedy:
        generated = model.generate(model.sentence_embedding(batch), batch.shape[1])
        yield 'gen_bag_overlap', bag_overlap(generated, batch)
        yield 'gen_bigram_overlap', bigram_overlap(generated, batch)


def _check_decoder_options(args: EvalArguments) -> None:
    if args.noise_ratios or args.greedy:
        raise ValueError(
            'noise_ratios and greedy score the ReScan decoder from its sentence vector; a language model has none. '
            'Set noise_ratios: [] and greedy: false'
        )


def _lm_metrics(model: StaticLM | SpanLM, batch: torch.Tensor, args: EvalArguments) -> PerWindowMetrics:
    logits = model(batch).logits
    assert logits is not None
    yield 'ce', token_cross_entropy(logits, batch).mean(dim=1)


def _span_metrics(model: SpanLM, batch: torch.Tensor, args: EvalArguments) -> PerWindowMetrics:
    if not model.config.planner_only:
        yield from _lm_metrics(model, batch, args)
    if model.plan_source not in REGRESSED_PLANS:
        return
    # How close the regressed plan is to the true span vector, as in the preliminary experiment.
    spans = batch.view(batch.shape[0], -1, model.config.span_length)
    codes = model.span_codes(spans)
    predicted, target = model.predict_plan(spans, codes).float(), model.target_code(codes)
    D = model.config.static_dim
    yield 'cos_c', F.cosine_similarity(predicted[..., :D], target[..., :D], dim=-1).mean(dim=1)
    if model.with_order:
        yield 'cos_o', F.cosine_similarity(predicted[..., D:], target[..., D:], dim=-1).mean(dim=1)
        first = (predicted[..., D:] @ F.normalize(model.static_table, dim=1).T).argmax(dim=-1)
        yield 'first_tok_acc', (first == spans[:, :, 0]).float().mean(dim=1)


# Model class -> (check of the arguments, per-window metrics). A metric function yields `(name, (B,) values)`.
METRICS: dict[type[StaticTableModel], tuple[Callable[[EvalArguments], None], Callable[..., PerWindowMetrics]]] = {
    ReScanDecoder: (lambda args: None, _rescan_metrics),
    StaticLM: (_check_decoder_options, _lm_metrics),
    SpanLM: (_check_decoder_options, _span_metrics),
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
    model = AutoModel.from_pretrained(args.model_path, device_map=device).eval()
    check_arguments, per_window_metrics = METRICS[type(model)]
    check_arguments(args)
    length = model.config.max_positions
    dataset = ContiguousWindowDataset(args.eval_file, length, args.max_windows)
    per_window: dict[str, list[torch.Tensor]] = {}
    for batch in DataLoader(dataset, batch_size=args.batch_size):
        with _autocast(device, args.bf16):
            for name, values in per_window_metrics(model, batch['input_ids'].to(device), args):
                per_window.setdefault(name, []).append(values.float().cpu())
    metrics = {
        name: bootstrap_interval(torch.cat(chunks).numpy(), args.bootstrap_samples, args.seed)
        for name, chunks in per_window.items()
    }
    result = {
        'model_path': args.model_path,
        'eval_file': str(args.eval_file),
        'num_windows': len(dataset),
        'window_length': length,
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        'metrics': metrics,
    }
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(result, indent=2))
    logger.info(json.dumps({name: round(m['mean'], 4) for name, m in metrics.items()}))
    return result


def main(config_file_path: str | Path | None = None, **kwargs: Any) -> None:
    """Evaluate from a config file plus command-line overrides."""
    evaluate(EvalArguments.model_validate(load_cli_config(config_file_path, **kwargs)))


def cli() -> None:
    configure_cli_logging()
    fire.Fire(main)
