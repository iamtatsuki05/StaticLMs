import contextlib
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import fire
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import DataLoader

from staticlm.common.utils.cli_utils import load_cli_config
from staticlm.common.utils.logging_utils import configure_cli_logging
from staticlm.data.window_dataset import ContiguousWindowDataset
from staticlm.eval.metrics import bag_overlap, bigram_overlap, bootstrap_interval, quarter_means, token_cross_entropy
from staticlm.model.modeling_rescan import ReScanDecoder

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
        noise_ratios: For each ratio, also score with noise of that relative length on the sentence vector.
        greedy: Also decode greedily from the true sentence vector and score word overlap.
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


def _per_window_metrics(
    model: ReScanDecoder, batch: torch.Tensor, args: EvalArguments
) -> Iterator[tuple[str, torch.Tensor]]:
    with _autocast(batch.device, args.bf16):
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


@torch.no_grad()
def evaluate(args: EvalArguments) -> dict[str, Any]:
    """Score a trained decoder on contiguous windows and write the result as JSON.

    Every metric is computed per window and reported as the mean over windows with a 95%
    bootstrap interval. See `docs/training.md` for the schema.

    Args:
        args: Settings.

    Returns:
        The result that was written to `args.output_file`.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    model = ReScanDecoder.from_pretrained(args.model_path, device_map=device).eval()
    length = model.config.max_positions
    dataset = ContiguousWindowDataset(args.eval_file, length, args.max_windows)
    per_window: dict[str, list[torch.Tensor]] = {}
    for batch in DataLoader(dataset, batch_size=args.batch_size):
        for name, values in _per_window_metrics(model, batch['input_ids'].to(device), args):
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
