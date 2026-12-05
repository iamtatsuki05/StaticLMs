"""`python -m staticlm_research.evaluate [CONFIG] [--flag value ...]`: `staticlm eval` for the research models.

Scores what `staticlm eval` scores, plus `ReScanDecoder`, `SpanLM` and a masked language model (`StaticLMForMaskedLM`),
with `ResearchEvalArguments`.
"""

import sys

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, DataCollatorForLanguageModeling

from staticlm.cli import evaluate as run
from staticlm.cli import set_up_logging
from staticlm.cli.arguments import (
    EVAL_GROUPS,
    GENERATION_ARGUMENTS,
    ArgumentsError,
    eval_log_level,
    parse_eval_arguments,
)
from staticlm.data import DataArguments, resolve_block_size
from staticlm.evaluation import EvaluationResult, PerBlockMetrics, Rows, evaluate_language_model
from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM, StaticLMForMaskedLM
from staticlm_research import input_variants
from staticlm_research.evaluation import (
    ResearchEvalArguments,
    causal_lm_metrics,
    flow_generation,
    rescan_metrics,
    span_metrics,
)
from staticlm_research.rescan.modeling_rescan import ReScanDecoder
from staticlm_research.span_lm.modeling_span_lm import SpanLM
from staticlm_research.train import check_whole_spans

GENERATORS: run.Generators = {**run.GENERATORS, SpanLM: flow_generation}


def parse_arguments(argv: list[str]) -> tuple[ResearchEvalArguments, DataArguments]:
    """`staticlm.cli.arguments.parse_eval_arguments` with `ResearchEvalArguments`, whose `flow_steps` also needs
    `evaluator_name_or_path`."""
    args, data_args = parse_eval_arguments(
        argv, EVAL_GROUPS | {'eval': ResearchEvalArguments}, (*GENERATION_ARGUMENTS, 'flow_steps')
    )
    assert isinstance(args, ResearchEvalArguments)
    return args, data_args


def check_decoder_options(args: ResearchEvalArguments) -> None:
    if args.noise_ratios or args.greedy:
        raise ValueError(
            'noise_ratios and greedy score the ReScan decoder from its sentence vector; a language model has none. '
            'Set noise_ratios: [] and greedy: false'
        )


MASKED_LM_PROBABILITY = 0.15
"""The share of tokens a masked language model is scored on, whatever share it was trained with (P2 design 6.5)."""


def masked_lm_metrics(
    model: StaticLMForMaskedLM, masker: DataCollatorForLanguageModeling, batch: torch.Tensor
) -> PerBlockMetrics:
    """`ce`, the mean cross-entropy of a block's masked tokens, and `masked_tokens`, their count.

    Each block is masked on its own, in order, with `DataCollatorForLanguageModeling`'s 80/10/10 rule and torch's
    random state, which `evaluate_language_model` seeds: the masks are the same for every model and batch size.
    """
    # torch_mask_tokens masks its input in place.
    rows = [masker.torch_mask_tokens(row[None].cpu().clone()) for row in batch]
    inputs, labels = (torch.cat(part).to(batch.device) for part in zip(*rows, strict=True))
    scored = labels != -100
    logits = model(inputs).logits
    assert logits is not None
    losses = F.cross_entropy(logits[scored].float(), labels[scored], reduction='none')
    counts = scored.sum(dim=1)
    if not counts.all():
        raise ValueError('a block has no masked token to score; use longer blocks')
    totals = torch.zeros(len(batch), device=losses.device).index_add_(0, scored.nonzero()[:, 0], losses)
    yield 'ce', totals / counts
    yield 'masked_tokens', counts.float()


def evaluate_masked_lm(args: ResearchEvalArguments, data_args: DataArguments) -> EvaluationResult:
    """Score a masked language model on the first blocks of the validation data with a fixed mask
    (`masked_lm_metrics`), and write the result as `staticlm eval` does."""
    check_decoder_options(args)
    if args.backend is not None or args.evaluator_name_or_path is not None or data_args.packing:
        raise ValueError(
            'a masked language model is scored on blocks in torch, without backend, generation or packing'
        )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = StaticLMForMaskedLM.from_pretrained(args.model_name_or_path, device_map=device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    masker = DataCollatorForLanguageModeling(tokenizer, mlm=True, mlm_probability=MASKED_LM_PROBABILITY)
    block_size = resolve_block_size(
        data_args.block_size, getattr(model.config.get_text_config(), 'max_position_embeddings', None)
    )

    def score(dataset: Rows) -> EvaluationResult:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda' and args.bf16):
            return evaluate_language_model(
                model,
                dataset,
                batch_size=args.per_device_eval_batch_size,
                bootstrap_samples=args.bootstrap_samples,
                seed=args.seed,
                metrics=lambda batch: masked_lm_metrics(model, masker, batch),
            )

    return run._score_and_write(score, args, data_args, tokenizer, block_size)


def evaluate(args: ResearchEvalArguments, data_args: DataArguments) -> EvaluationResult:
    """`staticlm.cli.evaluate.evaluate`, also for `ReScanDecoder`, `SpanLM` and `StaticLMForMaskedLM`."""
    if args.score_from is not None and (args.backend is not None or data_args.packing):
        raise ValueError('score_from scores blocks in torch, without backend or packing')
    if args.backend is None and 'StaticLMForMaskedLM' in (
        AutoConfig.from_pretrained(args.model_name_or_path).architectures or []
    ):
        if args.score_from is not None:
            raise ValueError('score_from scores a causal language model')
        return evaluate_masked_lm(args, data_args)

    def check_span_options(args: ResearchEvalArguments) -> None:
        check_decoder_options(args)
        check_whole_spans(data_args.block_size, AutoConfig.from_pretrained(args.model_name_or_path).span_length)

    metrics: run.Metrics = {
        ReScanDecoder: run.ModelScoring(rescan_metrics),
        StaticLMForCausalLM: run.ModelScoring(
            causal_lm_metrics if args.score_from is not None else run.METRICS[StaticLMForCausalLM].per_block_metrics,
            check_decoder_options,
        ),
        SpanLM: run.ModelScoring(span_metrics, check_span_options),
    }
    return run.evaluate(args, data_args, metrics, GENERATORS)


def main(argv: list[str] | None = None) -> None:
    """Evaluate from a flat YAML, JSON or TOML file plus flags, as `staticlm eval` does."""
    input_variants.register()
    try:
        args, data_args = parse_arguments(sys.argv[1:] if argv is None else argv)
    except ArgumentsError as error:
        sys.exit(f'error: {error}')
    set_up_logging(eval_log_level(args), ('staticlm', 'staticlm_research'))
    evaluate(args, data_args)


if __name__ == '__main__':
    main()
