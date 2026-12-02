"""`python -m staticlm_research.evaluate [CONFIG_FILE] [--flag value ...]`: `staticlm-eval` for the research models.

Scores what `staticlm-eval` scores, plus `ReScanDecoder` and `SpanLM`, with `ResearchEvalArguments`.
"""

import logging
import sys

from transformers import AutoConfig

from staticlm.cli import evaluate as run
from staticlm.cli.arguments import EVAL_GROUPS, GENERATION_ARGUMENTS, ArgumentsError, parse_eval_arguments
from staticlm.data import DataArguments
from staticlm.evaluation import EvaluationResult
from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM
from staticlm_research.evaluation import (
    ResearchEvalArguments,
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


def evaluate(args: ResearchEvalArguments, data_args: DataArguments) -> EvaluationResult:
    """`staticlm.cli.evaluate.evaluate`, also for `ReScanDecoder` and `SpanLM`."""

    def check_span_options(args: ResearchEvalArguments) -> None:
        check_decoder_options(args)
        check_whole_spans(data_args.block_size, AutoConfig.from_pretrained(args.model_name_or_path).span_length)

    metrics: run.Metrics = {
        ReScanDecoder: (lambda args: None, rescan_metrics),
        StaticLMForCausalLM: (check_decoder_options, run.METRICS[StaticLMForCausalLM][1]),
        SpanLM: (check_span_options, span_metrics),
    }
    return run.evaluate(args, data_args, metrics, GENERATORS)


def main(argv: list[str] | None = None) -> None:
    """Evaluate from a flat YAML, JSON or TOML file plus flags, as `staticlm-eval` does."""
    try:
        args, data_args = parse_arguments(sys.argv[1:] if argv is None else argv)
    except ArgumentsError as error:
        sys.exit(f'error: {error}')
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    for name in ('staticlm', 'staticlm_research'):
        logging.getLogger(name).setLevel(logging.INFO)
    evaluate(args, data_args)


if __name__ == '__main__':
    main()
