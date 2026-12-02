"""`python -m staticlm_research.evaluate [CONFIG_FILE] [--flag value ...]`: `staticlm-eval` for the research models.

Scores what `staticlm-eval` scores, plus `ReScanDecoder` and `SpanLM`, with `ResearchEvalArguments`.
"""

import logging
import sys

from transformers import AutoConfig, HfArgumentParser
from transformers.hf_argparser import DataClassType

from staticlm.cli import evaluate as run
from staticlm.cli.arguments import read_arguments
from staticlm.cli.eval_arguments import GENERATION_ARGUMENTS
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
    """`staticlm.cli.eval_arguments.parse_arguments` with `ResearchEvalArguments`."""
    parser = HfArgumentParser([DataClassType(ResearchEvalArguments), DataClassType(DataArguments)])
    given = read_arguments(parser, argv)
    unused = [name for name in (*GENERATION_ARGUMENTS, 'flow_steps') if name in given]
    if unused and given.get('evaluator_name_or_path') is None:
        raise ValueError(f'{unused} only apply to generation, which needs evaluator_name_or_path')
    if given.get('dataset_name') is None and given.get('validation_file') is None:
        raise ValueError('set dataset_name or validation_file')
    args, data_args = parser.parse_dict(given)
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
    args, data_args = parse_arguments(sys.argv[1:] if argv is None else argv)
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
