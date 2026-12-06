"""CLI entry point for `staticlm` (`tokenize`, `train`, `eval`, `serve`, and `schema`).

`staticlm tokenize [CONFIG] [--flag value ...]`, `staticlm train [CONFIG] [--flag value ...]`,
`staticlm eval [CONFIG] [--flag value ...]`, and `staticlm serve [MODEL | CONFIG] [--flag value ...]` merge an optional
flat YAML, JSON, or TOML config file with command-line flags (`staticlm.cli.arguments.read_arguments`).
`staticlm schema tokenize|train|eval|serve|result` prints the JSON Schema for a command config file or for the JSON
output of `staticlm eval`.
"""

import argparse
import json
import logging
import sys
from collections.abc import Iterable

import transformers
from rich_argparse import RichHelpFormatter

SCHEMAS = ('tokenize', 'train', 'eval', 'serve', 'result')
"""What `staticlm schema` describes: the config file of `staticlm tokenize`, `staticlm train`, `staticlm eval` or
`staticlm serve`, or the result."""
SERVE_INSTALL = "staticlm serve needs FastAPI and Uvicorn: pip install 'staticlm[serve]'"


def set_up_logging(log_level: int, loggers: Iterable[str] = ('staticlm',)) -> None:
    """Log at `log_level`, in the format of transformers' `run_clm.py`: the records of `loggers` to standard output,
    and transformers' own to standard error through its default handler."""
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    for name in loggers:
        logging.getLogger(name).setLevel(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()


def _tokenize(argv: list[str]) -> None:
    from staticlm.cli.arguments import ArgumentsError, parse_tokenize_arguments
    from staticlm.cli.tokenize import tokenize

    try:
        args = parse_tokenize_arguments(argv, prog='staticlm tokenize')
    except ArgumentsError as error:
        sys.exit(f'error: {error}')
    set_up_logging(logging.INFO)
    tokenize(args)


def _train(argv: list[str]) -> None:
    from staticlm.cli.arguments import ArgumentsError, parse_arguments
    from staticlm.cli.train import end_distributed, train

    try:
        arguments = parse_arguments(argv, prog='staticlm train')
    except ArgumentsError as error:
        sys.exit(f'error: {error}')
    training_args = arguments.training_args
    if training_args.should_log:
        # The default of training_args.log_level is passive, so we set log level at info here to have that default.
        transformers.utils.logging.set_verbosity_info()
    set_up_logging(training_args.get_process_log_level())
    train(arguments)
    end_distributed()


def _evaluate(argv: list[str]) -> None:
    from staticlm.cli.arguments import ArgumentsError, eval_log_level, parse_eval_arguments
    from staticlm.cli.evaluate import evaluate

    try:
        args, data_args = parse_eval_arguments(argv, prog='staticlm eval')
    except ArgumentsError as error:
        sys.exit(f'error: {error}')
    set_up_logging(eval_log_level(args))
    evaluate(args, data_args)


def _serve(argv: list[str]) -> None:
    from staticlm.cli.arguments import ArgumentsError, parse_serve_arguments

    try:
        args = parse_serve_arguments(argv, prog='staticlm serve')
    except ArgumentsError as error:
        sys.exit(f'error: {error}')
    try:
        from staticlm.cli.serve import serve
    except ModuleNotFoundError as error:
        if (error.name or '').partition('.')[0] not in ('fastapi', 'uvicorn'):
            raise
        sys.exit(f'error: {SERVE_INSTALL}')
    set_up_logging(logging.WARNING)
    serve(args)


def _schema(of: str) -> dict[str, object]:
    if of == 'result':
        from staticlm.evaluation import EvaluationResult

        return EvaluationResult.model_json_schema()
    from staticlm.cli.arguments import EVAL_GROUPS, SERVE_GROUPS, TOKENIZE_GROUPS, TRAIN_GROUPS, config_schema

    groups = {'tokenize': TOKENIZE_GROUPS, 'train': TRAIN_GROUPS, 'eval': EVAL_GROUPS, 'serve': SERVE_GROUPS}[of]
    return config_schema(groups, title=f'staticlm {of} config file')


def main(argv: list[str] | None = None) -> None:
    """Entry point for `staticlm tokenize|train|eval|serve|schema`."""
    parser = argparse.ArgumentParser(
        prog='staticlm',
        description='Train, evaluate, tokenize data for, and serve language models built on static embedding tables.',
        formatter_class=RichHelpFormatter,
    )
    commands = parser.add_subparsers(dest='command', required=True, metavar='COMMAND')
    # tokenize, train, eval and serve parse their own flags, --help included, from what follows the command.
    commands.add_parser(
        'tokenize',
        add_help=False,
        help='Pre-tokenize a text file into fixed-length blocks for train and eval; see staticlm tokenize --help.',
    )
    commands.add_parser(
        'train',
        add_help=False,
        help='Train a causal or masked language model from a config file and flags; see staticlm train --help.',
    )
    commands.add_parser(
        'eval',
        add_help=False,
        help='Evaluate a trained language model and write metrics as JSON; see staticlm eval --help.',
    )
    commands.add_parser(
        'serve',
        add_help=False,
        help='Serve a causal language model over an OpenAI-compatible HTTP API; see staticlm serve --help.',
    )
    schema = commands.add_parser(
        'schema',
        help='Print a JSON Schema for editor completion and validation of config files.',
        description='Print the JSON Schema for a staticlm tokenize, train, eval, or serve config file, or for the '
        'JSON output of staticlm eval.',
        formatter_class=RichHelpFormatter,
    )
    schema.add_argument(
        'of',
        choices=SCHEMAS,
        metavar='{' + ','.join(SCHEMAS) + '}',
        help='Target schema: a command config file (tokenize, train, eval, serve) or the evaluation result JSON.',
    )
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0].startswith('-') and argv[0] not in ('-h', '--help'):
        # parse_known_args would move such a flag after the command, ahead of the config file, or take its value
        # for the command.
        parser.error(f'{argv[0]}: flags go after the command: staticlm COMMAND [CONFIG] [--flag value ...]')
    args, rest = parser.parse_known_args(argv)
    if args.command == 'schema':
        if rest:
            schema.error(f'unrecognized arguments: {" ".join(rest)}')
        print(json.dumps(_schema(args.of), indent=2))
        return
    {'tokenize': _tokenize, 'train': _train, 'eval': _evaluate, 'serve': _serve}[args.command](argv[1:])
