"""CLI entry point for `staticlms` (`tokenize`, `train`, `eval`, `serve`, and `schema`).

`staticlms tokenize [CONFIG] [--flag value ...]`, `staticlms train [CONFIG] [--flag value ...]`,
`staticlms eval [CONFIG] [--flag value ...]`, and `staticlms serve [MODEL | CONFIG] [--flag value ...]` merge an optional
flat YAML, JSON, or TOML config file with command-line flags (`staticlms.cli.arguments.read_arguments`).
`staticlms schema tokenize|train|eval|serve|result` prints the JSON Schema for a command config file or for the JSON
output of `staticlms eval`.
"""

import argparse
import json
import logging
import sys
from collections.abc import Iterable

import transformers
from rich_argparse import RichHelpFormatter

SCHEMAS = ('tokenize', 'train', 'eval', 'serve', 'result')
"""What `staticlms schema` describes: the config file of `staticlms tokenize`, `staticlms train`, `staticlms eval` or
`staticlms serve`, or the result."""
SERVE_INSTALL = "staticlms serve needs FastAPI and Uvicorn: pip install 'staticlms[serve]'"


def set_up_logging(log_level: int, loggers: Iterable[str] = ('staticlms',)) -> None:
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
    from staticlms.cli.arguments import ArgumentsError, parse_tokenize_arguments
    from staticlms.cli.tokenize import tokenize

    try:
        args = parse_tokenize_arguments(argv, prog='staticlms tokenize')
    except ArgumentsError as error:
        sys.exit(f'error: {error}')
    set_up_logging(logging.INFO)
    tokenize(args)


def _train(argv: list[str]) -> None:
    from staticlms.cli.arguments import ArgumentsError, parse_arguments
    from staticlms.cli.train import end_distributed, train

    try:
        arguments = parse_arguments(argv, prog='staticlms train')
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
    from staticlms.cli.arguments import ArgumentsError, eval_log_level, parse_eval_arguments
    from staticlms.cli.evaluate import evaluate

    try:
        args, data_args = parse_eval_arguments(argv, prog='staticlms eval')
    except ArgumentsError as error:
        sys.exit(f'error: {error}')
    set_up_logging(eval_log_level(args))
    evaluate(args, data_args)


def _serve(argv: list[str]) -> None:
    from staticlms.cli.arguments import ArgumentsError, parse_serve_arguments

    try:
        args = parse_serve_arguments(argv, prog='staticlms serve')
    except ArgumentsError as error:
        sys.exit(f'error: {error}')
    try:
        from staticlms.cli.serve import serve
    except ModuleNotFoundError as error:
        if (error.name or '').partition('.')[0] not in ('fastapi', 'uvicorn'):
            raise
        sys.exit(f'error: {SERVE_INSTALL}')
    set_up_logging(logging.WARNING)
    serve(args)


def _schema(of: str) -> dict[str, object]:
    if of == 'result':
        from staticlms.evaluation import EvaluationResult

        return EvaluationResult.model_json_schema()
    from staticlms.cli.arguments import EVAL_GROUPS, SERVE_GROUPS, TOKENIZE_GROUPS, TRAIN_GROUPS, config_schema

    groups = {'tokenize': TOKENIZE_GROUPS, 'train': TRAIN_GROUPS, 'eval': EVAL_GROUPS, 'serve': SERVE_GROUPS}[of]
    return config_schema(groups, title=f'staticlms {of} config file')


def main(argv: list[str] | None = None) -> None:
    """Entry point for `staticlms tokenize|train|eval|serve|schema`."""
    parser = argparse.ArgumentParser(
        prog='staticlms',
        description='Tokenize data for, train, evaluate, and serve language models built on static embedding tables.',
        formatter_class=RichHelpFormatter,
    )
    commands = parser.add_subparsers(dest='command', required=True, metavar='COMMAND')
    # tokenize, train, eval and serve parse their own flags, --help included, from what follows the command.
    commands.add_parser(
        'tokenize',
        add_help=False,
        help='Pre-tokenize a text file into fixed-length blocks for train and eval; see staticlms tokenize --help.',
    )
    commands.add_parser(
        'train',
        add_help=False,
        help='Train a causal or masked language model from a config file and flags; see staticlms train --help.',
    )
    commands.add_parser(
        'eval',
        add_help=False,
        help='Evaluate a trained language model and write metrics as JSON; see staticlms eval --help.',
    )
    commands.add_parser(
        'serve',
        add_help=False,
        help='Serve a causal language model over an OpenAI-compatible HTTP API; see staticlms serve --help.',
    )
    schema = commands.add_parser(
        'schema',
        help='Print a JSON Schema for editor completion and validation of config files.',
        description='Print the JSON Schema for a staticlms tokenize, train, eval, or serve config file, or for the '
        'JSON output of staticlms eval.',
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
        parser.error(f'{argv[0]}: flags go after the command: staticlms COMMAND [CONFIG] [--flag value ...]')
    args, rest = parser.parse_known_args(argv)
    if args.command == 'schema':
        if rest:
            schema.error(f'unrecognized arguments: {" ".join(rest)}')
        print(json.dumps(_schema(args.of), indent=2))
        return
    {'tokenize': _tokenize, 'train': _train, 'eval': _evaluate, 'serve': _serve}[args.command](argv[1:])
