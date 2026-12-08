"""The research entry points' `--help` must render and list every argument with its help, as staticlms' do."""

from collections.abc import Callable
from typing import Any

import pytest

from staticlms.cli.arguments import EVAL_GROUPS, TRAIN_GROUPS
from staticlms_research import evaluate, train
from staticlms_research.eval_metrics import ResearchEvalArguments
from staticlms_research.training_args import ResearchTrainingArguments
from tests.cli.test_help import check_help_lists_every_argument_with_its_description


@pytest.mark.parametrize(
    ('parse', 'groups'),
    [
        (train.parse_arguments, TRAIN_GROUPS | {'training': ResearchTrainingArguments}),
        (evaluate.parse_arguments, EVAL_GROUPS | {'eval': ResearchEvalArguments}),
    ],
    ids=['staticlms_research.train', 'staticlms_research.evaluate'],
)
def test_help_lists_every_argument_with_its_description(
    parse: Callable[[list[str]], Any], groups: dict[str, type[Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    check_help_lists_every_argument_with_its_description(parse, groups, capsys)
