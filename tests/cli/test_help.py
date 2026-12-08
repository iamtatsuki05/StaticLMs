"""Every command's `--help` must render, and list every argument with its help.

argparse formats each help string with `help % params`. Python 3.14 does it in `add_argument`, so a stray `%` in a
dataclass field's help breaks the command itself there; earlier versions fail only when `--help` is printed.
"""

import dataclasses
import re
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from staticlms.cli.arguments import (
    EVAL_GROUPS,
    SERVE_GROUPS,
    TRAIN_GROUPS,
    parse_arguments,
    parse_eval_arguments,
    parse_serve_arguments,
)


def check_help_lists_every_argument_with_its_description(
    parse: Callable[[list[str]], Any], groups: Mapping[str, type[Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    """`parse(['--help'])` exits 0 and shows every field of `groups` as a flag with its help."""
    with pytest.raises(SystemExit) as exit_info:
        parse(['--help'])

    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith('Usage: ')
    # argparse wraps the lines, also at hyphens.
    help_text = ''.join(out.split())
    for cls in groups.values():
        for field in dataclasses.fields(cls):
            assert re.search(rf'--{field.name}[\s,\]]', out)
            # pydantic fields carry their help as the description, the TrainingArguments fields as metadata.
            info = getattr(cls, '__pydantic_fields__', {}).get(field.name)
            description = info.description if info is not None else field.metadata.get('help')
            if description:
                assert ''.join(description.replace('%%', '%').split()) in help_text


@pytest.mark.parametrize(
    ('parse', 'groups'),
    [(parse_arguments, TRAIN_GROUPS), (parse_eval_arguments, EVAL_GROUPS), (parse_serve_arguments, SERVE_GROUPS)],
    ids=['staticlms train', 'staticlms eval', 'staticlms serve'],
)
def test_help_lists_every_argument_with_its_description(
    parse: Callable[[list[str]], Any], groups: dict[str, type[Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    check_help_lists_every_argument_with_its_description(parse, groups, capsys)
