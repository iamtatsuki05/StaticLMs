"""Every command's `--help` must render.

argparse formats each help string with `help % params`. Python 3.14 does it in `add_argument`, so a stray `%` in a
dataclass field's help breaks the command itself there; earlier versions fail only when `--help` is printed.
"""

from collections.abc import Callable
from typing import Any

import pytest

from staticlm.data import prepare
from staticlm.eval import arguments as eval_arguments
from staticlm.train import arguments as train_arguments


@pytest.mark.parametrize(
    'parse_arguments',
    [train_arguments.parse_arguments, eval_arguments.parse_arguments, prepare.parse_arguments],
    ids=['staticlm-train', 'staticlm-eval', 'staticlm-prepare'],
)
def test_help_renders(parse_arguments: Callable[[list[str]], Any], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        parse_arguments(['--help'])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out.startswith('usage: ')
