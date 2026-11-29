import logging
import subprocess
import sys

from rescan.common.utils.logging_utils import configure_cli_logging


def test_importing_rescan_leaves_logging_unconfigured() -> None:
    code = 'import logging, rescan, rescan.common.utils.cli_utils; print(len(logging.getLogger().handlers))'
    out = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True).stdout
    assert out.strip() == '0'


def test_cli_logging_shows_rescan_info_only() -> None:
    root, package = logging.getLogger(), logging.getLogger('rescan')
    saved = root.level, package.level, list(root.handlers)
    try:
        configure_cli_logging()
        assert logging.getLogger('rescan.train').isEnabledFor(logging.INFO)
        assert not logging.getLogger('some_dependency').isEnabledFor(logging.INFO)
    finally:
        root.setLevel(saved[0])
        package.setLevel(saved[1])
        root.handlers[:] = saved[2]
