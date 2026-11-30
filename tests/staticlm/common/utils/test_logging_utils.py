import logging
import subprocess
import sys

from staticlm.common.utils.logging_utils import configure_cli_logging


def test_importing_staticlm_leaves_logging_unconfigured() -> None:
    modules = 'staticlm, staticlm.common.utils.cli_utils, staticlm.data.prepare, staticlm.train.run, staticlm.eval.run'
    code = f'import logging, {modules}; print(len(logging.getLogger().handlers))'
    out = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True).stdout
    assert out.strip() == '0'


def test_cli_logging_shows_staticlm_info_only() -> None:
    root, package, main = logging.getLogger(), logging.getLogger('staticlm'), logging.getLogger('__main__')
    saved_levels = {logger: logger.level for logger in (root, package, main)}
    saved_handlers = list(root.handlers)
    try:
        configure_cli_logging()
        assert logging.getLogger('staticlm.train').isEnabledFor(logging.INFO)
        assert not logging.getLogger('some_dependency').isEnabledFor(logging.INFO)
    finally:
        for logger, level in saved_levels.items():
            logger.setLevel(level)
        root.handlers[:] = saved_handlers
