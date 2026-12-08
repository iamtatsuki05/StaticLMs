import subprocess
import sys


def test_importing_staticlms_leaves_logging_unconfigured() -> None:
    modules = 'staticlms, staticlms.data, staticlms.cli.train, staticlms.cli.evaluate'
    code = f'import logging, {modules}; print(len(logging.getLogger().handlers))'
    out = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True).stdout
    assert out.strip() == '0'
