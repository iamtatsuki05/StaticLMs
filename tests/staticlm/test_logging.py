import subprocess
import sys


def test_importing_staticlm_leaves_logging_unconfigured() -> None:
    modules = (
        'staticlm, staticlm.data.language_modeling, staticlm.train.run, staticlm.eval.run, '
        'staticlm.experimental.evaluation'
    )
    code = f'import logging, {modules}; print(len(logging.getLogger().handlers))'
    out = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True).stdout
    assert out.strip() == '0'
