import os
import subprocess
import sys
from pathlib import Path

RESEARCH_DIR = Path(__file__).parents[1]


def _run(code: str) -> str:
    # A separate process: the imports must not be those of an earlier test. staticlms_research is not installed, so
    # the process reads it from research/ as pytest's pythonpath does.
    env = {
        **os.environ,
        'PYTHONPATH': os.pathsep.join([str(RESEARCH_DIR.parent / 'src'), str(RESEARCH_DIR)]),
    }
    run = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True, env=env)
    return run.stdout.strip()


def test_importing_staticlms_research_registers_its_models_with_the_auto_classes() -> None:
    code = (
        'import staticlms_research\n'
        'from transformers import AutoConfig, AutoModelForCausalLM\n'
        'from transformers.models.auto.configuration_auto import CONFIG_MAPPING\n'
        "print(*(name in CONFIG_MAPPING for name in ('rescan', 'span_lm')))\n"
        "config = AutoConfig.for_model('rescan', vocab_size=8, embedding_size=4, hidden_size=8)\n"
        'print(type(AutoModelForCausalLM.from_config(config, static_table=__import__("torch").zeros(8, 4))).__name__)\n'
    )
    assert _run(code).split('\n') == ['True True', 'ReScanDecoder']


def test_importing_staticlms_research_leaves_logging_unconfigured() -> None:
    code = (
        'import logging, staticlms_research, staticlms_research.train, staticlms_research.evaluate; '
        'print(len(logging.getLogger().handlers))'
    )
    assert _run(code) == '0'
