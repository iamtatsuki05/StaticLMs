import subprocess
import sys


def test_importing_staticlms_registers_only_its_own_models_with_the_auto_classes() -> None:
    # A separate process: other tests may have imported a package that registers more models.
    code = (
        'import staticlms\n'
        'from transformers.models.auto.configuration_auto import CONFIG_MAPPING\n'
        "print(*(name in CONFIG_MAPPING for name in ('static_lm', 'mixer_body', 'rescan', 'span_lm')))\n"
    )
    out = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True).stdout
    assert out.split() == ['True', 'True', 'False', 'False']
