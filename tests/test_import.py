"""What `import staticlm` gives: the public names, without loading the training and evaluation dependencies."""

import subprocess
import sys

import staticlm

PUBLIC = {
    'INPUT_EMBEDDINGS',
    'OUTPUT_EMBEDDINGS',
    'EvaluationResult',
    'InputSpec',
    'OutputSpec',
    'PackedCausalLMCollator',
    'PackedMaskedLMCollator',
    'StaticLMConfig',
    'StaticLMForCausalLM',
    'StaticLMForMaskedLM',
    'StaticLMModel',
    'StaticLMPreTrainedModel',
    'StaticLMTrainer',
    'StaticLMTrainingArguments',
    'TableUse',
    '__version__',
    'evaluate_language_model',
    'load_static_table',
}


def test_import_does_not_load_the_training_side() -> None:
    # A separate process: other tests import these modules.
    code = (
        'import sys, staticlm\n'
        "print(*sorted(m for m in sys.modules if m.split('.')[0] in ('datasets', 'pyarrow', 'pydantic') "
        "or m.startswith(('staticlm.cli', 'staticlm.trainer', 'staticlm.training_args', 'staticlm.evaluation', "
        "'staticlm.data'))))\n"
    )
    out = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True).stdout
    assert out.split() == []


def test_every_public_name_is_importable() -> None:
    assert set(staticlm.__all__) == PUBLIC
    assert all(getattr(staticlm, name) is not None for name in PUBLIC)


def test_other_names_are_not_attributes() -> None:
    assert not hasattr(staticlm, 'DEFAULT_TEXT_CONFIG')
