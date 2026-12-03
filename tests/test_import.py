"""What `import staticlm` gives: the public names, without loading the training, evaluation and command-line
dependencies."""

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import staticlm

PUBLIC = {
    'GENERATION_BACKENDS',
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
    'StaticLMForSequenceClassification',
    'StaticLMGenerator',
    'StaticLMModel',
    'StaticLMPreTrainedModel',
    'StaticLMTrainer',
    'StaticLMTrainingArguments',
    'TableUse',
    '__version__',
    'evaluate_language_model',
    'export_dynamic_quantized_onnx_model',
    'export_onnx_model',
    'load_static_table',
}


def test_import_does_not_load_the_training_side() -> None:
    # A separate process: other tests import these modules.
    code = (
        'import sys, staticlm\n'
        "print(*sorted(m for m in sys.modules if m.split('.')[0] in ('datasets', 'pyarrow', 'pydantic', 'onnx', "
        "'onnxruntime', 'onnxscript', 'rich', 'rich_argparse') or m.startswith(('staticlm.cli', 'staticlm.trainer', "
        "'staticlm.training_args', 'staticlm.evaluation', 'staticlm.data', 'staticlm.generator', "
        "'staticlm.backend'))))\n"
    )
    out = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True).stdout
    assert out.split() == []


def test_every_public_name_is_importable() -> None:
    assert set(staticlm.__all__) == PUBLIC
    assert all(getattr(staticlm, name) is not None for name in PUBLIC)


def test_other_names_are_not_attributes() -> None:
    assert not hasattr(staticlm, 'DEFAULT_TEXT_CONFIG')


def test_lazy_names_are_public_and_typed() -> None:
    # The lazy names are written three times in staticlm/__init__.py; a name missing from one place fails here.
    tree = ast.parse(Path(staticlm.__file__).read_text())
    typed = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test) == 'TYPE_CHECKING'
        for statement in node.body
        if isinstance(statement, ast.ImportFrom)
        for alias in statement.names
    }
    lazy = staticlm._LAZY_IMPORTS
    assert lazy.keys() == typed
    assert lazy.keys() <= set(staticlm.__all__)
    assert all(hasattr(importlib.import_module(module), name) for name, module in lazy.items())


def test_dir_lists_the_lazy_names() -> None:
    assert set(staticlm.__all__) <= set(dir(staticlm))
