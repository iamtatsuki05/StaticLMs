"""What `import staticlms` gives: the public names, without loading the training, evaluation and command-line
dependencies."""

import ast
import importlib
import re
import subprocess
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

import staticlms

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
    'StaticLMTextGenerator',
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
        'import sys, staticlms\n'
        "print(*sorted(m for m in sys.modules if m.split('.')[0] in ('datasets', 'pyarrow', 'pydantic', 'onnx', "
        "'onnxruntime', 'onnxscript', 'rich', 'rich_argparse') or m.startswith(('staticlms.cli', 'staticlms.trainer', "
        "'staticlms.training_args', 'staticlms.evaluation', 'staticlms.data', 'staticlms.generator', "
        "'staticlms.backend'))))\n"
    )
    out = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True).stdout
    assert out.split() == []


def test_every_public_name_is_importable() -> None:
    assert set(staticlms.__all__) == PUBLIC
    assert all(getattr(staticlms, name) is not None for name in PUBLIC)


def test_other_names_are_not_attributes() -> None:
    assert not hasattr(staticlms, 'DEFAULT_TEXT_CONFIG')


def test_lazy_names_are_public_and_typed() -> None:
    # The lazy names are written three times in staticlms/__init__.py; a name missing from one place fails here.
    tree = ast.parse(Path(staticlms.__file__).read_text())
    typed = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test) == 'TYPE_CHECKING'
        for statement in node.body
        if isinstance(statement, ast.ImportFrom)
        for alias in statement.names
    }
    lazy = staticlms._LAZY_IMPORTS
    assert lazy.keys() == typed
    assert lazy.keys() <= set(staticlms.__all__)
    assert all(hasattr(importlib.import_module(module), name) for name, module in lazy.items())


def test_dir_lists_the_lazy_names() -> None:
    assert set(staticlms.__all__) <= set(dir(staticlms))


def _distribution(name: str) -> str:
    """A requirement's or a distribution's name in its normalised form (PEP 503)."""
    return re.sub(r'[-_.]+', '-', re.split(r'[^A-Za-z0-9._-]', name, maxsplit=1)[0]).lower()


def test_every_distribution_the_package_imports_is_declared() -> None:
    # One that comes only with a dependency can leave with it: httpx2 comes with huggingface-hub 2.
    with (Path(__file__).resolve().parents[1] / 'pyproject.toml').open('rb') as f:
        project = tomllib.load(f)['project']
    extras = [requirement for extra in project['optional-dependencies'].values() for requirement in extra]
    declared = {_distribution(requirement) for requirement in project['dependencies'] + extras}
    imported = (
        {
            name.split('.')[0]
            for path in Path(staticlms.__file__).parent.rglob('*.py')
            for node in ast.walk(ast.parse(path.read_text()))
            for name in (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module]
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module
                else []
            )
        }
        - set(sys.stdlib_module_names)
        - {'staticlms'}
    )
    # A module whose distribution is not installed (an extra) is named as its distribution, or as listed here when the
    # two names differ (fla-core is installed on CUDA machines only).
    owners = {'fla': ['fla-core'], **packages_distributions()}
    undeclared = {
        module: owners.get(module, [module])
        for module in imported
        if not {_distribution(owner) for owner in owners.get(module, [module])} & declared
    }

    assert undeclared == {}
