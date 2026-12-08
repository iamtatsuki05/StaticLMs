"""The scripts in examples/ run end to end on a CPU and offline, on a tiny local model2vec model and local data.

Each script reads public models and datasets by default; these runs point every one of them at local files instead.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from model2vec import StaticModel
from safetensors.numpy import save_file
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM

import staticlms  # noqa: F401  # registers the models with the Auto classes
from tests.text_data import FIRST_WORD_ID, save_tokenizer, write_text

EXAMPLES = Path(__file__).parents[1] / 'examples'
V, D = 40, 8
SENTENCES = ['w1 w2 w3', 'w4 w5', 'w6']
SIZES = ['--max_length', '16', '--max_steps', '2', '--per_device_train_batch_size', '4', '--use_cpu']


def run_example(name: str, *args: str, cwd: Path) -> str:
    """Run `examples/<name>` in a new process from `cwd`, offline, and return what it printed."""
    env = os.environ | {'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'HF_DATASETS_CACHE': str(cwd / 'cache')}
    command = [sys.executable, str(EXAMPLES / name), *args]
    return subprocess.run(command, check=True, capture_output=True, text=True, cwd=cwd, env=env).stdout


@pytest.fixture(scope='module')
def inputs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A directory with a model2vec model of `V` random rows of width `D` and its tokenizer (`static_model/`), and a
    text file of 64 lines of words (`train.txt`)."""
    directory = tmp_path_factory.mktemp('inputs')
    rng = np.random.default_rng(0)
    (directory / 'static_model').mkdir()
    rows = rng.standard_normal((V, D)).astype(np.float32)
    save_file({'embeddings': rows}, directory / 'static_model' / 'model.safetensors')
    save_tokenizer(directory / 'static_model', V)
    write_text(directory / 'train.txt', rng.integers(FIRST_WORD_ID, V, size=(64, 12)).tolist())
    return directory


@pytest.fixture(scope='module')
def causal_model(inputs: Path) -> Path:
    """The directory train_causal_lm.py saved its model to."""
    model = inputs / 'causal_lm'
    data = ['--model_name_or_path', str(inputs / 'static_model'), '--train_file', str(inputs / 'train.txt')]
    run_example('train_causal_lm.py', *data, *SIZES, '--output_dir', str(model), '--prompt', 'w1 w2', cwd=inputs)
    return model


@pytest.fixture(scope='module')
def masked_model(inputs: Path) -> tuple[Path, Path]:
    """The directories train_masked_lm.py saved the masked language model and the sentence-transformers model to."""
    model, encoder = inputs / 'masked_lm', inputs / 'sentence_encoder'
    data = ['--model_name_or_path', str(inputs / 'static_model'), '--train_file', str(inputs / 'train.txt')]
    outputs = ['--output_dir', str(model), '--encoder_dir', str(encoder)]
    run_example('train_masked_lm.py', *data, *SIZES, *outputs, cwd=inputs)
    return model, encoder


def test_train_causal_lm_saves_a_model_with_its_tokenizer_and_card(causal_model: Path) -> None:
    model = AutoModelForCausalLM.from_pretrained(causal_model)

    assert type(model).__name__ == 'StaticLMForCausalLM' and model.config.vocab_size == V
    assert (causal_model / 'tokenizer.json').exists()
    assert 'library_name: staticlms' in (causal_model / 'README.md').read_text()


def test_train_masked_lm_saves_a_sentence_transformers_model(masked_model: tuple[Path, Path]) -> None:
    model, encoder_dir = masked_model
    modules = json.loads((encoder_dir / 'modules.json').read_text())
    # Without modules.json, SentenceTransformer(directory) would still load, adding a mean pooling of its own.
    assert [module['type'].rsplit('.', 1)[-1] for module in modules] == ['Transformer', 'Pooling']
    assert json.loads((encoder_dir / '1_Pooling' / 'config.json').read_text())['pooling_mode'] == 'mean'
    assert (encoder_dir / 'config_sentence_transformers.json').exists()

    encoder = SentenceTransformer(str(encoder_dir), device='cpu')

    assert encoder.max_seq_length == 16
    assert encoder.encode(SENTENCES).shape == (len(SENTENCES), 256)
    assert type(AutoModelForMaskedLM.from_pretrained(model)).__name__ == 'StaticLMForMaskedLM'


def test_evaluate_embeddings_prints_a_spearman_correlation(masked_model: tuple[Path, Path], tmp_path: Path) -> None:
    pairs = [('w1 w2 w3', 'w1 w2 w4', 0.9), ('w5 w6', 'w7 w8', 0.1), ('w9', 'w9 w10', 0.6), ('w11 w3', 'w12', 0.3)]
    rows = [{'sentence1': a, 'sentence2': b, 'score': score} for a, b, score in pairs]
    (tmp_path / 'pairs.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))

    out = run_example('evaluate_embeddings.py', str(masked_model[1]), '--eval_file', 'pairs.jsonl', cwd=tmp_path)

    prefix = 'Spearman correlation of the cosine similarity: '
    assert out.startswith(prefix) and -1 <= float(out.removeprefix(prefix)) <= 1


def test_export_model2vec_saves_a_model_that_model2vec_loads(masked_model: tuple[Path, Path], tmp_path: Path) -> None:
    out = run_example('export_model2vec.py', str(masked_model[0]), '--output_dir', 'model2vec', cwd=tmp_path)

    assert out.endswith('it embeds 2 sentences as (2, 256)\n')
    assert StaticModel.from_pretrained(tmp_path / 'model2vec').encode(SENTENCES).shape == (len(SENTENCES), 256)


def test_generate_onnx_gives_the_tokens_of_torch(causal_model: Path, tmp_path: Path) -> None:
    for module in ('onnx', 'onnxruntime', 'onnxscript'):
        pytest.importorskip(module, reason='needs the onnx extra: uv sync --extra onnx')

    out = run_example(
        'generate_onnx.py', str(causal_model), '--prompt', 'w1 w2', '--max_new_tokens', '8', cwd=tmp_path
    )

    lines = out.splitlines()
    assert lines[0].startswith('torch: 8 new tokens in ') and lines[1].startswith('onnx: 8 new tokens in ')
    assert lines[-1] == 'equal tokens: True'


def test_generate_rwkv7_cpu_gives_the_tokens_of_torch(tmp_path: Path) -> None:
    for module in ('onnx', 'onnxruntime', 'onnxscript'):
        pytest.importorskip(module, reason='needs the onnx extra: uv sync --extra onnx')
    from tests.backend.test_onnx_recurrent import V as RWKV7_V
    from tests.backend.test_onnx_recurrent import save_rwkv7

    save_rwkv7(tmp_path / 'model')
    save_tokenizer(tmp_path / 'model', RWKV7_V)

    out = run_example(
        'generate_rwkv7_cpu.py', 'model', '--prompt', 'w1 w2', '--max_new_tokens', '8', '--add_start_token', 'true',
        cwd=tmp_path,
    )  # fmt: skip

    lines = out.splitlines()
    assert lines[0].startswith('torch: 8 new tokens in ') and lines[1].startswith('onnx: 8 new tokens in ')
    assert lines[2].startswith('w1 w2')
    assert lines[-1] == 'equal tokens: True'
    assert (tmp_path / 'model' / 'onnx' / 'weights.bin').is_file()
