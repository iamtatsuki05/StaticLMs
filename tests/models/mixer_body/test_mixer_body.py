"""The RWKV-7 body (`mixer_body`) as staticlm holds it: a saved model loads with staticlm alone."""

import json
import subprocess
import sys
from pathlib import Path

import torch

from staticlm import StaticLMConfig, StaticLMForCausalLM
from tests.text_configs import SMALL_RWKV7

V, D = 13, 4


def _saved(directory: Path, text_config: dict) -> torch.Tensor:  # type: ignore[type-arg]
    """Save a model with `text_config` as the research trainer saves one, its weights moved off their initialisation
    (exact ones and zeros would hide a wrong parameter), and return its logits of `_ids()`."""
    torch.manual_seed(0)
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=text_config)
    model = StaticLMForCausalLM(config, torch.randn(V, D)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 1e-3)
    model.save_pretrained(directory)
    saved = json.loads((directory / 'config.json').read_text())
    assert saved['text_config']['model_type'] == 'mixer_body' and saved['architectures'] == ['StaticLMForCausalLM']
    with torch.no_grad():
        return model(_ids()).logits


def _ids() -> torch.Tensor:
    return torch.arange(2 * 21).reshape(2, 21) % V


def _run_alone(code: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """`code` in a new Python process that imports staticlm and not the research package."""
    prelude = 'import sys\nimport staticlm\n'
    epilogue = "\nassert 'staticlm_research' not in sys.modules\n"
    return subprocess.run(
        [sys.executable, '-c', prelude + code + epilogue], cwd=cwd, capture_output=True, text=True, check=False
    )


def test_a_saved_rwkv7_model_loads_and_scores_with_staticlm_alone(tmp_path: Path) -> None:
    expected = _saved(tmp_path / 'model', SMALL_RWKV7)
    code = (
        'import torch\n'
        'from staticlm import StaticLMForCausalLM\n'
        "model, info = StaticLMForCausalLM.from_pretrained('model', output_loading_info=True)\n"
        'assert not any(info.values()), info\n'
        'ids = torch.arange(2 * 21).reshape(2, 21) % 13\n'
        'with torch.no_grad():\n'
        "    torch.save(model.eval()(ids).logits, 'logits.pt')\n"
    )
    done = _run_alone(code, tmp_path)
    assert done.returncode == 0, done.stderr
    assert torch.equal(torch.load(tmp_path / 'logits.pt'), expected)


def test_a_research_mixer_is_refused_without_the_research_package(tmp_path: Path) -> None:
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7)
    text = config.to_dict()
    text['text_config']['mixers'] = ['conv', 'rwkv7']
    (tmp_path / 'model').mkdir()
    (tmp_path / 'model' / 'config.json').write_text(json.dumps(text))
    done = _run_alone("from staticlm import StaticLMConfig\nStaticLMConfig.from_pretrained('model')\n", tmp_path)
    assert done.returncode != 0
    assert "mixers must name mixers of ['rwkv7'], got ['conv', 'rwkv7']" in done.stderr
    assert 'import staticlm_research' in done.stderr


def test_learning_rate_multipliers_name_the_rwkv7_layers() -> None:
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7)
    modules = StaticLMForCausalLM(config, torch.randn(V, D)).component_modules()
    assert modules['body.rwkv7'] == ('model.text_model.layers.0', 'model.text_model.layers.1')
