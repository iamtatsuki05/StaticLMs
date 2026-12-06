"""The RWKV-7 body (`mixer_body`) as staticlm holds it: a saved model loads with staticlm alone."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub.errors import StrictDataclassClassValidationError

from staticlm import StaticLMConfig, StaticLMForCausalLM
from staticlm.models.mixer_body import MixerStep
from tests.text_configs import SMALL_RWKV7

V, D = 13, 4


def _saved(directory: Path, text_config: dict[str, Any]) -> torch.Tensor:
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
    assert "mixers must name mixers of ['rwkv7'], got ['conv', 'rwkv7']. conv: a research mixer" in done.stderr
    assert 'import staticlm_research' in done.stderr


def test_an_unknown_mixer_is_refused_without_naming_the_research_package() -> None:
    with pytest.raises(StrictDataclassClassValidationError, match=r"got \['rwkv8'\]") as refused:
        StaticLMConfig(vocab_size=V, embedding_size=D, text_config=SMALL_RWKV7 | {'mixers': ['rwkv8']})
    assert 'staticlm_research' not in str(refused.value)


def test_the_parameters_have_the_names_the_research_trainer_saved() -> None:
    # The names in model.safetensors of a run trained at the pinned commits (128 wide, 2 layers), less its input.
    names = ['ffn.key.weight', 'ffn.mu', 'ffn.value.weight', 'ffn_norm.weight', 'mixer_norm.weight'] + [
        f'mixer.{name}'
        for name in [
            'a0',
            'a_lora.down',
            'a_lora.up',
            'g_lora.down',
            'g_lora.up',
            'k_a',
            'k_k',
            'key.weight',
            'mu',
            'norm.bias',
            'norm.weight',
            'output.weight',
            'r_k',
            'receptance.weight',
            'value.weight',
            'w0',
            'w_lora.down',
            'w_lora.up',
        ]
    ]
    second = ['mixer.v0', 'mixer.v_lora.down', 'mixer.v_lora.up']
    expected = {f'model.text_model.layers.0.{n}' for n in names} | {
        f'model.text_model.layers.1.{n}' for n in names + second
    }
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7)
    saved = StaticLMForCausalLM(config, torch.randn(V, D)).state_dict()
    assert {name for name in saved if name.startswith('model.text_model.')} == expected | {
        'model.text_model.norm.weight'
    }


def test_the_one_token_step_scores_as_the_whole_sequence() -> None:
    torch.manual_seed(0)
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7)
    model = StaticLMForCausalLM(config, torch.randn(V, D)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.3)  # off the initial zeros and ones, which would pass inputs through
        ids = torch.randint(0, V, (2, 21), generator=torch.Generator().manual_seed(1))
        step = MixerStep(model)
        states, scores = step.initial_states(2), []
        for t in range(ids.shape[1]):
            out = step(ids[:, t : t + 1], *states)
            scores.append(out[0])
            states = list(out[1:])
        expected = model(ids).logits
    assert expected.abs().max() > 1
    torch.testing.assert_close(torch.stack(scores, 1), expected, rtol=1e-4, atol=1e-5)


def test_learning_rate_multipliers_name_the_rwkv7_layers() -> None:
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7)
    modules = StaticLMForCausalLM(config, torch.randn(V, D)).component_modules()
    assert modules['body.rwkv7'] == ('model.text_model.layers.0', 'model.text_model.layers.1')
