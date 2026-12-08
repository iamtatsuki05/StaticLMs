import json
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoModelForCausalLM

from staticlms import StaticLMConfig, StaticLMForCausalLM
from staticlms_research import RecurrentBody
from staticlms_research.recurrent_body import RecurrentStep
from staticlms_research.train import parse_arguments, train
from tests.text_data import FIRST_WORD_ID

V, D, H = 13, 4, 8
CELLS = ('lstm', 'gru')


def _model(cell: str, layers: int = 2) -> StaticLMForCausalLM:
    torch.manual_seed(0)
    text_config = {'model_type': 'recurrent_body', 'cell': cell, 'hidden_size': H, 'num_hidden_layers': layers}
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=D,
        input_embedding='static_small',
        output_embedding='learned',
        text_config=text_config,
    )
    return StaticLMForCausalLM(config, torch.randn(V, D)).eval()


@pytest.mark.parametrize('cell', CELLS)
def test_text_config_builds_the_body_and_it_survives_saving(tmp_path: Path, cell: str) -> None:
    model = _model(cell)
    assert isinstance(model.model.text_model, RecurrentBody)
    model.save_pretrained(tmp_path)
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    x = torch.randint(0, V, (2, 7))
    torch.testing.assert_close(loaded(x).logits, model(x).logits, rtol=0, atol=0)


@pytest.mark.parametrize('cell', CELLS)
def test_logits_do_not_depend_on_later_tokens(cell: str) -> None:
    model = _model(cell)
    x = torch.randint(0, V, (2, 9))
    changed = x.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % V
    with torch.no_grad():
        a, b = model(x).logits, model(changed).logits
    torch.testing.assert_close(a[:, :5], b[:, :5], rtol=0, atol=0)
    assert not torch.allclose(a[:, 5:], b[:, 5:])


@pytest.mark.parametrize('cell', CELLS)
def test_one_step_at_a_time_gives_the_logits_of_the_whole_sequence(cell: str) -> None:
    model = _model(cell, layers=3)
    step = RecurrentStep(model)
    x = torch.randint(0, V, (2, 6))
    states = step.initial_states(2)
    with torch.no_grad():
        logits = []
        for t in range(x.shape[1]):
            scores, states = step(x[:, t : t + 1], states)
            logits.append(scores)
        torch.testing.assert_close(torch.stack(logits, dim=1), model(x).logits, rtol=1e-5, atol=1e-5)


def test_cache_and_padding_are_refused() -> None:
    model = _model('lstm')
    x = torch.randint(0, V, (1, 4))
    with pytest.raises(ValueError, match='no cache'):
        model(x, use_cache=True)
    with pytest.raises(ValueError, match='padding'):
        model(x, attention_mask=torch.tensor([[1, 1, 1, 0]]))


def test_research_train_reads_the_body_from_a_config_file(train_config: dict[str, Any], tmp_path: Path) -> None:
    config = {
        'model_type': 'static_lm',
        'input_embedding': 'static_small',
        'output_embedding': 'learned',
        'text_config': {
            'model_type': 'recurrent_body',
            'cell': 'lstm',
            'hidden_size': 32,
            'num_hidden_layers': 2,
            'max_position_embeddings': 8,
        },
    }
    model_file = tmp_path / 'model.json'
    model_file.write_text(json.dumps(config))
    train_config = {key: value for key, value in train_config.items() if key not in ('model_type', 'config_overrides')}
    train_config |= {'config_name': str(model_file), 'max_steps': 60, 'logging_steps': 60, 'custom_lr_scheduler': None}
    flags = [arg for key, value in train_config.items() if value is not None for arg in (f'--{key}', str(value))]
    output_dir = train(parse_arguments(flags))
    model = AutoModelForCausalLM.from_pretrained(output_dir)
    assert isinstance(model.model.text_model, RecurrentBody)
    # The text is one repeated line of distinct tokens, which a trained model predicts well below chance (ln 40, 3.7).
    blocks = torch.arange(FIRST_WORD_ID, FIRST_WORD_ID + 8)[None]
    assert model(blocks, labels=blocks).loss.item() < 2.0
