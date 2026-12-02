from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub import ModelCard

from staticlm import StaticLMConfig, StaticLMForCausalLM, StaticLMForMaskedLM, StaticLMModel
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG

V, D = 11, 4
COMMIT, SHA256 = 'c' * 40, 'd' * 64


def _model(model_class: type[StaticLMModel | StaticLMForCausalLM | StaticLMForMaskedLM], **record: Any) -> Any:
    text_config = DEFAULT_TEXT_CONFIG | {'n_embd': 8, 'n_positions': 16}
    if model_class is StaticLMForMaskedLM:
        text_config = {
            'model_type': 'bert',
            'hidden_size': 8,
            'num_hidden_layers': 1,
            'num_attention_heads': 2,
            'intermediate_size': 16,
            'max_position_embeddings': 16,
            'hidden_dropout_prob': 0.0,
            'attention_probs_dropout_prob': 0.0,
            'classifier_dropout': None,
        }
    config = StaticLMConfig(
        vocab_size=V, embedding_size=D, input_embedding='static', text_config=text_config, **record
    )
    return model_class(config, torch.randn(V, D))


@pytest.mark.parametrize(
    ('model_class', 'task'),
    [
        (StaticLMForCausalLM, 'text-generation'),
        (StaticLMForMaskedLM, 'fill-mask'),
        (StaticLMModel, 'feature-extraction'),
    ],
)
def test_save_pretrained_writes_a_card_that_names_staticlm(tmp_path: Path, model_class: Any, task: str) -> None:
    _model(model_class).save_pretrained(tmp_path)

    card = ModelCard.load(tmp_path / 'README.md')
    assert card.data.library_name == 'staticlm'
    assert card.data.pipeline_tag == task
    assert card.data.tags == ['staticlm', 'static-embeddings', task]
    # Without the import, transformers does not know the architecture; without the task, the pipeline stops.
    assert 'pip install git+https://github.com/iamtatsuki05/staticlm' in card.text
    assert 'import staticlm' in card.text and f"pipeline('{task}'" in card.text
    assert ('SentenceTransformer' in card.text) == (model_class is StaticLMForMaskedLM)


def test_the_card_names_a_hub_table_as_the_base_model(tmp_path: Path) -> None:
    record = {'static_model_id': 'org/static', 'static_model_revision': COMMIT, 'static_model_sha256': SHA256}
    _model(StaticLMForCausalLM, **record).save_pretrained(tmp_path)

    card = ModelCard.load(tmp_path / 'README.md')
    assert card.data.base_model == 'org/static'
    assert f'[org/static](https://huggingface.co/org/static) at commit `{COMMIT}`' in card.text
    assert SHA256 in card.text


@pytest.mark.parametrize(
    'record',
    [
        {'static_model_sha256': SHA256},
        # Noise from a seed is not the table of the named model.
        {'static_model_id': 'org/static', 'static_model_revision': COMMIT, 'static_model_sha256': SHA256}
        | {'static_table_random_seed': 3},
    ],
    ids=['local', 'random'],
)
def test_the_card_names_no_base_model_for_a_local_or_random_table(tmp_path: Path, record: dict[str, Any]) -> None:
    _model(StaticLMForCausalLM, **record).save_pretrained(tmp_path)

    card = ModelCard.load(tmp_path / 'README.md')
    assert card.data.base_model is None
    assert SHA256 in card.text
    assert ('noise from seed 3' in card.text) == ('static_table_random_seed' in record)


def test_the_card_tells_the_trained_parameters_from_the_values_in_the_weight_files(tmp_path: Path) -> None:
    model = _model(StaticLMForCausalLM)
    model.save_pretrained(tmp_path)

    text = ModelCard.load(tmp_path / 'README.md').text
    trained, table = model.num_parameters(), V * D
    assert f'Trained parameters: {trained:,}.' in text
    # The Hub counts every tensor in the safetensors file, the static table included.
    assert f'Values in the weight files: {trained + table:,}' in text and f'({table:,} values)' in text


def test_save_pretrained_keeps_a_card_already_in_the_directory(tmp_path: Path) -> None:
    (tmp_path / 'README.md').write_text('my own card\n')

    _model(StaticLMForCausalLM).save_pretrained(tmp_path)

    assert (tmp_path / 'README.md').read_text() == 'my own card\n'
