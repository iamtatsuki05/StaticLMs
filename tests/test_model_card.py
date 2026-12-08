from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub import ModelCard

from staticlms import (
    StaticLMConfig,
    StaticLMForCausalLM,
    StaticLMForMaskedLM,
    StaticLMForSequenceClassification,
    StaticLMModel,
)
from staticlms.model_card import MARKER, PLACEHOLDER, write_model_card
from tests.hub import FakeHub
from tests.text_configs import SMALL_GPT2

V, D = 11, 4
COMMIT, SHA256 = 'c' * 40, 'd' * 64


def _model(model_class: type[Any], **fields: Any) -> Any:
    text_config = SMALL_GPT2 | {'n_embd': 8, 'n_positions': 16}
    if model_class in (StaticLMForMaskedLM, StaticLMForSequenceClassification):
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
        vocab_size=V, embedding_size=D, text_config=text_config, **{'input_embedding': 'static'} | fields
    )
    tables = {} if config.output_embedding_size is None else {'output_static_table': torch.randn(V, 6)}
    return model_class(config, torch.randn(V, D), **tables)


@pytest.mark.parametrize(
    ('model_class', 'task'),
    [
        (StaticLMForCausalLM, 'text-generation'),
        (StaticLMForMaskedLM, 'fill-mask'),
        (StaticLMModel, 'feature-extraction'),
        (StaticLMForSequenceClassification, 'text-classification'),
    ],
)
def test_save_pretrained_writes_a_card_that_names_staticlms(tmp_path: Path, model_class: Any, task: str) -> None:
    _model(model_class).save_pretrained(tmp_path)

    card = ModelCard.load(tmp_path / 'README.md')
    assert card.data.library_name == 'staticlms'
    assert card.data.pipeline_tag == task
    assert card.data.tags == ['staticlms', 'static-embeddings', task]
    # Without the import, transformers does not know the architecture; without the task, the pipeline stops.
    assert 'pip install git+https://github.com/iamtatsuki05/StaticLMs' in card.text
    assert 'import staticlms' in card.text and f"pipeline('{task}'" in card.text
    assert ('SentenceTransformer' in card.text) == (model_class is StaticLMForMaskedLM)
    assert ("StaticLMGenerator.from_pretrained('<hub id or directory>', backend='onnx')" in card.text) == (
        model_class is StaticLMForCausalLM
    )
    assert ('output layer:' in card.text) == (task in ('text-generation', 'fill-mask'))


def test_the_card_of_a_language_model_the_onnx_export_refuses_leaves_out_the_onnx_backend(tmp_path: Path) -> None:
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=D,
        input_embedding='static',
        text_config=SMALL_GPT2 | {'n_embd': 8, 'n_positions': 16, 'sliding_window': 4},
    )
    StaticLMForCausalLM(config, torch.randn(V, D)).save_pretrained(tmp_path)

    card = ModelCard.load(tmp_path / 'README.md')
    assert card.data.pipeline_tag == 'text-generation'
    assert "pipeline('text-generation'" in card.text
    assert "backend='onnx'" not in card.text and 'export_onnx_model' not in card.text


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


HUB_INPUT = {'static_model_id': 'org/static', 'static_model_revision': COMMIT, 'static_model_sha256': SHA256}
HUB_OUTPUT = {
    'output_embedding_size': 6,
    'output_static_model_id': 'org/output',
    'output_static_model_revision': COMMIT,
    'output_static_model_sha256': SHA256,
}


@pytest.mark.parametrize(
    ('fields', 'base_model'),
    [
        # The layers learn their own rows: the model borrows the tokenizer only.
        ({'input_embedding': 'learned'} | HUB_INPUT, None),
        ({'input_embedding': 'static_init'} | HUB_INPUT, 'org/static'),
        ({'input_embedding': 'learned', 'output_embedding': 'static'} | HUB_INPUT, 'org/static'),
        ({'output_embedding': 'static', 'static_model_sha256': SHA256} | HUB_OUTPUT, 'org/output'),
        ({'output_embedding': 'static', 'static_table_random_seed': 3} | HUB_INPUT | HUB_OUTPUT, 'org/output'),
        ({'output_embedding': 'static'} | HUB_INPUT | HUB_OUTPUT, ['org/static', 'org/output']),
    ],
    ids=['learned', 'static_init', 'output reads the input table', 'local input', 'random input', 'both'],
)
def test_the_base_model_is_each_hub_table_the_model_reads(
    tmp_path: Path, fields: dict[str, Any], base_model: str | list[str] | None
) -> None:
    _model(StaticLMForCausalLM, **fields).save_pretrained(tmp_path)

    assert ModelCard.load(tmp_path / 'README.md').data.base_model == base_model


def test_the_card_of_the_body_has_no_output_layer(tmp_path: Path) -> None:
    _model(StaticLMModel).save_pretrained(tmp_path)

    assert 'output layer' not in ModelCard.load(tmp_path / 'README.md').text


def test_the_card_names_no_directory_it_cannot_take_from_its_last_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    _model(StaticLMForCausalLM).save_pretrained('.')

    text = (tmp_path / 'README.md').read_text()
    assert '# StaticLM model' in text and tmp_path.name not in text
    # Without a Hub id the examples hold a placeholder and say to replace it.
    assert f"model='{PLACEHOLDER}'" in text and f'Replace `{PLACEHOLDER}`' in text


def test_saving_another_model_rewrites_the_card_staticlms_wrote(tmp_path: Path) -> None:
    _model(StaticLMForCausalLM).save_pretrained(tmp_path)

    _model(StaticLMForMaskedLM).save_pretrained(tmp_path)

    card = ModelCard.load(tmp_path / 'README.md')
    assert card.data.pipeline_tag == 'fill-mask'


def test_a_trainer_checkpoint_gets_no_card(tmp_path: Path) -> None:
    _model(StaticLMForCausalLM).save_pretrained(tmp_path / 'checkpoint-2')

    assert not (tmp_path / 'checkpoint-2' / 'README.md').exists()


@pytest.mark.parametrize('model_class', [StaticLMForCausalLM, StaticLMModel])
def test_push_to_hub_uploads_the_staticlms_card_naming_the_repository(hub: FakeHub, model_class: Any) -> None:
    _model(model_class).push_to_hub('user/tiny', tags=['mine'])

    card = ModelCard.load(hub.downloads_of('user/tiny') / 'README.md')
    assert MARKER in card.content and card.data.library_name == 'staticlms'
    assert card.data.tags == ['staticlms', 'static-embeddings', model_class.card_pipeline_tag, 'mine']
    assert '# user/tiny' in card.text and PLACEHOLDER not in card.text
    assert hub.files('user/tiny') == [
        'README.md',
        'config.json',
        *(['generation_config.json'] * (model_class is StaticLMForCausalLM)),
        'model.safetensors',
    ]


def test_save_pretrained_with_push_to_hub_uploads_the_staticlms_card_it_keeps(hub: FakeHub, tmp_path: Path) -> None:
    _model(StaticLMForCausalLM).save_pretrained(tmp_path / 'tiny', push_to_hub=True, repo_id='user/tiny')

    card = ModelCard.load(hub.downloads_of('user/tiny') / 'README.md')
    assert MARKER in card.content and card.data.library_name == 'staticlms'
    assert "model='user/tiny'" in card.text
    assert (tmp_path / 'tiny' / 'README.md').read_text() == hub.text('user/tiny')


def test_push_to_hub_keeps_a_hub_card_staticlms_did_not_write_and_adds_the_tags(hub: FakeHub) -> None:
    hub.repos['user/tiny'] = {'README.md': b'---\nlicense: mit\ntags:\n- mine\n---\n\nMy own words.\n'}

    _model(StaticLMForCausalLM).push_to_hub('user/tiny')

    card = ModelCard.load(hub.downloads_of('user/tiny') / 'README.md')
    assert card.text.strip() == 'My own words.'
    assert card.data.license == 'mit' and card.data.tags == ['mine', 'staticlms']


def test_push_to_hub_keeps_a_card_the_trainer_wrote(hub: FakeHub, tmp_path: Path) -> None:
    model = _model(StaticLMForCausalLM)
    model.save_pretrained(tmp_path)
    write_model_card(model, tmp_path, model_id='user/tiny', license='mit', hyperparameters={'learning_rate': 0.002})
    hub.repos['user/tiny'] = {'README.md': (tmp_path / 'README.md').read_bytes()}

    model.push_to_hub('user/tiny', tags=['mine'])

    card = ModelCard.load(hub.downloads_of('user/tiny') / 'README.md')
    assert MARKER in card.content and card.data.license == 'mit' and '- learning_rate: 0.002' in card.text
    assert card.data.tags == ['staticlms', 'static-embeddings', 'text-generation', 'mine']


def test_rwkv7_card_includes_onnx_section_and_recorded_start_token(tmp_path: Path) -> None:
    from tests.text_configs import SMALL_RWKV7

    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=SMALL_RWKV7)
    model = StaticLMForCausalLM(config, torch.randn(V, D))
    model.config.text_start_token_id = 2
    model.save_pretrained(tmp_path)

    card = ModelCard.load(tmp_path / 'README.md')
    assert "StaticLMGenerator.from_pretrained('<hub id or directory>', backend='onnx')" in card.text
    assert 'use_cache=False' in card.text
    assert "ids = [[2, *tokenizer('The history of', add_special_tokens=False)['input_ids']]]" in card.text
