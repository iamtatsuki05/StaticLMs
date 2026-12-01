"""`staticlm-train` with `mlm`: a masked language model trained on masked windows."""

import json
from itertools import islice
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoModelForMaskedLM

from staticlm import StaticLMForMaskedLM
from staticlm.data.window_dataset import RandomWindowDataset
from staticlm.train.arguments import parse_arguments
from staticlm.train.run import build_trainer
from tests.staticlm.train.conftest import Parse

MLM_CONFIG = Path(__file__).parents[3] / 'config' / 'train' / 'mlm_static.yaml'
SPECIAL_IDS = torch.tensor([0, 1, 2, 3, 4])  # [PAD], [UNK], [CLS], [SEP], [MASK] in the fixture's vocabulary


@pytest.fixture
def mlm_config(train_config: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    text_config = {
        'model_type': 'bert',
        'hidden_size': 32,
        'num_hidden_layers': 1,
        'num_attention_heads': 2,
        'intermediate_size': 64,
        'max_position_embeddings': 8,
        'vocab_size': 1,
        'hidden_dropout_prob': 0.0,
        'attention_probs_dropout_prob': 0.0,
    }
    path = tmp_path / 'mlm.json'
    path.write_text(json.dumps({'model_type': 'static_lm', 'input_embedding': 'static', 'text_config': text_config}))
    del train_config['model_type'], train_config['config_overrides']
    return train_config | {'config_name': str(path), 'mlm': True}


def test_tiny_masked_lm_run_lowers_the_loss(mlm_config: dict[str, Any], parse: Parse, tmp_path: Path) -> None:
    # A masked token follows only from its neighbours, which takes longer to learn than the next token.
    trainer = build_trainer(parse(mlm_config | {'max_steps': 300, 'logging_steps': 25}))
    assert isinstance(trainer.model, StaticLMForMaskedLM)

    trainer.train()
    trainer.save_model(str(tmp_path / 'final'))

    losses = [entry['loss'] for entry in trainer.state.log_history if 'loss' in entry]
    assert len(losses) == 12
    # The windows repeat 0..39, so a masked token is its left neighbour + 1 (ln 40 = 3.7 at chance).
    assert losses[-1] < losses[0] - 0.5
    assert isinstance(AutoModelForMaskedLM.from_pretrained(tmp_path / 'final'), StaticLMForMaskedLM)


def test_collator_never_masks_special_tokens(mlm_config: dict[str, Any], parse: Parse) -> None:
    # At probability 1 every token the collator may choose is chosen, so what is left alone is what it excludes.
    trainer = build_trainer(parse(mlm_config | {'mlm_probability': 1.0}))
    # Only the collator changes: the windows come from the dataset the language model reads.
    assert isinstance(trainer.train_dataset, RandomWindowDataset)
    windows = list(islice(iter(trainer.train_dataset), 16))
    original = torch.stack([window['input_ids'] for window in windows])

    batch = trainer.data_collator(windows)

    special = torch.isin(original, SPECIAL_IDS)
    assert special.any() and not special.all()
    assert torch.equal(batch['labels'][special], torch.full_like(original[special], -100))
    assert torch.equal(batch['input_ids'][special], original[special])
    assert torch.equal(batch['labels'][~special], original[~special])


def test_mlm_probability_needs_mlm(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ValueError, match='mlm_probability=0.3 applies only with mlm=true'):
        parse(train_config | {'mlm_probability': 0.3})


def test_mlm_needs_a_model_with_a_masked_lm(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ValueError, match='Unrecognized configuration class .*ReScanConfig.* AutoModelForMaskedLM'):
        build_trainer(parse(train_config | {'mlm': True}))


def test_masked_lm_run_counts_input_tokens_as_steps_times_windows(mlm_config: dict[str, Any], parse: Parse) -> None:
    trainer = build_trainer(parse(mlm_config | {'max_steps': 6, 'logging_steps': 2}))
    trainer.train()

    window_length, windows_per_step = 8, 16  # max_position_embeddings and per_device_train_batch_size of the fixture
    logged = [
        (entry['step'], entry['num_input_tokens_seen']) for entry in trainer.state.log_history if 'loss' in entry
    ]
    assert logged == [(step, step * windows_per_step * window_length) for step in (2, 4, 6)]
    assert trainer.state.num_input_tokens_seen == 6 * windows_per_step * window_length


def test_mlm_arguments_are_type_checked_in_the_file_and_converted_from_flags(
    mlm_config: dict[str, Any], parse: Parse
) -> None:
    assert parse(mlm_config | {'mlm_probability': 0.15}).data_args.mlm_probability == 0.15
    data_args = parse(mlm_config | {'mlm': False}, '--mlm', 'true', '--mlm_probability', '0.3').data_args
    assert (data_args.mlm, data_args.mlm_probability) == (True, 0.3)
    with pytest.raises(ValueError, match="mlm must be bool, got 'true'"):
        parse(mlm_config | {'mlm': 'true'})


def test_shipped_masked_lm_config_resolves() -> None:
    data_args = parse_arguments([str(MLM_CONFIG)]).data_args
    assert (data_args.mlm, data_args.mlm_probability) == (True, 0.15)
