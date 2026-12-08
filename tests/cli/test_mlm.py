"""`staticlms train` with `mlm`: a masked language model trained on masked blocks."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from datasets import Dataset
from transformers import AutoModelForMaskedLM

from staticlms import StaticLMForMaskedLM
from staticlms.cli.arguments import ArgumentsError
from staticlms.cli.train import build_trainer, train
from staticlms.model_card import PLACEHOLDER
from staticlms.trainer import MASKS_BY_STEP
from tests.cli.conftest import Parse, run_card_usage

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
    del train_config['model_type'], train_config['config_overrides'], train_config['text_config_overrides']
    return train_config | {'config_name': str(path), 'mlm': True}


def test_tiny_masked_lm_run_lowers_the_loss(mlm_config: dict[str, Any], parse: Parse, tmp_path: Path) -> None:
    # A masked token follows only from its neighbours, which takes longer to learn than the next token.
    trainer = build_trainer(parse(mlm_config | {'max_steps': 300, 'logging_steps': 25}))
    assert isinstance(trainer.model, StaticLMForMaskedLM)

    trainer.train()
    trainer.save_model(str(tmp_path / 'final'))

    losses = [entry['loss'] for entry in trainer.state.log_history if 'loss' in entry]
    assert len(losses) == 12
    # The text repeats one line, so a masked token follows from its left neighbour (ln 40 = 3.7 at chance).
    assert losses[-1] < losses[0] - 0.5
    assert isinstance(AutoModelForMaskedLM.from_pretrained(tmp_path / 'final'), StaticLMForMaskedLM)


def test_collator_never_masks_special_tokens(mlm_config: dict[str, Any], parse: Parse) -> None:
    # At probability 1 every token the collator may choose is chosen, so what is left alone is what it excludes.
    # An unknown word becomes [UNK], which the tokenizer's own special_tokens_mask would leave to be masked.
    Path(mlm_config['train_file']).write_text('w0 w1 unknown w2 [MASK] w3\n' * 50)
    trainer = build_trainer(parse(mlm_config | {'mlm_probability': 1.0}))
    # The blocks hold input_ids alone: the collator makes the labels and finds the special tokens itself.
    assert isinstance(trainer.train_dataset, Dataset) and trainer.train_dataset.column_names == ['input_ids']
    blocks = [trainer.train_dataset[i] for i in range(16)]
    original = torch.tensor([block['input_ids'] for block in blocks])

    batch = trainer.data_collator(blocks)

    special = torch.isin(original, SPECIAL_IDS)
    assert set(original[special].tolist()) == {1, 2, 3, 4} and not special.all()
    assert torch.equal(batch['labels'][special], torch.full_like(original[special], -100))
    assert torch.equal(batch['input_ids'][special], original[special])
    assert torch.equal(batch['labels'][~special], original[~special])


def test_mlm_probability_needs_mlm(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ValueError, match='mlm_probability=0.3 applies only with mlm=true'):
        parse(train_config | {'mlm_probability': 0.3})


def test_mlm_needs_a_model_with_a_masked_lm(train_config: dict[str, Any], parse: Parse) -> None:
    del train_config['config_overrides'], train_config['text_config_overrides']
    with pytest.raises(ValueError, match='Unrecognized configuration class .*GPT2Config.* AutoModelForMaskedLM'):
        build_trainer(parse(train_config | {'model_type': 'gpt2', 'mlm': True}))


def test_masked_lm_run_counts_input_tokens_as_steps_times_blocks(mlm_config: dict[str, Any], parse: Parse) -> None:
    trainer = build_trainer(parse(mlm_config | {'max_steps': 6, 'logging_steps': 2}))
    trainer.train()

    block_size, blocks_per_step = 8, 16  # max_position_embeddings and per_device_train_batch_size of the fixture
    logged = [
        (entry['step'], entry['num_input_tokens_seen']) for entry in trainer.state.log_history if 'loss' in entry
    ]
    assert logged == [(step, step * blocks_per_step * block_size) for step in (2, 4, 6)]
    assert trainer.state.num_input_tokens_seen == 6 * blocks_per_step * block_size


def test_mlm_arguments_are_converted_from_the_file_and_the_flags(mlm_config: dict[str, Any], parse: Parse) -> None:
    assert parse(mlm_config | {'mlm_probability': 0.15}).data_args.mlm_probability == 0.15
    data_args = parse(mlm_config | {'mlm': False}, '--mlm', 'true', '--mlm_probability', '0.3').data_args
    assert (data_args.mlm, data_args.mlm_probability) == (True, 0.3)
    assert parse(mlm_config | {'mlm': 'true'}).data_args.mlm is True
    with pytest.raises(
        ArgumentsError, match="mlm: Input should be a valid boolean, unable to interpret input \\(got 'maybe'\\)"
    ):
        parse(mlm_config | {'mlm': 'maybe'})


def test_the_card_usage_runs_against_the_saved_directory(mlm_config: dict[str, Any], parse: Parse) -> None:
    # Room for the example's sentence with [CLS] and [SEP].
    model_config = json.loads(Path(mlm_config['config_name']).read_text())
    model_config['text_config']['max_position_embeddings'] = 16
    Path(mlm_config['config_name']).write_text(json.dumps(model_config))
    output_dir = train(parse(mlm_config | {'max_steps': 1}))

    # The fill-mask example; the sentence-transformers one runs only where that library is installed.
    assert run_card_usage(output_dir) >= 1


def test_the_cards_sentence_encoder_takes_a_text_longer_than_the_model(
    mlm_config: dict[str, Any], parse: Parse
) -> None:
    pytest.importorskip('sentence_transformers')
    model_config = json.loads(Path(mlm_config['config_name']).read_text())
    model_config['text_config']['max_position_embeddings'] = 16
    Path(mlm_config['config_name']).write_text(json.dumps(model_config))
    output_dir = train(parse(mlm_config | {'max_steps': 1}))
    examples = re.findall(r'```python\n(.*?)```', (output_dir / 'README.md').read_text(), re.DOTALL)
    (example,) = [example for example in examples if 'sentence_transformers' in example]
    # 40 words: without the model's length limit, sentence-transformers passes them all and the model raises.
    code = example.replace(PLACEHOLDER, str(output_dir)).replace("'The cat sat on the mat.'", "' '.join(['w1'] * 40)")

    subprocess.run([sys.executable, '-c', code], check=True, env=os.environ | {'HF_HUB_OFFLINE': '1'})


def test_the_trainer_masks_the_training_batches(mlm_config: dict[str, Any], parse: Parse) -> None:
    # Each block of 8 is one line, [CLS] w0 w1 [UNK] w2 [MASK] w3 [SEP]: at probability 1 its four words are chosen.
    Path(mlm_config['train_file']).write_text('w0 w1 unknown w2 [MASK] w3\n' * 50)
    trainer = build_trainer(parse(mlm_config | {'mlm_probability': 1.0}))

    [batch], _ = trainer.get_batch_samples(iter(trainer.get_train_dataloader()), 1, trainer.args.device)

    words = [5, 6, 7, 8]  # w0 w1 w2 w3
    assert batch['labels'].tolist() == [[-100, words[0], words[1], -100, words[2], -100, words[3], -100]] * 16
    assert batch['input_ids'][:, [0, 3, 5, 7]].tolist() == [[2, 1, 4, 3]] * 16
    assert (batch['input_ids'][:, [1, 2, 4, 6]] == 4).float().mean() > 0.6  # 80% become [MASK]
    # Evaluation keeps the collator, which masks.
    assert isinstance(trainer.train_dataset, Dataset)
    assert trainer.data_collator([trainer.train_dataset[0]])['labels'].tolist() == [batch['labels'][0].tolist()]


def _drop_the_mark_of_masks_by_step(checkpoint: Path) -> None:
    """Make `checkpoint` look written by staticlms before the trainer drew the masks from a generator seeded by the
    step: it lacks the mark."""
    (checkpoint / MASKS_BY_STEP).unlink()


def test_a_masked_lm_checkpoint_of_older_code_is_not_resumed(mlm_config: dict[str, Any], parse: Parse) -> None:
    config = mlm_config | {'max_steps': 4, 'save_strategy': 'steps', 'save_steps': 2}
    build_trainer(parse(config)).train()
    checkpoint = Path(config['output_dir']) / 'checkpoint-2'
    _drop_the_mark_of_masks_by_step(checkpoint)

    with pytest.raises(ValueError, match='written by an older staticlms, which drew the masks of training from'):
        build_trainer(parse(config)).train(resume_from_checkpoint=str(checkpoint))


def test_a_causal_checkpoint_of_older_code_resumes(train_config: dict[str, Any], parse: Parse) -> None:
    # Causal training draws no masks: its checkpoints of older code hold all it draws.
    config = train_config | {'max_steps': 4, 'save_strategy': 'steps', 'save_steps': 2}
    build_trainer(parse(config)).train()
    checkpoint = Path(config['output_dir']) / 'checkpoint-2'
    _drop_the_mark_of_masks_by_step(checkpoint)

    resumed = build_trainer(parse(config))
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.state.global_step == 4
