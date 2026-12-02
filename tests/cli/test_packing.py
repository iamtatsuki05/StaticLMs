"""`staticlm-train` with `packing`: whole texts packed into rows, for a causal and a masked language model."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from datasets import Dataset

from staticlm import StaticLMForCausalLM, StaticLMForMaskedLM
from staticlm.cli.train import build_trainer
from staticlm.data import mean_row_length
from tests.cli.conftest import LINE, Parse
from tests.text_data import write_text

BLOCK = 16
BERT = {
    'model_type': 'bert',
    'hidden_size': 32,
    'num_hidden_layers': 1,
    'num_attention_heads': 2,
    'intermediate_size': 64,
    'max_position_embeddings': BLOCK,
    'vocab_size': 1,
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
}


@pytest.fixture
def packed_config(train_config: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """A GPT-2 causal language model on texts of 1 to 10 words in counting order (3 to 12 tokens), packed in 16s."""
    rng = np.random.default_rng(0)
    lines = []
    for _ in range(600):
        start, length = rng.integers(0, len(LINE) - 10), rng.integers(1, 11)
        lines.append(LINE[start : start + length])
    write_text(Path(train_config['train_file']), lines)
    write_text(Path(train_config['validation_file']), lines[:40])
    del train_config['config_overrides']
    return train_config | {
        'model_type': 'static_lm',
        'text_config_overrides': f'n_embd=32,n_layer=1,n_head=2,n_positions={BLOCK}',
        'packing': True,
    }


def _losses(trainer: Any) -> list[float]:
    return [entry['loss'] for entry in trainer.state.log_history if 'loss' in entry]


def test_packed_causal_lm_run_lowers_the_loss(packed_config: dict[str, Any], parse: Parse) -> None:
    trainer = build_trainer(parse(packed_config | {'eval_strategy': 'steps', 'eval_steps': 20}))
    assert isinstance(trainer.model, StaticLMForCausalLM)
    # The Trainer keeps seq_lengths for the collator, which turns them into document_ids for the model.
    assert isinstance(trainer.train_dataset, Dataset)
    assert trainer.train_dataset.column_names == ['input_ids', 'seq_lengths']
    batch = next(iter(trainer.get_train_dataloader()))
    assert set(batch) == {'input_ids', 'document_ids', 'labels'}
    assert batch['document_ids'].shape[1] == BLOCK

    trainer.train()

    losses = _losses(trainer)
    # Each next word follows from the one before it, except at the start of a text (ln 40 = 3.7 at chance).
    assert losses[-1] < losses[0] - 0.5
    assert all(np.isfinite(entry['eval_loss']) for entry in trainer.state.log_history if 'eval_loss' in entry)


def test_packed_masked_lm_run_lowers_the_loss(packed_config: dict[str, Any], parse: Parse, tmp_path: Path) -> None:
    path = tmp_path / 'mlm.json'
    path.write_text(json.dumps({'model_type': 'static_lm', 'input_embedding': 'static', 'text_config': BERT}))
    del packed_config['model_type'], packed_config['text_config_overrides']
    trainer = build_trainer(parse(packed_config | {'config_name': str(path), 'mlm': True, 'max_steps': 150}))
    assert isinstance(trainer.model, StaticLMForMaskedLM)

    trainer.train()

    losses = _losses(trainer)
    assert losses[-1] < losses[0] - 0.5


def test_packed_tokens_are_counted_without_the_padding(packed_config: dict[str, Any], parse: Parse) -> None:
    config = packed_config | {'max_steps': -1, 'num_train_epochs': 1, 'logging_steps': 2}
    trainer = build_trainer(parse(config))
    assert isinstance(trainer.train_dataset, Dataset)
    collate, batches = trainer.data_collator, []

    def collator(examples: list[dict[str, Any]]) -> dict[str, Any]:
        batches.append(collate(examples))
        return batches[-1]

    trainer.data_collator = collator

    trainer.train()

    real = [int((batch['document_ids'] >= 0).sum()) for batch in batches]
    assert sum(real) < sum(batch['input_ids'].numel() for batch in batches)  # the rows are padded to the longest
    logged = [(e['step'], e['num_input_tokens_seen']) for e in trainer.state.log_history if 'loss' in e]
    assert logged == [(step, sum(real[: int(step)])) for step, _ in logged]
    rows = trainer.train_dataset
    assert trainer.state.num_input_tokens_seen == sum(real) == round(mean_row_length(rows) * len(rows))


def test_a_packed_run_resumes_where_it_left_off(packed_config: dict[str, Any], parse: Parse) -> None:
    config = packed_config | {'max_steps': 10, 'logging_steps': 1, 'save_strategy': 'steps', 'save_steps': 5}
    full = build_trainer(parse(config))
    full.train()
    resumed = build_trainer(parse(config))
    resumed.train(resume_from_checkpoint=f'{config["output_dir"]}/checkpoint-5')

    # The resumed history starts with the checkpoint's own, steps 1 to 5.
    entries = [[e for e in t.state.log_history if 'loss' in e] for t in (full, resumed)]
    assert [e['step'] for e in entries[1]] == list(range(1, 11))
    assert [e['loss'] for e in entries[1]] == pytest.approx([e['loss'] for e in entries[0]], rel=1e-4)
    assert [e['num_input_tokens_seen'] for e in entries[1]] == [e['num_input_tokens_seen'] for e in entries[0]]
    assert full.model is not None and resumed.model is not None
    for name, weight in full.model.state_dict().items():
        torch.testing.assert_close(resumed.model.state_dict()[name], weight, rtol=1e-4, atol=1e-6)


def test_the_trainers_non_padding_count_counts_the_tokens_of_the_rows(
    packed_config: dict[str, Any], parse: Parse
) -> None:
    # The packed batches hold no attention_mask, so the Trainer counts the ids that are not [PAD].
    trainer = build_trainer(
        parse(packed_config | {'max_steps': -1, 'num_train_epochs': 1, 'include_num_input_tokens_seen': 'non_padding'})
    )
    assert isinstance(trainer.train_dataset, Dataset)
    trainer.train()

    assert trainer.state.num_input_tokens_seen == round(
        mean_row_length(trainer.train_dataset) * len(trainer.train_dataset)
    )


def test_unpacked_blocks_are_unchanged_by_the_packing_arguments(packed_config: dict[str, Any], parse: Parse) -> None:
    trainer = build_trainer(parse(packed_config | {'packing': False}))
    assert isinstance(trainer.train_dataset, Dataset)
    assert trainer.train_dataset.column_names == ['input_ids', 'labels']
    assert trainer.args.remove_unused_columns
    batch = next(iter(trainer.get_train_dataloader()))
    assert set(batch) == {'input_ids', 'labels'}
    assert batch['input_ids'].shape == (16, BLOCK)


def test_packing_refuses_a_transformer_with_local_attention_before_tokenizing(
    packed_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    modernbert = {
        'model_type': 'modernbert',
        'hidden_size': 32,
        'num_hidden_layers': 3,
        'num_attention_heads': 2,
        'intermediate_size': 64,
        'max_position_embeddings': BLOCK,
        'local_attention': 4,
        'vocab_size': 1,
        'pad_token_id': 0,
        'bos_token_id': None,
        'eos_token_id': None,
        'cls_token_id': None,
        'sep_token_id': None,
    }
    path = tmp_path / 'modernbert.json'
    path.write_text(json.dumps({'model_type': 'static_lm', 'input_embedding': 'static', 'text_config': modernbert}))
    del packed_config['model_type'], packed_config['text_config_overrides']
    monkeypatch.setattr('staticlm.cli.train.load_raw_dataset', lambda *args: pytest.fail('tokenized first'))
    with pytest.raises(
        ValueError,
        match="packing needs full attention in every layer, but modernbert has layers of 'sliding_attention'",
    ):
        build_trainer(parse(packed_config | {'config_name': str(path), 'mlm': True}))
