import copy
import importlib.util
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from staticlms.cli.train import build_trainer
from staticlms.training_args import StaticLMTrainingArguments, per_device_batch_size
from tests.cli.conftest import Parse
from tests.cli.distributed_worker import run_workers
from tests.text_data import FIRST_WORD_ID, write_text

CONFIG_DIR = Path(__file__).parents[2] / 'examples' / 'config'


@pytest.mark.parametrize('shift', [False, True], ids=['same tables', 'rank 1 shifted'])
def test_training_starts_only_when_every_process_holds_the_same_static_table(
    train_config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shift: bool
) -> None:
    # DDP does not broadcast the table, a buffer, so a rank with other rows would train with them unnoticed.
    train_config.update(config_overrides='input_embedding=static', max_steps=2)
    del train_config['validation_file']
    monkeypatch.setenv('SHIFT_STATIC_TABLE', str(int(shift)))
    worker = str(Path(__file__).with_name('static_table_worker.py'))
    root = Path(__file__).parents[2]

    if shift:
        with pytest.raises(RuntimeError, match=r"static tables \['model.static_table'\] differ between the processes"):
            run_workers(train_config, tmp_path / 'ranks', nproc=2, num_batches=0, worker=worker, pythonpath=(root,))
    else:
        ranks = run_workers(
            train_config, tmp_path / 'ranks', nproc=2, num_batches=0, worker=worker, pythonpath=(root,)
        )
        assert all(any('train_loss' in entry for entry in rank['log_history']) for rank in ranks)


def test_every_process_reads_its_own_batch(tmp_path: Path) -> None:
    args = StaticLMTrainingArguments(output_dir=str(tmp_path), use_cpu=True)
    assert args.tensor_parallel_size() == 1


@pytest.mark.parametrize('autotp_size', [2, 0])
def test_deepspeed_autotp_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, autotp_size: int) -> None:
    monkeypatch.setenv('WORLD_SIZE', '2')
    deepspeed = {
        'zero_optimization': {'stage': 0, 'stage3_gather_16bit_weights_on_model_save': True},
        'tensor_parallel': {'autotp_size': autotp_size},
    }
    with pytest.raises(
        ValueError, match='AutoTP .* is not supported by StaticLM models; set parallelism_config.tp_size'
    ):
        StaticLMTrainingArguments(output_dir=str(tmp_path), use_cpu=True, deepspeed=deepspeed)


def test_per_device_batch_size_divides_exactly() -> None:
    assert per_device_batch_size(1024, data_parallel=4, accumulation_steps=2) == 128
    with pytest.raises(ValueError, match='not divisible'):
        per_device_batch_size(1024, data_parallel=3, accumulation_steps=1)


def test_global_batch_size_sets_the_per_device_size(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('WORLD_SIZE', '1')
    del train_config['per_device_train_batch_size']
    train_config.update(global_batch_size=16, gradient_accumulation_steps=2)
    args = parse(train_config).training_args
    assert args.per_device_train_batch_size == 8


def test_global_and_per_device_batch_sizes_are_exclusive(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['global_batch_size'] = 16
    with pytest.raises(ValueError, match='not both'):
        parse(train_config)
    train_config['per_device_train_batch_size'] = 8  # the default, but given
    with pytest.raises(ValueError, match='not both'):
        parse(train_config)
    del train_config['per_device_train_batch_size']
    assert parse(train_config).training_args.per_device_train_batch_size == 16


@pytest.mark.parametrize('batch', [{'global_batch_size': 16}, {}], ids=['global', 'per device'])
def test_split_batches_is_refused(train_config: dict[str, Any], parse: Parse, batch: dict[str, int]) -> None:
    # It splits each batch across the processes, so the logged batch_size and consumed_samples would be too large.
    if batch:
        del train_config['per_device_train_batch_size']
    train_config.update(accelerator_config={'split_batches': True}, **batch)
    with pytest.raises(ValueError, match='split_batches splits each batch across the processes'):
        parse(train_config)


@pytest.mark.parametrize('section', ['optimizer', 'scheduler'])
def test_deepspeed_optimizer_and_scheduler_sections_are_rejected(tmp_path: Path, section: str) -> None:
    with pytest.raises(ValueError, match=section):
        StaticLMTrainingArguments(output_dir=str(tmp_path), use_cpu=True, deepspeed={section: {'type': 'AdamW'}})


def test_deepspeed_chosen_through_accelerate_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('ACCELERATE_USE_DEEPSPEED', 'true')
    with pytest.raises(ValueError, match='with the deepspeed argument'):
        StaticLMTrainingArguments(output_dir=str(tmp_path), use_cpu=True)


def test_global_batch_size_rejects_auto_find_batch_size(train_config: dict[str, Any], parse: Parse) -> None:
    del train_config['per_device_train_batch_size']
    train_config.update(global_batch_size=16, auto_find_batch_size=True)
    with pytest.raises(ValueError, match='auto_find_batch_size'):
        parse(train_config)


@pytest.mark.skipif(importlib.util.find_spec('deepspeed') is not None, reason='checks the error without DeepSpeed')
def test_deepspeed_without_the_extra_names_it(tmp_path: Path) -> None:
    with pytest.raises(ImportError, match=re.escape('staticlms[distributed]')):
        StaticLMTrainingArguments(
            output_dir=str(tmp_path), use_cpu=True, deepspeed=str(CONFIG_DIR / 'train/ds_config/ds_zero1.json')
        )


@pytest.mark.parametrize('dispatch_batches', [True, False], ids=['rank 0 reads', 'every rank reads'])
def test_ddp_splits_the_global_batch_without_duplicates(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatch_batches: bool
) -> None:
    # Distinct blocks: random words, so equal ids mean the same block was read twice.
    write_text(Path(train_config['train_file']), np.random.default_rng(1).integers(FIRST_WORD_ID, 40, (200, 100)))
    del train_config['per_device_train_batch_size']
    train_config.update(
        global_batch_size=16,
        max_steps=4,
        logging_steps=1,
        accelerator_config={'dispatch_batches': dispatch_batches},
    )
    del train_config['validation_file']

    monkeypatch.delenv('WORLD_SIZE', raising=False)
    single = build_trainer(parse(copy.deepcopy(train_config)))
    reference = []
    for batch in single.get_train_dataloader():
        reference.append(batch['input_ids'].tolist())
        if len(reference) == 3:
            break
    single.train()
    single_losses = [entry['loss'] for entry in single.state.log_history if 'loss' in entry]

    ranks = run_workers(train_config, tmp_path, nproc=2, num_batches=3)

    assert [rank['per_device_train_batch_size'] for rank in ranks] == [8, 8]
    for step, global_batch in enumerate(reference):
        first, second = ranks[0]['batches'][step], ranks[1]['batches'][step]
        assert not {tuple(w) for w in first} & {tuple(w) for w in second}
        assert first + second == global_batch
    # Same blocks and the same initial weights: the averaged gradient is that of the global batch.
    losses = [entry['loss'] for entry in ranks[0]['log_history'] if 'loss' in entry]
    assert losses == pytest.approx(single_losses, abs=1e-5)
    logged = [entry for entry in ranks[0]['log_history'] if 'samples_per_second' in entry]
    for entry in logged:
        assert entry['samples_per_second'] * entry['seconds_per_step'] == pytest.approx(16)
        assert entry['tokens_per_second'] * entry['seconds_per_step'] == pytest.approx(16 * 8)
        assert entry['num_input_tokens_seen'] == entry['step'] * 16 * 8
