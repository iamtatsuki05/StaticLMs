import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from staticlms import sources
from staticlms.cli.train import build_trainer
from tests.cli.conftest import Parse, V
from tests.config_files import write_config
from tests.text_data import FIRST_WORD_ID


@pytest.fixture
def source_config(train_config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """`train_config` on two Parquet sources of random words instead of its text file, mixed 3 to 1."""
    monkeypatch.setattr(sources, 'UNIT_ROWS', 50)
    monkeypatch.setattr(sources, 'WINDOW_UNITS', 2)
    rng = np.random.default_rng(1)
    specs = []
    for name in ('web', 'books'):
        (tmp_path / name).mkdir()
        for n in range(3):
            texts = [
                ' '.join(f'w{i - FIRST_WORD_ID}' for i in rng.integers(FIRST_WORD_ID, V, rng.integers(2, 12)))
                for _ in range(300)
            ]
            ids = [f'{name}-{n}-{i}' for i in range(len(texts))]
            pq.write_table(pa.table({'text': texts, 'id': ids}), tmp_path / name / f'{n}.parquet', row_group_size=64)
        specs.append(f'{name}={tmp_path / name}/*.parquet')
    del train_config['train_file']
    return train_config | {
        'train_sources': specs,
        'train_source_weights': [3, 1],
        'source_workers': 1,
        'max_steps': 20,
        'max_train_samples': 20 * 16,
        'logging_steps': 5,
        'save_strategy': 'steps',
        'save_steps': 10,
        'dataloader_num_workers': 0,
    }


def _losses(trainer: Any) -> dict[int, float]:
    return {entry['step']: entry['loss'] for entry in trainer.state.log_history if 'loss' in entry}


def test_a_resumed_run_on_sources_continues_the_uninterrupted_one(source_config: dict[str, Any], parse: Parse) -> None:
    out = Path(source_config['output_dir'])
    full = build_trainer(parse(source_config))
    full.train()
    logs = [entry for entry in full.state.log_history if 'loss' in entry]
    assert [entry['source_tokens/web'] + entry['source_tokens/books'] for entry in logs] == [
        entry['step'] * 16 * 8 for entry in logs
    ]
    assert logs[-1]['source_tokens/web'] == 3 * logs[-1]['source_tokens/books']
    assert all(0 <= entry['data_wait_share'] <= 1 for entry in logs)
    record = json.loads((out / 'data_sources' / sources.RECORD).read_text())
    assert [source['weight'] for source in record['sources']] == [3, 1] and record['total_blocks'] == 320

    resumed = build_trainer(parse(source_config))
    resumed.train(resume_from_checkpoint=str(out / 'checkpoint-10'))
    assert isinstance(resumed.train_dataset, sources.SourceStream) and resumed.train_dataset.start_block == 10 * 16
    # On the CPU every step is deterministic: the same blocks give the same losses to the last bit.
    after = {step: loss for step, loss in _losses(full).items() if step > 10}
    assert after == {step: loss for step, loss in _losses(resumed).items() if step > 10} and len(after) == 2


def test_steps_follow_from_the_budget(source_config: dict[str, Any], parse: Parse) -> None:
    del source_config['max_steps']
    assert build_trainer(parse(source_config)).args.max_steps == 20
    source_config['max_steps'] = 21
    with pytest.raises(ValueError, match='need 336 blocks'):
        build_trainer(parse(source_config))


def test_sources_are_read_by_the_main_process_alone(source_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ValueError, match='main process alone'):
        build_trainer(parse(source_config | {'accelerator_config': {'dispatch_batches': False}}))


def test_sources_refuse_dataloader_workers(source_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ValueError, match='dataloader_num_workers must be 0'):
        build_trainer(parse(source_config | {'dataloader_num_workers': 2}))


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        ({'train_file': 'x.txt'}, 'not combined with'),
        ({'train_source_weights': [1]}, '1 weights for 2'),
        ({'train_sources': ['no name']}, 'NAME=PATH'),
    ],
)
def test_source_arguments_are_checked(
    source_config: dict[str, Any], parse: Parse, change: dict[str, Any], message: str
) -> None:
    with pytest.raises(Exception, match=message):
        parse(source_config | change)


def test_source_settings_need_sources(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(Exception, match='apply only with train_sources'):
        parse(train_config | {'source_workers': 2})


def test_excluded_documents_are_logged(source_config: dict[str, Any], parse: Parse, tmp_path: Path) -> None:
    (tmp_path / 'held_out.txt').write_text('web-0-1\nweb-0-7\nbooks-0-2\n')
    trainer = build_trainer(parse(source_config | {'source_exclude_ids': str(tmp_path / 'held_out.txt')}))
    trainer.train()
    last = [entry for entry in trainer.state.log_history if 'loss' in entry][-1]
    assert last['source_excluded/web'] == 2 and last['source_excluded/books'] == 1


def test_an_empty_exclusion_list_is_refused(source_config: dict[str, Any], parse: Parse, tmp_path: Path) -> None:
    (tmp_path / 'empty.txt').write_text('\n')
    with pytest.raises(ValueError, match='lists no id'):
        build_trainer(parse(source_config | {'source_exclude_ids': str(tmp_path / 'empty.txt')}))


def _run(config: Path, *flags: str) -> subprocess.Popen[bytes]:
    code = 'import sys; from staticlms.cli import main; main(sys.argv[1:])'
    return subprocess.Popen([sys.executable, '-c', code, 'train', str(config), *flags], stderr=subprocess.DEVNULL)


def _logged_losses(output: Path) -> dict[int, float]:
    last = max(output.glob('checkpoint-*'), key=lambda path: int(path.name.split('-')[1]))
    history = json.loads((last / 'trainer_state.json').read_text())['log_history']
    return {entry['step']: entry['loss'] for entry in history if 'loss' in entry}


def test_a_mixture_of_many_sources_killed_without_warning_resumes_to_the_same_losses(
    source_config: dict[str, Any], tmp_path: Path
) -> None:
    rng = np.random.default_rng(4)
    specs, weights = [], []
    for n in range(12):
        (tmp_path / f'crawl{n}').mkdir()
        texts = [' '.join(f'w{i - FIRST_WORD_ID}' for i in rng.integers(FIRST_WORD_ID, V, 9)) for _ in range(200)]
        pq.write_table(pa.table({'text': texts}), tmp_path / f'crawl{n}' / '0.parquet')
        # Opened through fsspec, as remote files are with source_download false.
        specs.append(f'crawl{n}=simplecache::file://{tmp_path / f"crawl{n}" / "0.parquet"}')
        weights.append(int(rng.integers(1, 6)))
    config = source_config | {
        'train_sources': specs,
        'train_source_weights': weights,
        'max_steps': 40,
        'max_train_samples': 40 * 16,
        'logging_steps': 1,
        'save_steps': 5,
        'source_exhausted': 'repeat',
        'source_download': False,
        'source_window_units': 1,
    }
    config.pop('output_dir')
    path = write_config(tmp_path / 'train.yaml', config)
    assert _run(path, '--output_dir', str(tmp_path / 'unbroken')).wait() == 0

    killed = tmp_path / 'killed'
    process = _run(path, '--output_dir', str(killed))
    while not (killed / 'checkpoint-15' / 'trainer_state.json').exists():
        assert process.poll() is None, 'the run ended before it could be killed'
        time.sleep(0.05)
    os.kill(process.pid, signal.SIGKILL)  # no warning: in a step, or in the middle of writing a checkpoint
    process.wait()
    complete = max(
        (p for p in killed.glob('checkpoint-*') if (p / 'trainer_state.json').exists()),
        key=lambda p: int(p.name.split('-')[1]),
    )
    resumed = _run(path, '--output_dir', str(killed), '--resume_from_checkpoint', str(complete))
    assert resumed.wait() == 0
    step = int(complete.name.split('-')[1])
    unbroken, after = _logged_losses(tmp_path / 'unbroken'), _logged_losses(killed)
    assert {s: v for s, v in after.items() if s > step} == {s: v for s, v in unbroken.items() if s > step}
    assert len([s for s in after if s > step]) == 40 - step


def test_tokenize_rows_handles_nulls_all_blank_units_and_rejects_non_strings(tmp_path: Path) -> None:
    from tests.text_data import save_tokenizer

    tokenizer = save_tokenizer(tmp_path / 'tok', V)
    blank_and_null = tmp_path / 'blank_null.parquet'
    pq.write_table(pa.table({'text': pa.array([None, '', '   ', None], type=pa.string())}), blank_and_null)
    empty_blocks = sources.tokenize_rows(str(blank_and_null), 0, tokenizer, 8, True)
    assert empty_blocks.shape == (0, 8) and empty_blocks.dtype == np.uint16

    mixed_null = tmp_path / 'mixed_null.parquet'
    pq.write_table(
        pa.table({'text': pa.array([None, 'w0 w1 w2 w3 w4 w5 w6', '  '], type=pa.string()), 'id': ['a', 'b', 'c']}),
        mixed_null,
    )
    got = sources.tokenize_rows(str(mixed_null), 0, tokenizer, 8, True)
    assert got.shape == (1, 8)
    excluded_all = sources.tokenize_rows(str(mixed_null), 0, tokenizer, 8, True, exclude=frozenset({'b'}))
    assert excluded_all.shape == (0, 8)

    bad_type = tmp_path / 'ints.parquet'
    pq.write_table(pa.table({'text': [1, 2, 3]}), bad_type)
    with pytest.raises(sources.SourceDataError, match='must hold strings'):
        sources.tokenize_rows(str(bad_type), 0, tokenizer, 8, True)


def test_remote_unit_reads_fail_immediately_on_data_errors_without_retrying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.text_data import save_tokenizer

    tokenizer = save_tokenizer(tmp_path / 'tok', V)
    sleeps: list[float] = []
    monkeypatch.setattr(sources.time, 'sleep', sleeps.append)

    bad_parquet = tmp_path / 'corrupt.parquet'
    bad_parquet.write_bytes(b'not a parquet file')
    non_string = tmp_path / 'ints.parquet'
    pq.write_table(pa.table({'text': [10, 20]}), non_string)

    sources._start_worker(tokenizer, 8, True, None, (10, 1024), frozenset(), footers=2)
    try:
        with pytest.raises(sources.SourceDataError, match='must hold strings'):
            sources._unit_blocks(f'simplecache::file://{non_string}', False, 0)
        assert sleeps == []
        with pytest.raises(pa.ArrowInvalid):
            sources._unit_blocks(f'simplecache::file://{bad_parquet}', False, 0)
        assert sleeps == [2.0]
    finally:
        sources._WORKER = None


def test_source_stream_supports_vocabularies_above_uint16(tmp_path: Path) -> None:
    from transformers import BertTokenizer

    vocab_size = 65540
    vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', *(f'w{i}' for i in range(vocab_size - 5))]
    tokenizer = BertTokenizer(vocab={token: i for i, token in enumerate(vocab)})
    assert sources.id_dtype(len(tokenizer)) is np.uint32

    path = tmp_path / 'high.parquet'
    pq.write_table(pa.table({'text': ['w65530 w65531 w65532 w65533 w65534'] * 4}), path)
    stream = sources.SourceStream(
        [sources.Source('web', (str(path),))],
        tokenizer,
        block_size=4,
        add_special_tokens=True,
        seed=0,
        total_blocks=3,
        workers=1,
    )
    rows = [row['input_ids'] for row in stream]
    assert len(rows) == 3 and any((row > 65535).any() for row in rows)
