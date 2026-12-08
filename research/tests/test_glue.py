"""The GLUE runner on small in-memory datasets and a tiny StaticLM masked-LM checkpoint, offline and on the CPU."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from staticlms import StaticLMConfig, StaticLMForMaskedLM, load_static_table
from staticlms_research import glue
from staticlms_research.glue import TASKS, Task
from tests.text_data import FIRST_WORD_ID, save_tokenizer

V, D, H = 40, 8, 16
BERT = {
    'model_type': 'bert',
    'hidden_size': H,
    'num_hidden_layers': 1,
    'num_attention_heads': 2,
    'intermediate_size': 2 * H,
    'max_position_embeddings': 32,
    'vocab_size': 1,
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
}
TRAIN, DEV = 40, 16


def words(rng: np.random.Generator) -> str:
    return ' '.join(f'w{i}' for i in rng.integers(0, V - FIRST_WORD_ID, size=int(rng.integers(1, 7))))


def toy_task(task: Task, rng: np.random.Generator) -> datasets.DatasetDict:
    def split(size: int) -> datasets.Dataset:
        if task.num_labels == 1:
            labels = rng.uniform(0, 5, size).tolist()
        else:
            labels = rng.integers(0, task.num_labels, size).tolist()
        texts = {column: [words(rng) for _ in range(size)] for column in task.columns}
        return datasets.Dataset.from_dict(texts | {'label': labels, 'idx': list(range(size))})

    dev = {task.dev: split(DEV)} | ({task.mismatched: split(DEV)} if task.mismatched else {})
    return datasets.DatasetDict({'train': split(TRAIN)} | dev)


@pytest.fixture(autouse=True)
def toy_glue(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    data = {name: toy_task(task, rng) for name, task in TASKS.items()}
    monkeypatch.setattr(glue, 'load_task', lambda task: data[task.name])


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    """A randomly initialised StaticLM masked LM with its tokenizer, saved as training saves one."""
    torch.manual_seed(0)
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=BERT)
    directory = tmp_path / 'checkpoint'
    StaticLMForMaskedLM(config, torch.randn(V, D)).save_pretrained(directory)
    save_tokenizer(directory, V)
    return directory


def read(directory: Path) -> dict[str, dict[str, Any]]:
    return {path.name: json.loads(path.read_text()) for path in sorted(directory.glob('*.json'))}


def test_metrics_match_scikit_learn() -> None:
    metrics = pytest.importorskip('sklearn.metrics')
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 200)
    predictions = np.where(rng.random(200) < 0.7, labels, 1 - labels)
    classes, predicted_classes = rng.integers(0, 3, 200), rng.integers(0, 3, 200)

    assert glue.accuracy(predictions, labels) == pytest.approx(metrics.accuracy_score(labels, predictions))
    assert glue.f1(predictions, labels) == pytest.approx(metrics.f1_score(labels, predictions))
    assert glue.f1(np.zeros(4, int), np.zeros(4, int)) == metrics.f1_score([0] * 4, [0] * 4, zero_division=0)
    assert glue.matthews(predictions, labels) == pytest.approx(metrics.matthews_corrcoef(labels, predictions))
    assert glue.matthews(predicted_classes, classes) == pytest.approx(
        metrics.matthews_corrcoef(classes, predicted_classes)
    )
    assert glue.matthews(np.ones(200, int), labels) == metrics.matthews_corrcoef(labels, np.ones(200, int)) == 0

    scores, targets = rng.standard_normal(50), rng.standard_normal(50)
    assert glue.pearson(scores, targets) == pytest.approx(np.corrcoef(scores, targets)[0, 1])
    ranks = np.corrcoef(scores.argsort().argsort(), targets.argsort().argsort())[0, 1]
    assert glue.spearman(scores, targets) == pytest.approx(ranks)


def test_glue_averages_are_percentages_of_the_main_metrics() -> None:
    main = {'cola': 0.1, 'sst2': 0.9, 'mrpc': 0.8, 'qqp': 0.7, 'stsb': 0.6, 'mnli': 0.5, 'qnli': 0.4, 'rte': 0.3}

    assert glue.glue_averages(main) == pytest.approx({'glue8': 53.75, 'glue_l4': 62.5})
    assert glue.glue_averages(main | {'rte': 0.7}) == pytest.approx({'glue8': 58.75, 'glue_l4': 62.5})
    del main['cola']
    assert glue.glue_averages(main) == pytest.approx({'glue_l4': 62.5})


def test_a_short_run_of_every_task_writes_its_scores(
    checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(checkpoint.parent)
    model = checkpoint.name  # relative: every result records the model as given
    out = tmp_path / 'runs'
    common = ['--output_dir', str(out), '--learning_rates', '1e-3', '--batch_size', '16', '--device', 'cpu']
    glue.main(['finetune', model, *common, '--max_train_examples', '32'])

    records = read(out)
    assert sorted(records) == sorted(f'{name}_finetune-mean-b16-n32_lr0.001_s0.json' for name in TASKS)
    for name, task in TASKS.items():
        record = records[f'{name}_finetune-mean-b16-n32_lr0.001_s0.json']
        expected = set(task.metrics) | (
            {f'{metric}_mismatched' for metric in task.metrics} if task.mismatched else set()
        )
        assert set(record['metrics']) == expected
        assert all(math.isfinite(value) for value in record['metrics'].values())
        assert record['main_score'] == record['metrics'][task.main]
        assert (record['task'], record['mode'], record['pooling'], record['device']) == (
            name,
            'finetune',
            'mean',
            'cpu',
        )
        assert (record['train_examples'], record['scored_examples']) == (32, DEV)
        assert record['steps'] == 2 * task.epochs  # two batches of 16 per epoch
        assert record['examples_per_second'] > 0

    glue.main(['finetune', model, *common, '--tasks', 'rte', '--holdout', '0.1'])
    held_out = read(out)['rte_finetune-mean-b16-h0.1_lr0.001_s0.json']
    assert (held_out['holdout'], held_out['train_examples'], held_out['scored_examples']) == (0.1, 36, 4)


def test_a_run_whose_record_exists_is_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / 'runs'
    out.mkdir()
    (out / 'cola_finetune-mean-b32_lr0.0001_s0.json').write_text('{"kept": true}\n')
    ran = []

    def fake_finetune(run: glue.Run, *args: Any) -> dict[str, Any]:
        ran.append(run.file_name)
        return {'metrics': {}}

    monkeypatch.setattr(glue, 'finetune', fake_finetune)
    flags = ['--output_dir', str(out), '--tasks', 'cola', 'rte', '--learning_rates', '1e-4']
    glue.main(['finetune', 'model', *flags])

    assert ran == ['rte_finetune-mean-b32_lr0.0001_s0.json']
    assert json.loads((out / 'cola_finetune-mean-b32_lr0.0001_s0.json').read_text()) == {'kept': True}
    glue.main(['finetune', 'model', *flags])
    assert ran == ['rte_finetune-mean-b32_lr0.0001_s0.json']
    # Another protocol is another result, not one already done.
    glue.main(['finetune', 'model', *flags, '--pooling', 'cls', '--batch_size', '128'])
    assert ran[1:] == ['cola_finetune-cls-b128_lr0.0001_s0.json', 'rte_finetune-cls-b128_lr0.0001_s0.json']
    with pytest.raises(SystemExit):
        glue.main(['finetune', str(tmp_path / 'model'), *flags])


def test_shards_cover_every_item_once() -> None:
    def names(shard: tuple[int, int]) -> list[str]:
        return [run.file_name for run in glue.plan(list(TASKS), [1e-4, 3e-4], [0, 1, 2], 0.0, shard)]

    every = names((0, 1))
    shards = [names((index, 3)) for index in range(3)]

    assert len(every) == len(set(every)) == 8 * 2 * 3
    assert sorted(name for shard in shards for name in shard) == sorted(every)
    assert glue.parse_shard('1/3') == (1, 3)
    for bad in ('3/3', '1', 'a/b'):
        with pytest.raises(argparse.ArgumentTypeError):
            glue.parse_shard(bad)


def test_cbow_on_frozen_encoder_states(checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(checkpoint.parent)
    out = tmp_path / 'runs'
    flags = ['--output_dir', str(out), '--seeds', '0', '1', '--max_train_examples', '32', '--device', 'cpu']
    glue.main(['cbow', checkpoint.name, '--features', 'encoder', *flags])

    records = read(out)
    assert len(records) == 2 * len(TASKS)
    for name, task in TASKS.items():
        for seed in (0, 1):
            record = records[f'{name}_cbow-encoder-n32_lr0.001_s{seed}.json']
            assert (record['mode'], record['batch_size'], record['epochs']) == ('cbow-encoder', 128, task.cbow_epochs)
            assert record['steps'] == task.cbow_epochs  # 32 examples are one batch
            assert all(math.isfinite(value) for value in record['metrics'].values())

    def no_model(*args: Any) -> None:
        raise AssertionError('every run is done; the encoder need not be loaded')

    monkeypatch.setattr(glue, 'encoder_featurizer', no_model)
    glue.main(['cbow', checkpoint.name, '--features', 'encoder', *flags])


def test_encoder_vectors_leave_the_padding_out(checkpoint: Path) -> None:
    featurize = glue.encoder_featurizer(str(checkpoint), torch.device('cpu'))

    torch.testing.assert_close(featurize(['w1 w2', 'w3 w4 w5 w6 w7'])[:1], featurize(['w1 w2']))


def test_static_vectors_are_the_mean_of_the_rows_of_the_words(tmp_path: Path) -> None:
    rows = np.random.default_rng(0).standard_normal((V, D)).astype(np.float32)
    save_file({'embeddings': rows}, tmp_path / 'model.safetensors')
    save_tokenizer(tmp_path, V)
    table = load_static_table(tmp_path)

    vectors = glue.static_featurizer(str(tmp_path))(['w1 w2 w3', 'w4'])

    first = FIRST_WORD_ID
    torch.testing.assert_close(vectors[0], table[first + 1 : first + 4].mean(dim=0))
    torch.testing.assert_close(vectors[1], table[first + 4])


def test_the_table_takes_the_median_over_seeds(tmp_path: Path) -> None:
    main = {'cola': 0.1, 'sst2': 0.9, 'mrpc': 0.8, 'qqp': 0.7, 'stsb': 0.6, 'mnli': 0.5, 'qnli': 0.4, 'rte': 0.3}
    for name, value in main.items():
        for seed, offset in enumerate((0.0, 0.1, -0.2)):
            run = {'task': name, 'model': 'm', 'variant': 'finetune-mean-b32', 'learning_rate': 1e-4}
            metrics = {TASKS[name].main: value + offset} | ({'accuracy_mismatched': 0.6} if name == 'mnli' else {})
            run |= {'metrics': metrics, 'main_score': value + offset}
            (tmp_path / f'{name}_finetune-mean-b32_lr0.0001_s{seed}.json').write_text(json.dumps(run))
    (tmp_path / 'cola_finetune-mean-b32-h0.1_lr0.0001_s0.json').write_text(
        json.dumps(run | {'task': 'cola', 'variant': 'finetune-mean-b32-h0.1', 'main_score': 0.5})
    )

    full, holdout = glue.table([tmp_path])

    assert (full['variant'], holdout['variant']) == ('finetune-mean-b32', 'finetune-mean-b32-h0.1')
    assert full['scores'] == pytest.approx({name: 100 * value for name, value in main.items()} | {'mnli_mm': 60.0})
    assert full['seeds'] == dict.fromkeys([*main, 'mnli_mm'], 3)
    assert (full['glue8'], full['glue_l4']) == pytest.approx((53.75, 62.5))
    assert holdout['scores'] == pytest.approx({'cola': 50.0}) and 'glue8' not in holdout
    glue.main(['table', str(tmp_path), '--output_file', str(tmp_path / 'table' / 'glue.json')])
    assert json.loads((tmp_path / 'table' / 'glue.json').read_text()) == [full, holdout]


def test_the_holdout_split_of_a_dataset_on_disk_gives_fixed_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # load_dataset returns datasets backed by cache files, which an in-memory split refused.
    rows = {'sentence': [f's{i}' for i in range(40)], 'label': [i % 2 for i in range(40)]}
    datasets.DatasetDict({'train': datasets.Dataset.from_dict(rows)}).save_to_disk(tmp_path / 'sst2')
    monkeypatch.setattr(glue, 'load_task', lambda task: datasets.load_from_disk(tmp_path / 'sst2'))

    train, scored = glue.splits(TASKS['sst2'], 0.1, None)

    assert scored[''].cache_files and scored['']['sentence'] == ['s11', 's27', 's4', 's24']
    assert len(train) == 36 and not set(train['sentence']) & set(scored['']['sentence'])


def test_correlations_return_zero_on_constant_or_short_inputs() -> None:
    constant = np.array([2.0, 2.0, 2.0, 2.0])
    varied = np.array([1.0, 2.0, 3.0, 4.0])
    for fn in (glue.pearson, glue.spearman):
        assert fn(constant, varied) == 0.0
        assert fn(varied, constant) == 0.0
        assert fn(np.array([1.0]), np.array([2.0])) == 0.0


def test_glue_main_registers_input_variants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from staticlms.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS
    from staticlms_research.input_variants import INPUT_VARIANTS

    monkeypatch.setitem(INPUT_EMBEDDINGS, 'static_small16', INPUT_VARIANTS['static_small16'])
    torch.manual_seed(0)
    config = StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static_small16', text_config=BERT)
    model_dir = tmp_path / 'variant_encoder'
    StaticLMForMaskedLM(config, torch.randn(V, D)).save_pretrained(model_dir)
    save_tokenizer(model_dir, V)
    monkeypatch.delitem(INPUT_EMBEDDINGS, 'static_small16')

    rng = np.random.default_rng(0)
    monkeypatch.setattr(glue, 'load_task', lambda task: toy_task(task, rng))
    monkeypatch.chdir(tmp_path)
    out = tmp_path / 'out'
    glue.main(
        [
            'cbow',
            'variant_encoder',
            '--features',
            'encoder',
            '--tasks',
            'stsb',
            '--seeds',
            '0',
            '--output_dir',
            str(out),
            '--device',
            'cpu',
        ]
    )
    record = json.loads((out / 'stsb_cbow-encoder_lr0.001_s0.json').read_text())
    assert all(math.isfinite(value) for value in record['metrics'].values())
