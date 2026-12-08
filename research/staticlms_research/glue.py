"""GLUE dev scores of an encoder: fine-tuning, the CBoW baseline on frozen sentence vectors, and the table of results.

`python -m staticlms_research.glue finetune MODEL --output_dir runs --learning_rates 1e-4 --seeds 0 1 2` fine-tunes
any model `AutoModelForSequenceClassification` loads (a StaticLM masked-LM checkpoint, ELECTRA, BERT) on each
(task, learning rate, seed) and writes one JSON per run; `--holdout 0.1` trains on 90% of the training split and scores
the other 10% instead of dev, which is how the fine-tuning rate is chosen; `--shard i/k` runs every k-th item, so k
processes share one GPU. `python -m staticlms_research.glue cbow MODEL --features static|encoder --output_dir runs`
runs GLUE's CBoW protocol on the mean of a model2vec table's rows or on an encoder's frozen mean-pooled states.
`python -m staticlms_research.glue table runs --output_file table.json` takes the median over seeds and adds GLUE-8
and GLUE-L4. A run whose JSON exists is skipped, so a job can be rerun as is.
"""

import argparse
import itertools
import json
import logging
import math
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from torch import nn
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)

from staticlms import load_static_table
from staticlms_research import input_variants

logger = logging.getLogger(__name__)

DATASET = 'nyu-mll/glue'
MAX_LENGTH = 128
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
CLASSIFIER_DROPOUT = 0.1
EVAL_BATCH_SIZE = 128
HOLDOUT_SEED = 0
"""Seed of the held-out split, the same for every fine-tuning seed, so that every run scores the same examples."""

CBOW_HIDDEN = 512
CBOW_DROPOUT = 0.1
CBOW_LEARNING_RATE = 1e-3
CBOW_BATCH_SIZE = 128


@dataclass(frozen=True)
class Task:
    """One GLUE task: its `nyu-mll/glue` config (`name`), text columns, labels (1: a regression) and BERT's metrics,
    the first of which is its main metric. `small` tasks train for more epochs. MNLI is scored on its matched dev set,
    and its mismatched dev set is reported as well, as `<metric>_mismatched`."""

    name: str
    columns: tuple[str, ...]
    num_labels: int
    metrics: tuple[str, ...]
    small: bool
    dev: str = 'validation'
    mismatched: str | None = None

    @property
    def main(self) -> str:
        return self.metrics[0]

    @property
    def epochs(self) -> int:
        return 10 if self.small else 3

    @property
    def cbow_epochs(self) -> int:
        return 10 if self.small else 5


TASKS = {
    task.name: task
    for task in (
        Task('cola', ('sentence',), 2, ('matthews',), small=True),
        Task('sst2', ('sentence',), 2, ('accuracy',), small=False),
        Task('mrpc', ('sentence1', 'sentence2'), 2, ('f1', 'accuracy'), small=True),
        Task('qqp', ('question1', 'question2'), 2, ('f1', 'accuracy'), small=False),
        Task('stsb', ('sentence1', 'sentence2'), 1, ('spearman', 'pearson'), small=True),
        Task(
            'mnli',
            ('premise', 'hypothesis'),
            3,
            ('accuracy',),
            small=False,
            dev='validation_matched',
            mismatched='validation_mismatched',
        ),
        Task('qnli', ('question', 'sentence'), 2, ('accuracy',), small=False),
        Task('rte', ('sentence1', 'sentence2'), 2, ('accuracy',), small=True),
    )
}
"""GLUE without WNLI, as BERT and ELECTRA report it."""

AVERAGES = {'glue8': tuple(TASKS), 'glue_l4': ('mnli', 'qqp', 'qnli', 'sst2')}
"""GLUE-8 and GLUE-L4, the large tasks whose fine-tuning variance is small: means of the tasks' main metrics."""


def accuracy(predictions: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(predictions == labels))


def f1(predictions: np.ndarray, labels: np.ndarray) -> float:
    """F1 of the positive class 1."""
    true_positives = np.sum((predictions == 1) & (labels == 1))
    denominator = np.sum(predictions == 1) + np.sum(labels == 1)
    return float(2 * true_positives / denominator) if denominator else 0.0


def matthews(predictions: np.ndarray, labels: np.ndarray) -> float:
    """Matthews correlation of any number of classes (scikit-learn's formula); 0 when either side is constant."""
    classes = np.union1d(predictions, labels)
    true_counts = (labels[:, None] == classes).sum(axis=0).astype(np.float64)
    predicted_counts = (predictions[:, None] == classes).sum(axis=0).astype(np.float64)
    correct, total = float(np.sum(predictions == labels)), float(len(labels))
    covariance = correct * total - true_counts @ predicted_counts
    denominator = math.sqrt((total**2 - true_counts @ true_counts) * (total**2 - predicted_counts @ predicted_counts))
    return covariance / denominator if denominator else 0.0


def pearson(predictions: np.ndarray, labels: np.ndarray) -> float:
    if len(predictions) < 2 or np.ptp(predictions) == 0 or np.ptp(labels) == 0:
        return 0.0
    value = float(stats.pearsonr(predictions, labels).statistic)
    return value if math.isfinite(value) else 0.0


def spearman(predictions: np.ndarray, labels: np.ndarray) -> float:
    if len(predictions) < 2 or np.ptp(predictions) == 0 or np.ptp(labels) == 0:
        return 0.0
    value = float(stats.spearmanr(predictions, labels).statistic)
    return value if math.isfinite(value) else 0.0


METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    'accuracy': accuracy,
    'f1': f1,
    'matthews': matthews,
    'pearson': pearson,
    'spearman': spearman,
}


def glue_averages(main: Mapping[str, float]) -> dict[str, float]:
    """GLUE-8 and GLUE-L4 in percent from the main metric of each task (fractions), each only when all its tasks are
    in `main`."""
    return {
        name: 100 * float(np.mean([main[task] for task in tasks]))
        for name, tasks in AVERAGES.items()
        if all(task in main for task in tasks)
    }


def load_task(task: Task) -> datasets.DatasetDict:
    dataset = datasets.load_dataset(DATASET, task.name)
    assert isinstance(dataset, datasets.DatasetDict)
    return dataset


def splits(
    task: Task, holdout: float, max_train_examples: int | None
) -> tuple[datasets.Dataset, dict[str, datasets.Dataset]]:
    """The training set and the sets scored, keyed by the suffix of their metrics: dev (and MNLI's mismatched dev),
    or with `holdout` the held-out share of the training split."""
    data = load_task(task)
    train = data['train']
    if holdout:
        parts = train.train_test_split(test_size=holdout, seed=HOLDOUT_SEED)
        train, scored = parts['train'], {'': parts['test']}
    else:
        scored = {'': data[task.dev]}
        if task.mismatched is not None:
            scored['_mismatched'] = data[task.mismatched]
    if max_train_examples is not None:
        train = train.select(range(min(max_train_examples, len(train))))
    return train, scored


def score(
    task: Task, predictions: Mapping[str, np.ndarray], scored: Mapping[str, datasets.Dataset]
) -> dict[str, float]:
    return {
        f'{metric}{suffix}': METRICS[metric](predictions[suffix], np.asarray(data['label']))
        for suffix, data in scored.items()
        for metric in task.metrics
    }


def autocast(device: torch.device) -> torch.autocast:
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')


def device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == 'cuda' else device.type


def synchronize(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@dataclass(frozen=True)
class Run:
    """One (task, learning rate, seed) item of a job under one protocol, `variant` (see `variant`)."""

    task: Task
    learning_rate: float
    seed: int
    holdout: float
    variant: str

    @property
    def file_name(self) -> str:
        return f'{self.task.name}_{self.variant}_lr{self.learning_rate:g}_s{self.seed}.json'


def variant(
    mode: str, holdout: float, max_train_examples: int | None, pooling: str = '', batch_size: int | None = None
) -> str:
    """The protocol of a run, in its file name and table key, so that two protocols never share a result: the mode
    (`finetune`, `cbow-static`, `cbow-encoder`), pooling and batch size of a fine-tuning, the training cap and the
    held-out share."""
    parts = [mode]
    if pooling:
        parts.append(pooling)
    if batch_size is not None:
        parts.append(f'b{batch_size}')
    if max_train_examples is not None:
        parts.append(f'n{max_train_examples}')
    if holdout:
        parts.append(f'h{holdout:g}')
    return '-'.join(parts)


def plan(
    tasks: Sequence[str],
    learning_rates: Sequence[float],
    seeds: Sequence[int],
    holdout: float,
    shard: tuple[int, int],
    protocol: str = 'finetune',
) -> list[Run]:
    """The runs of shard `i` of `k`: every k-th of the (task, learning rate, seed) items, starting at the i-th."""
    index, count = shard
    runs = [
        Run(TASKS[task], learning_rate, seed, holdout, protocol)
        for task, learning_rate, seed in itertools.product(tasks, learning_rates, seeds)
    ]
    return runs[index::count]


def parse_shard(value: str) -> tuple[int, int]:
    index, _, count = value.partition('/')
    try:
        shard = int(index), int(count)
    except ValueError:
        raise argparse.ArgumentTypeError(f'a shard is i/k, got {value!r}') from None
    if not 0 <= shard[0] < shard[1]:
        raise argparse.ArgumentTypeError(f'a shard i/k needs 0 <= i < k, got {value!r}')
    return shard


def write_record(path: Path, record: Mapping[str, Any]) -> None:
    """Write through a temporary file, so that a run killed while writing leaves no JSON and runs again."""
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(path)


def tokenize(data: datasets.Dataset, task: Task, tokenizer: PreTrainedTokenizerBase) -> datasets.Dataset:
    """Token ids of each text or pair (a pair truncated longest-first, as the tokenizer joins it) and the label."""
    return data.map(
        lambda batch: tokenizer(*(batch[column] for column in task.columns), truncation=True, max_length=MAX_LENGTH),
        batched=True,
        # In memory: on disk every pass would add tokenized copies to the shared datasets cache.
        keep_in_memory=True,
        remove_columns=[column for column in data.column_names if column != 'label'],
    )


@torch.no_grad()
def predict(
    model: nn.Module, data: datasets.Dataset, collate: DataCollatorWithPadding, task: Task, device: torch.device
) -> np.ndarray:
    model.eval()
    predictions = []
    for batch in DataLoader(data, batch_size=EVAL_BATCH_SIZE, collate_fn=collate):
        batch.pop('labels')
        with autocast(device):
            logits = model(**batch.to(device)).logits.float()
        predictions.append(logits[:, 0] if task.num_labels == 1 else logits.argmax(dim=-1))
    return torch.cat(predictions).cpu().numpy()


def finetune(
    run: Run,
    model_name_or_path: str,
    batch_size: int,
    max_train_examples: int | None,
    pooling: str,
    device: torch.device,
) -> dict[str, Any]:
    """Fine-tune the model on `run`'s task and score the final epoch: AdamW (weight decay on matrices only), linear
    warmup over 10% of the steps and linear decay to 0, gradients clipped to norm 1, bf16 autocast on CUDA."""
    start = time.perf_counter()
    task = run.task
    train, scored = splits(task, run.holdout, max_train_examples)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    collate = DataCollatorWithPadding(tokenizer)
    static_lm = AutoConfig.from_pretrained(model_name_or_path).model_type == 'static_lm'
    head: dict[str, Any] = (
        {'classifier_dropout': CLASSIFIER_DROPOUT, 'classifier_pooling': pooling} if static_lm else {}
    )
    torch.manual_seed(run.seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path, num_labels=task.num_labels, **head
    ).to(device)

    loader = DataLoader(
        tokenize(train, task, tokenizer),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(run.seed),
    )
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    groups = [
        {'params': [parameter for parameter in parameters if parameter.ndim >= 2], 'weight_decay': WEIGHT_DECAY},
        {'params': [parameter for parameter in parameters if parameter.ndim < 2], 'weight_decay': 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=run.learning_rate, fused=device.type == 'cuda')
    steps = task.epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, round(WARMUP_RATIO * steps), steps)

    model.train()
    train_start = time.perf_counter()
    for _ in range(task.epochs):
        for batch in loader:
            with autocast(device):
                loss = model(**batch.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    synchronize(device)
    train_seconds = time.perf_counter() - train_start

    predictions = {
        suffix: predict(model, tokenize(data, task, tokenizer), collate, task, device)
        for suffix, data in scored.items()
    }
    return record(
        run,
        model_name_or_path,
        mode='finetune',
        metrics=score(task, predictions, scored),
        batch_size=batch_size,
        epochs=task.epochs,
        steps=steps,
        train_examples=len(train),
        scored_examples=len(scored['']),
        train_seconds=train_seconds,
        seconds=time.perf_counter() - start,
        device=device,
        max_train_examples=max_train_examples,
        extra={
            'pooling': pooling if static_lm else None,
            'weight_decay': WEIGHT_DECAY,
            'warmup_ratio': WARMUP_RATIO,
            'max_grad_norm': MAX_GRAD_NORM,
            'max_length': MAX_LENGTH,
        },
    )


def record(
    run: Run,
    model_name_or_path: str,
    mode: str,
    metrics: dict[str, float],
    batch_size: int,
    epochs: int,
    steps: int,
    train_examples: int,
    scored_examples: int,
    train_seconds: float,
    seconds: float,
    device: torch.device,
    max_train_examples: int | None,
    extra: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        'task': run.task.name,
        'model': model_name_or_path,
        'mode': mode,
        'variant': run.variant,
        'learning_rate': run.learning_rate,
        'seed': run.seed,
        'batch_size': batch_size,
        'epochs': epochs,
        'holdout': run.holdout,
        'max_train_examples': max_train_examples,
        'train_examples': train_examples,
        'scored_examples': scored_examples,
        'metrics': metrics,
        'main_metric': run.task.main,
        'main_score': metrics[run.task.main],
        'steps': steps,
        'seconds': seconds,
        'examples_per_second': train_examples * epochs / train_seconds,
        'device': device_name(device),
        **extra,
    }


Featurizer = Callable[[list[str]], torch.Tensor]
"""`(N,)` texts to `(N, D)` float32 sentence vectors on the CPU."""


def static_featurizer(model_name_or_path: str) -> Featurizer:
    """The mean of a model2vec table's rows over the tokens of a text, special tokens left out."""
    bag = nn.EmbeddingBag.from_pretrained(load_static_table(model_name_or_path), mode='mean')
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

    @torch.no_grad()
    def featurize(texts: list[str]) -> torch.Tensor:
        ids = tokenizer(texts, add_special_tokens=False)['input_ids']
        offsets = torch.tensor([0, *itertools.accumulate(len(row) for row in ids[:-1])])
        return bag(torch.tensor([token for row in ids for token in row], dtype=torch.long), offsets)

    return featurize


def encoder_featurizer(model_name_or_path: str, device: torch.device) -> Featurizer:
    """The mean of a frozen encoder's last hidden states over the tokens of a text that are not padding."""
    model = AutoModel.from_pretrained(model_name_or_path).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

    @torch.no_grad()
    def featurize(texts: list[str]) -> torch.Tensor:
        inputs = tokenizer(texts, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors='pt')
        inputs = inputs.to(device)
        with autocast(device):
            hidden = model(**inputs).last_hidden_state.float()
        weights = inputs['attention_mask'][..., None].float()
        return ((hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)).cpu()

    return featurize


def sentence_vectors(featurize: Featurizer, data: datasets.Dataset, task: Task) -> list[torch.Tensor]:
    """`(N, D)` vectors of each text column."""
    chunk = 256
    return [
        torch.cat([featurize(data[column][i : i + chunk]) for i in range(0, len(data), chunk)])
        for column in task.columns
    ]


def pair_features(vectors: Sequence[torch.Tensor]) -> torch.Tensor:
    """A text's vector, or [u; v; |u - v|; u * v] of a pair, GLUE's input to its sentence-vector baselines."""
    if len(vectors) == 1:
        return vectors[0]
    u, v = vectors
    return torch.cat([u, v, (u - v).abs(), u * v], dim=1)


def train_cbow(
    task: Task,
    seed: int,
    train_vectors: Sequence[torch.Tensor],
    labels: torch.Tensor,
    scored_vectors: Mapping[str, Sequence[torch.Tensor]],
    device: torch.device,
) -> tuple[dict[str, np.ndarray], int]:
    """Train GLUE's CBoW MLP (one hidden layer of 512 ReLU units, dropout 0.1, Adam) on frozen vectors and predict
    each scored set at the final epoch. Returns the predictions and the number of steps."""
    torch.manual_seed(seed)
    width = pair_features([vectors[:1] for vectors in train_vectors]).shape[1]
    mlp = nn.Sequential(
        nn.Linear(width, CBOW_HIDDEN), nn.ReLU(), nn.Dropout(CBOW_DROPOUT), nn.Linear(CBOW_HIDDEN, task.num_labels)
    ).to(device)
    optimizer = torch.optim.Adam(mlp.parameters(), lr=CBOW_LEARNING_RATE)
    generator = torch.Generator().manual_seed(seed)
    steps = 0
    for _ in range(task.cbow_epochs):
        for batch in torch.randperm(len(labels), generator=generator).split(CBOW_BATCH_SIZE):
            outputs = mlp(pair_features([vectors[batch] for vectors in train_vectors]).to(device))
            targets = labels[batch].to(device)
            if task.num_labels == 1:
                loss = F.mse_loss(outputs[:, 0], targets.float())
            else:
                loss = F.cross_entropy(outputs, targets)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
    mlp.eval()
    predictions = {}
    with torch.no_grad():
        for suffix, vectors in scored_vectors.items():
            outputs = mlp(pair_features(vectors).to(device))
            predictions[suffix] = (outputs[:, 0] if task.num_labels == 1 else outputs.argmax(dim=-1)).cpu().numpy()
    return predictions, steps


def run_cbow(
    runs: list[Run],
    model_name_or_path: str,
    features: str,
    output_dir: Path,
    max_train_examples: int | None,
    device: torch.device,
) -> None:
    """Compute the vectors of each task once and train every run of the task whose JSON does not exist on them."""
    runs = [run for run in runs if not (output_dir / run.file_name).exists()]
    if not runs:
        return
    if features == 'static':
        featurize = static_featurizer(model_name_or_path)
    else:
        featurize = encoder_featurizer(model_name_or_path, device)
    for task, task_runs in itertools.groupby(runs, key=lambda run: run.task):
        pending = list(task_runs)
        start = time.perf_counter()
        train, scored = splits(task, pending[0].holdout, max_train_examples)
        train_vectors = sentence_vectors(featurize, train, task)
        scored_vectors = {suffix: sentence_vectors(featurize, data, task) for suffix, data in scored.items()}
        labels = torch.as_tensor(np.asarray(train['label']))
        feature_seconds = time.perf_counter() - start
        for run in pending:
            train_start = time.perf_counter()
            predictions, steps = train_cbow(task, run.seed, train_vectors, labels, scored_vectors, device)
            synchronize(device)
            train_seconds = time.perf_counter() - train_start
            result = record(
                run,
                model_name_or_path,
                mode=f'cbow-{features}',
                metrics=score(task, predictions, scored),
                batch_size=CBOW_BATCH_SIZE,
                epochs=task.cbow_epochs,
                steps=steps,
                train_examples=len(train),
                scored_examples=len(scored['']),
                train_seconds=train_seconds,
                seconds=feature_seconds + train_seconds,
                device=device,
                max_train_examples=max_train_examples,
                extra={'feature_seconds': feature_seconds},
            )
            write_record(output_dir / run.file_name, result)
            logger.info('%s %s', run.file_name, json.dumps(result['metrics']))


def table(directories: Sequence[Path]) -> list[dict[str, Any]]:
    """One row per (model, variant, learning rate): each task's main metric (and MNLI-mm), the median over
    seeds in percent, the number of seeds of each, and GLUE-8 and GLUE-L4 of the medians when every task is in."""
    scores: dict[tuple[str, str, float], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for directory in directories:
        for path in sorted(directory.glob('*_lr*_s*.json')):
            run = json.loads(path.read_text())
            row = scores[run['model'], run['variant'], run['learning_rate']]
            row[run['task']].append(run['main_score'])
            if 'accuracy_mismatched' in run['metrics']:
                row['mnli_mm'].append(run['metrics']['accuracy_mismatched'])
    rows = []
    for (model, protocol, learning_rate), by_task in sorted(scores.items()):
        medians = {task: statistics.median(values) for task, values in by_task.items()}
        rows.append(
            {
                'model': model,
                'variant': protocol,
                'learning_rate': learning_rate,
                'scores': {task: 100 * medians[task] for task in [*TASKS, 'mnli_mm'] if task in medians},
                'seeds': {task: len(values) for task, values in by_task.items()},
                **glue_averages(medians),
            }
        )
    return rows


def format_table(rows: Sequence[Mapping[str, Any]]) -> str:
    columns = [*TASKS, 'mnli_mm', *AVERAGES]
    lines = ['\t'.join(['model', 'variant', 'lr', *columns, 'seeds'])]
    for row in rows:
        values = row['scores'] | {name: row[name] for name in AVERAGES if name in row}
        cells = [f'{values[column]:.1f}' if column in values else '-' for column in columns]
        seeds = min(row['seeds'].values())
        lines.append('\t'.join([row['model'], row['variant'], f'{row["learning_rate"]:g}', *cells, str(seeds)]))
    return '\n'.join(lines)


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('model_name_or_path')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--tasks', nargs='+', choices=list(TASKS), default=list(TASKS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument(
        '--holdout',
        type=float,
        default=0.0,
        help='Train on the rest of the training split and score this share of it.',
    )
    parser.add_argument('--max_train_examples', type=int, help='Train on at most this many examples per task.')
    parser.add_argument('--shard', type=parse_shard, default=(0, 1), help='i/k: run every k-th item from the i-th.')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='GLUE dev scores of an encoder, and their table.')
    commands = parser.add_subparsers(dest='command', required=True)
    finetune_parser = commands.add_parser('finetune', help='Fine-tune and score each (task, learning rate, seed).')
    add_run_arguments(finetune_parser)
    finetune_parser.add_argument('--learning_rates', nargs='+', type=float, required=True)
    finetune_parser.add_argument('--batch_size', type=int, default=32)
    finetune_parser.add_argument('--pooling', choices=('mean', 'cls'), default='mean', help='Of a StaticLM model.')
    cbow_parser = commands.add_parser('cbow', help='GLUE CBoW baseline on frozen sentence vectors.')
    add_run_arguments(cbow_parser)
    cbow_parser.add_argument(
        '--features',
        choices=('static', 'encoder'),
        required=True,
        help='static: the mean of a model2vec table rows; encoder: the mean of a frozen encoder last states.',
    )
    table_parser = commands.add_parser('table', help='Median over seeds of the run JSONs, with GLUE-8 and GLUE-L4.')
    table_parser.add_argument('directories', nargs='+', type=Path)
    table_parser.add_argument('--output_file', type=Path, required=True)
    args = parser.parse_args(argv)
    input_variants.register()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

    if args.command == 'table':
        rows = table(args.directories)
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        args.output_file.write_text(json.dumps(rows, indent=2) + '\n')
        print(format_table(rows))
        return

    if Path(args.model_name_or_path).is_absolute():
        # Every result records the model as given.
        parser.error('give the model as a Hub id or a relative path, not an absolute one')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if args.command == 'finetune':
        learning_rates = args.learning_rates
        protocol = variant('finetune', args.holdout, args.max_train_examples, args.pooling, args.batch_size)
    else:
        learning_rates = [CBOW_LEARNING_RATE]
        protocol = variant(f'cbow-{args.features}', args.holdout, args.max_train_examples)
    runs = plan(args.tasks, learning_rates, args.seeds, args.holdout, args.shard, protocol)
    if args.command == 'cbow':
        run_cbow(runs, args.model_name_or_path, args.features, args.output_dir, args.max_train_examples, device)
        return
    for run in runs:
        path = args.output_dir / run.file_name
        if path.exists():
            logger.info('%s exists, skipped', path)
            continue
        result = finetune(run, args.model_name_or_path, args.batch_size, args.max_train_examples, args.pooling, device)
        write_record(path, result)
        logger.info('%s %s', run.file_name, json.dumps(result['metrics']))


if __name__ == '__main__':
    main()
