"""Downstream evaluation of a causal language model through lm-evaluation-harness (`lm_eval`), with fixed suites.

`python -m staticlm_research.downstream MODEL_DIR --suite p1 --output_file scores.json` scores a saved model on a
suite and writes one JSON file; `DownstreamEvalCallback` scores the model being trained on a cheap suite at the
Trainer's evaluation steps and logs the scores beside the dev loss. Needs the `downstream` extra.

lm_eval's `hf` model does not score a StaticLM correctly as it is: the tokenizer of the static models is a BERT
tokenizer with neither a BOS nor an EOS token, so lm_eval's default encoding wraps every context in [CLS] ... [SEP] and
then splits context from continuation at the wrong token. `StaticLMHarnessModel` encodes without special tokens and
opens every context with [CLS], as every training document opens.
"""

import argparse
import json
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import lm_eval
import torch
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

import staticlm  # noqa: F401  registers static_lm with the Auto classes
import staticlm_research  # noqa: F401  and the research models

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TaskSpec:
    """One lm_eval task (or group) at one number of shots.

    `metrics` are the keys read from lm_eval's results (its filter `none`); `limit` caps the examples of each task (of
    each subtask of a group), all of them when None.
    """

    task: str
    num_fewshot: int
    metrics: tuple[str, ...]
    limit: int | None = None

    @property
    def name(self) -> str:
        return f'{self.task}_{self.num_fewshot}shot'


_CHOICE = ('acc', 'acc_norm')  # acc_norm: the log-likelihood of a choice divided by its length in characters
# The tasks that move for models of 10M-200M parameters; the others stay at chance there. The lm_eval `wikitext` task
# scores the 62 test documents of WikiText-2 (the test articles of WikiText-103 too).
SUITES: dict[str, tuple[TaskSpec, ...]] = {
    'p1': (
        TaskSpec('lambada_openai', 0, ('acc', 'perplexity')),
        TaskSpec('sciq', 0, _CHOICE),
        TaskSpec('arc_easy', 0, _CHOICE),
        TaskSpec('piqa', 0, _CHOICE),
        TaskSpec('blimp', 0, ('acc',)),
        TaskSpec('hellaswag', 0, _CHOICE),
        TaskSpec('wikitext', 0, ('word_perplexity', 'bits_per_byte')),
    ),
    # GPT-3's few-shot setting, as an ablation: contexts longer than the model's positions lose their start.
    'p1_fewshot': (
        TaskSpec('lambada_openai', 5, ('acc', 'perplexity')),
        *(TaskSpec(task, 5, _CHOICE) for task in ('sciq', 'arc_easy', 'piqa')),
    ),
    # Scored at the evaluation steps of training: fixed subsets, small enough to cost a few percent of training.
    'training': (
        TaskSpec('lambada_openai', 0, ('acc', 'perplexity'), limit=500),
        TaskSpec('sciq', 0, _CHOICE, limit=300),
        TaskSpec('arc_easy', 0, _CHOICE, limit=300),
    ),
}


class StaticLMHarnessModel(HFLM):
    """lm_eval's `hf` model for a causal model whose documents open with [CLS] and that has no BOS or EOS token.

    Text is encoded without special tokens; a context, and the empty context of a sentence scored alone, is opened by
    [CLS]; a rolling log-likelihood (perplexity) scores every token of the text after [CLS].
    """

    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, batch_size: int) -> None:
        if tokenizer.cls_token_id is None:
            raise ValueError('the tokenizer has no [CLS] token to open the contexts with')
        super().__init__(
            pretrained=model,
            tokenizer=tokenizer,
            backend='causal',
            batch_size=batch_size,
            add_bos_token=False,
            prefix_token_id=tokenizer.cls_token_id,
        )

    def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        context_enc, continuation_enc = super()._encode_pair(context, continuation)
        return [self.prefix_token_id, *context_enc], continuation_enc


@cache
def task_manager() -> TaskManager:
    """lm_eval's index of its task files, built once: building it takes about 20 s, which `simple_evaluate` would
    spend again for every task at every evaluation step."""
    return TaskManager()


def scores_of(results: Mapping[str, Any], spec: TaskSpec) -> dict[str, float]:
    """The metrics of `spec` (and their standard errors where lm_eval gives one) from lm_eval's `results` entry."""
    entry = results[spec.task]
    scores = {}
    for metric in spec.metrics:
        scores[metric] = float(entry[f'{metric},none'])
        stderr = entry.get(f'{metric}_stderr,none')
        if isinstance(stderr, int | float):
            scores[f'{metric}_stderr'] = float(stderr)
    return scores


def evaluate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    specs: tuple[TaskSpec, ...],
    batch_size: int = 64,
    limit: int | None = None,
    bootstrap_iters: int = 1000,
) -> dict[str, dict[str, float]]:
    """Score `model` on each of `specs`, in eval mode; `limit`, when given, replaces each spec's own.

    Returns:
        `{spec.name: {metric: value, metric_stderr: value, 'seconds': wall seconds}}`.
    """
    harness = StaticLMHarnessModel(model, tokenizer, batch_size)
    scores = {}
    for spec in specs:
        start = time.perf_counter()
        output = lm_eval.simple_evaluate(
            model=harness,
            tasks=[spec.task],
            task_manager=task_manager(),
            num_fewshot=spec.num_fewshot,
            limit=limit if limit is not None else spec.limit,
            bootstrap_iters=bootstrap_iters,
            log_samples=False,
            verbosity='WARNING',
        )
        assert output is not None  # None only on the ranks other than 0 of a distributed run
        scores[spec.name] = scores_of(output['results'], spec) | {'seconds': time.perf_counter() - start}
    return scores


def flat_scores(scores: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """`{'<spec name>/<metric>': value}` of `evaluate`'s scores, without the standard errors and the timings."""
    return {
        f'{name}/{metric}': value
        for name, metrics in scores.items()
        for metric, value in metrics.items()
        if metric != 'seconds' and not metric.endswith('_stderr')
    }


class DownstreamEvalCallback(TrainerCallback):
    """Score the model on `specs` after the dev-loss evaluation of every `every_steps`-th step and of the last step,
    and log the scores as
    `eval_<spec name>/<metric>` (W&B: `eval/...`), with `eval_downstream_seconds`, the wall time they took.

    Only the main process scores; the others wait at the next collective operation.
    """

    def __init__(self, trainer: Trainer, specs: tuple[TaskSpec, ...], every_steps: int, batch_size: int = 64) -> None:
        self.trainer = trainer
        self.specs = specs
        self.every_steps = every_steps
        self.batch_size = batch_size

    def on_evaluate(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        last = state.global_step == state.max_steps
        if not state.is_world_process_zero or (state.global_step % self.every_steps and not last):
            return
        model = self.trainer.accelerator.unwrap_model(self.trainer.model, keep_torch_compile=False)
        tokenizer = self.trainer.processing_class
        assert isinstance(tokenizer, PreTrainedTokenizerBase)
        start = time.perf_counter()
        try:
            scores = evaluate(model, tokenizer, self.specs, self.batch_size, bootstrap_iters=0)
        finally:
            model.train()
        logs = {f'eval_{key}': value for key, value in flat_scores(scores).items()}
        self.trainer.log(logs | {'eval_downstream_seconds': time.perf_counter() - start})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Score a saved causal language model on a suite of lm_eval tasks.')
    parser.add_argument('model_name_or_path')
    parser.add_argument('--suite', choices=sorted(SUITES), required=True)
    parser.add_argument('--output_file', type=Path, required=True)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--limit', type=int, help='Examples per task in place of the suite own limits (for a check).')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path).to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    start = time.perf_counter()
    scores = evaluate(model, tokenizer, SUITES[args.suite], args.batch_size, args.limit)
    result = {
        'suite': args.suite,
        'limit': args.limit,
        'lm_eval_version': lm_eval.__version__,
        'device': torch.cuda.get_device_name() if args.device.startswith('cuda') else 'cpu',
        'torch_threads': torch.get_num_threads(),
        'seconds': time.perf_counter() - start,
        'tasks': scores,
    }
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(result, indent=2) + '\n')
    for name, metrics in scores.items():
        print(name, json.dumps(metrics))


if __name__ == '__main__':
    main()
