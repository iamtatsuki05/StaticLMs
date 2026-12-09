"""Cheap probes of an encoder during masked-language-model pretraining (P2 design 6.5), logged beside the dev loss.

Both read the frozen encoder's last hidden states mean-pooled over the tokens that are not padding, without
fine-tuning: an SST-2 linear probe (logistic regression on the 67,349 training sentences, accuracy on the 872 dev
sentences) and the STS-B dev Spearman correlation of the cosine of the two sentences of each of its 1,500 pairs. The
GLUE data comes from the Hugging Face dataset `nyu-mll/glue`.
"""

import logging
import time
from functools import cache
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from staticlms_research.glue import spearman

logger = logging.getLogger(__name__)

MAX_LENGTH = 128
PROBE_STEPS = 100
"""L-BFGS iterations of the logistic regression."""
PROBE_WEIGHT_DECAY = 1e-4
PROBE_SPLITS = (('sst2', 'train'), ('sst2', 'validation'), ('stsb', 'validation'))


@cache
def glue_split(task: str, split: str) -> dict[str, list[Any]]:
    """The columns of one split of a GLUE task, read once per process."""
    return load_dataset('nyu-mll/glue', task, split=split).to_dict()


@torch.no_grad()
def mean_pooled(
    encoder: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, texts: list[str], batch_size: int = 256
) -> torch.Tensor:
    """`(N, H)` float32 mean of the last hidden states over each text's tokens, in the order of `texts`.

    The texts are batched in order of length, so a batch holds little padding.
    """
    device = next(encoder.parameters()).device
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = torch.empty(len(texts), encoder.config.get_text_config().hidden_size)
    for start in range(0, len(texts), batch_size):
        index = order[start : start + batch_size]
        batch = tokenizer(
            [texts[i] for i in index], padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors='pt'
        ).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            hidden = encoder(batch['input_ids'], attention_mask=batch['attention_mask']).last_hidden_state
        weights = batch['attention_mask'][..., None].to(torch.float32)
        out[index] = ((hidden.float() * weights).sum(dim=1) / weights.sum(dim=1)).cpu()
    return out


def linear_probe_accuracy(
    train: torch.Tensor, train_labels: torch.Tensor, test: torch.Tensor, test_labels: torch.Tensor
) -> float:
    """Accuracy on `test` of a multinomial logistic regression fitted on `train` (features standardised with the
    training statistics, L2 penalty `PROBE_WEIGHT_DECAY`, full-batch L-BFGS)."""
    mean, std = train.mean(dim=0), train.std(dim=0).clamp(min=1e-6)
    train, test = (train - mean) / std, (test - mean) / std
    classes = int(train_labels.max()) + 1
    weight = torch.zeros(train.shape[1], classes, requires_grad=True)
    bias = torch.zeros(classes, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=PROBE_STEPS, line_search_fn='strong_wolfe')

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(train @ weight + bias, train_labels) + PROBE_WEIGHT_DECAY * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)  # type: ignore[no-untyped-call]
    with torch.no_grad():
        return float(((test @ weight + bias).argmax(dim=1) == test_labels).float().mean())


def probe_scores(encoder: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> dict[str, float]:
    """`sst2_probe_acc` and `stsb_cosine_spearman` of the frozen `encoder` (a `StaticLMModel` or any model whose
    output has `last_hidden_state`), in eval mode."""
    encoder.eval()
    sst2_train, sst2_dev, stsb = (glue_split(task, split) for task, split in PROBE_SPLITS)
    accuracy = linear_probe_accuracy(
        mean_pooled(encoder, tokenizer, sst2_train['sentence']),
        torch.tensor(sst2_train['label']),
        mean_pooled(encoder, tokenizer, sst2_dev['sentence']),
        torch.tensor(sst2_dev['label']),
    )
    cosine = F.cosine_similarity(
        mean_pooled(encoder, tokenizer, stsb['sentence1']), mean_pooled(encoder, tokenizer, stsb['sentence2'])
    )
    return {'sst2_probe_acc': accuracy, 'stsb_cosine_spearman': spearman(cosine.numpy(), np.asarray(stsb['label']))}


class EncoderProbeCallback(TrainerCallback):
    """Run `probe_scores` on the body (`model.model`) of the masked language model being trained after the dev-loss
    evaluation of every `every_steps`-th step and of the last step, and log `eval_probe/<name>` (W&B:
    `eval/probe/<name>`) with `eval_probe_seconds`. Only the main process scores; every process enters `log` (under
    DDP, `ddp_timeout` must exceed rank 0's probe time)."""

    def __init__(self, trainer: Trainer, every_steps: int) -> None:
        self.trainer = trainer
        self.every_steps = every_steps
        # Read now, so that a missing dataset stops the run before training rather than at its first probe.
        for task, split in PROBE_SPLITS:
            glue_split(task, split)

    def on_evaluate(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        last = state.global_step == state.max_steps
        if state.global_step % self.every_steps and not last:
            return
        start = time.perf_counter()
        logs: dict[str, float] = {}
        if state.is_world_process_zero:
            model = self.trainer.accelerator.unwrap_model(self.trainer.model, keep_torch_compile=False)
            tokenizer = self.trainer.processing_class
            assert isinstance(tokenizer, PreTrainedTokenizerBase)
            try:
                scores = probe_scores(model.model, tokenizer)
            finally:
                model.train()
            logs = {f'eval_probe/{name}': value for name, value in scores.items()}
        self.trainer.log(logs | {'eval_probe_seconds': time.perf_counter() - start})
