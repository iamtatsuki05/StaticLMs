"""The grids of the scaling paper (P1) and the fit of its learning rate against model size.

    python -m staticlm_research.scaling grid lr_sweep > p1_lr.yaml        # pilot P1: 5 learning rates per size
    python -m staticlm_research.scaling grid column --budget 0.706 --lr_fit fit.json > p1_d0.706.yaml
    python -m staticlm_research.scaling fit TABLE.csv --budget 0.353 > fit.json

The rules come from the P1 design (sections 2.1-2.5), with the decisions taken since: eight bodies with head
dimension 64 and d_model / n_layer = 64, the lfm2 body (decided 2026-12-03; the Llama body is an ablation); seven data
budgets, 1/8 to 8 FineWeb files, the first blocks of the token block directories in file order, so that a smaller
budget is the start of a larger one; batch 128 x 512 (S4-S7 as 64 x 2); the schedule warmup_stable_decay with a
linear decay to 0 over the last 30% of the run's steps (`wsd:0.3`, 2026-12-03: three cosine runs, to 0 and to 10%,
were all behind it, and every exploration run used it), the warmup min(N_trainable tokens, 20% of the budget) with
the StaticLM's N_trainable for both families; the learning rate 3e-3 x (N_trainable / 12.85M)^-0.36 as the centre of
the sweep, then the power law fitted to the sweep's best rates.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

VOCAB, CONTEXT, STATIC_DIM, SMALL_DIM = 29528, 512, 256, 64
BATCH = 128
FILE_STEPS = 10766
"""Steps of batch 128 x 512 in one FineWeb file (705,560,576 tokens), the 0.706B budget."""
BUDGETS = {'0.088': 1 / 8, '0.176': 1 / 4, '0.353': 1 / 2, '0.706': 1, '1.41': 2, '2.82': 4, '5.65': 8}
"""Budget label (billions of tokens) -> FineWeb files."""
LR_MULTIPLIERS = {'x0.5': 0.5, 'x0.71': 0.71, 'x1': 1.0, 'x1.41': 1.41, 'x2': 2.0}
FAMILIES = {'static': 'static_small', 'twin': 'learned'}
"""Family -> input_embedding: StaticLM and its twin with a learned input table."""
BLOCKS = 'data/token_blocks/fineweb_{}'
"""Token block directories (`staticlm tokenize`) of the sample/10BT files, relative to the run root."""
TRAIN_FILES = ('000', '001', '002', '003', '004', '005', '006', '008')
"""The training files in the order a run reads their blocks; 007 is held out (its first blocks are the dev set)."""
MICRO_BATCH = {'S4': 64, 'S5': 64, 'S6': 64, 'S7': 64}
"""Sizes whose 128 x 512 step does not fit a 24 GB GPU: half batches, two accumulated, so the step is the same.
300-step pilots of the lfm2 body, StaticLM, on a 3090: S3 at 128 x 1 peaks at 18.4 GiB, S4 at 64 x 2 at 10.3, S7
at 64 x 2 at 19.4 (the Llama body's S4 ran out of memory at 128 there). So every size fits an A100, A6000 or 3090."""


BODIES = ('lfm2', 'llama')
"""The bodies of the ladder. `lfm2` (the decision of 2026-12-03): LFM2's gated short convolutions (kernel 3) and full
attention, alternating from a convolution, SwiGLU FFN, its width chosen so that the body holds as many parameters as
the Llama body of that size. `llama`: RoPE attention with as many key/value heads as heads, SwiGLU of width
round(8 d / 3); the fallback and an ablation. Both: head dimension 64, no biases, RMSNorm."""


@dataclass(frozen=True)
class Size:
    """A body of width `d_model` and depth `n_layer`, head dimension 64."""

    name: str
    d_model: int
    n_layer: int

    @property
    def heads(self) -> int:
        return self.d_model // 64

    @property
    def intermediate(self) -> int:
        """The Llama body's FFN width."""
        return round(8 * self.d_model / 3)

    def layer_types(self) -> list[str]:
        """The lfm2 body's layers: a convolution first, then alternating with full attention."""
        return ['conv' if i % 2 == 0 else 'full_attention' for i in range(self.n_layer)]

    def _lfm2_body(self, intermediate: int) -> int:
        d, types = self.d_model, self.layer_types()
        conv, attention = types.count('conv'), types.count('full_attention')
        # A convolution layer: in_proj d -> 3d, the depthwise kernel of 3, out_proj; an attention layer: q, k, v, out
        # and the RMSNorms of the query and the key (head dimension each); every layer: SwiGLU and two RMSNorms.
        mixers = conv * (4 * d * d + 3 * d) + attention * (4 * d * d + 2 * 64)
        return mixers + self.n_layer * (3 * d * intermediate + 2 * d) + d

    def lfm2_intermediate(self) -> int:
        """The lfm2 FFN width whose body comes nearest the Llama body's count (the smaller width on a tie)."""
        target = self.body('llama')
        return min(range(1, 4 * self.d_model), key=lambda width: (abs(self._lfm2_body(width) - target), width))

    def body(self, body: str = 'lfm2') -> int:
        """N_body: the blocks and the final RMSNorm, no token table; neither body has position weights."""
        d = self.d_model
        if body == 'llama':
            return self.n_layer * (4 * d * d + 3 * d * self.intermediate + 2 * d) + d
        return self._lfm2_body(self.lfm2_intermediate())

    def trainable_static(self, body: str = 'lfm2') -> int:
        """Trainable parameters of the StaticLM of this body: the body, the 64-d learned table with the projection
        of the static and learned rows, the output layer with its bias."""
        d = self.d_model
        return self.body(body) + VOCAB * SMALL_DIM + (STATIC_DIM + SMALL_DIM + 1) * d + d * VOCAB + VOCAB

    def trainable_twin(self, body: str = 'lfm2') -> int:
        """The learned-input twin: a trainable V x d input table in place of the 64-d table and the projection."""
        d = self.d_model
        return self.body(body) + VOCAB * d + d * VOCAB + VOCAB

    def flops_per_token(self, body: str = 'lfm2', family: str = 'static') -> int:
        """Training FLOPs per token, every matrix product counted (design 2.2): 6 x (weights of the blocks, the
        convolution kernels, the input projection and the output layer) plus the attention scores and their use over a
        512-token context, in the attention layers only."""
        d = self.d_model
        if body == 'llama':
            blocks, attention = self.n_layer * (4 * d * d + 3 * d * self.intermediate), self.n_layer
        else:
            types = self.layer_types()
            conv, attention = types.count('conv'), types.count('full_attention')
            blocks = self.n_layer * (4 * d * d + 3 * d * self.lfm2_intermediate()) + conv * 3 * d
        # The twin looks its input up in a table: no projection.
        projection = (STATIC_DIM + SMALL_DIM) * d if family == 'static' else 0
        matrices = blocks + projection + d * VOCAB
        return 6 * matrices + 6 * attention * CONTEXT * d

    def lfm2_config(self) -> dict[str, Any]:
        """The StaticLM model config of the lfm2 body at this size (`packing` stays off: LFM2's convolution reads
        across a packed row's document boundary)."""
        return {
            'model_type': 'static_lm',
            'vocab_size': VOCAB,
            'embedding_size': STATIC_DIM,
            'input_embedding': 'static_small',
            'output_embedding': 'learned',
            'text_config': {
                'model_type': 'lfm2',
                'hidden_size': self.d_model,
                'num_hidden_layers': self.n_layer,
                'num_attention_heads': self.heads,
                'num_key_value_heads': self.heads,
                'intermediate_size': self.lfm2_intermediate(),
                'layer_types': self.layer_types(),
                'max_position_embeddings': CONTEXT,
                'conv_L_cache': 3,
                'block_auto_adjust_ff_dim': False,
                'tie_word_embeddings': False,
                'vocab_size': 1,
                'bos_token_id': None,
                'eos_token_id': None,
                'pad_token_id': None,
            },
        }


SIZES = [Size(f'S{i}', d, d // 64) for i, d in enumerate((128, 192, 256, 320, 384, 512, 640, 768))]
TOKENS_PER_STEP = BATCH * CONTEXT


def lr_centre(size: Size, body: str = 'lfm2') -> float:
    """The centre of a size's sweep: 3e-3, the best rate measured at S2 (GPT-2 body, 12.85M trainable), scaled by
    Porian et al.'s N^-0.36. Only a centre: the sweep spans x0.5 to x2 around it and the fit replaces it."""
    return 3e-3 * (size.trainable_static(body) / 12.85e6) ** -0.36


def steps(budget: str) -> int:
    return round(FILE_STEPS * BUDGETS[budget])


def warmup_steps(size: Size, budget: str, body: str = 'lfm2') -> int:
    trainable = size.trainable_static(body)
    return max(1, round(min(trainable, 0.2 * steps(budget) * TOKENS_PER_STEP) / TOKENS_PER_STEP))


LLAMA_OVERRIDES = (
    'hidden_size={d},num_hidden_layers={layers},num_attention_heads={heads},num_key_value_heads={heads},'
    'intermediate_size={ffn}'
)
BODY_DEFAULTS = {
    'lfm2': ('code/research/config/model/lfm2/lm_lfm2_{size}.json', ''),
    'llama': ('code/research/config/model/lm_llama.json', LLAMA_OVERRIDES),
}
"""Per body: the model config (run-root relative; `{size}` is the size's name) and the `text_config_overrides` of a
size (`{d}`, `{layers}`, `{heads}`, `{ffn}` = round(8d/3)); the lfm2 sizes have a config file each
(`python -m staticlm_research.scaling configs`)."""


OPTIMISATION_DEFAULTS = {
    'batch': BATCH,
    'adam_beta1': 0.9,
    'adam_beta2': 0.95,
    'weight_decay': 0.01,
    'max_grad_norm': 1.0,
}
"""The optimisation settings of the first tagged sweep (p1lr_d0.353_r78fb0b, lfm2, wsd:0.3)."""


@dataclass(frozen=True)
class Recipe:
    """What a sweep and its grid are run with: the body (one of `BODIES`, which also sets the parameter counts the
    learning rate and the warmup are read from), its model config and overrides when not the body's own, and the
    schedule: `cosine:<floor>`, a cosine to that share of the peak, or `wsd:<share>`, warmup_stable_decay with a linear
    decay to 0 over that share of the run's steps."""

    body: str = 'lfm2'
    model_config: str = ''
    size_overrides: str | None = None
    schedule: str = 'wsd:0.3'
    batch: int = BATCH
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    def __post_init__(self) -> None:
        if self.body not in BODIES:
            raise ValueError(f'body {self.body!r} is not one of {BODIES}')
        config, overrides = BODY_DEFAULTS[self.body]
        object.__setattr__(self, 'model_config', self.model_config or config)
        object.__setattr__(self, 'size_overrides', overrides if self.size_overrides is None else self.size_overrides)
        path = Path(self.model_config)
        if path.is_absolute() or self.model_config.startswith('~') or '..' in path.parts:
            # A grid file goes to W&B and may be committed: it names files inside the run root only.
            raise ValueError(f'model_config must be a path inside the run root: {self.model_config}')

    @property
    def tag(self) -> str:
        """Six hex digits of the recipe, in every run name, so that runs of another body or schedule never take
        the place of these."""
        fields = [self.body, self.model_config, self.size_overrides, self.schedule]
        # The optimisation settings enter only where they differ from those of the first tagged sweep, so that its
        # tag (and its finished runs) stay valid; a change of any of them gives other names.
        changed = {
            name: getattr(self, name) for name, first in OPTIMISATION_DEFAULTS.items() if getattr(self, name) != first
        }
        text = json.dumps([*fields, changed] if changed else fields)
        return 'r' + hashlib.sha256(text.encode()).hexdigest()[:6]

    def optimisation_flags(self) -> str:
        return (
            f'--adam_beta1 {self.adam_beta1} --adam_beta2 {self.adam_beta2} --weight_decay {self.weight_decay} '
            f'--max_grad_norm {self.max_grad_norm}'
        )

    def config(self, size: Size) -> str:
        return self.model_config.format(size=size.name)

    def overrides(self, size: Size) -> str:
        assert self.size_overrides is not None  # set by __post_init__
        return self.size_overrides.format(d=size.d_model, layers=size.n_layer, heads=size.heads, ffn=size.intermediate)

    def schedule_flags(self, total_steps: int) -> str:
        kind, _, value = self.schedule.partition(':')
        share = float(value)
        if kind == 'cosine':
            return f'--lr_scheduler_type cosine_with_min_lr --lr_scheduler_kwargs {{"min_lr_rate":{share}}}'
        if kind == 'wsd':
            decay = round(share * total_steps)
            kwargs = f'{{"num_decay_steps":{decay},"decay_type":"linear","min_lr_ratio":0.0}}'
            return f'--lr_scheduler_type warmup_stable_decay --lr_scheduler_kwargs {kwargs}'
        raise ValueError(f'schedule {self.schedule!r} is neither cosine:<floor> nor wsd:<share>')


COMMON = (
    f'--validation_blocks {BLOCKS.format("007")} --block_size 512 --num_train_epochs 1 '
    '--dataloader_drop_last true --bf16 true --torch_compile true '
    '--eval_strategy steps --max_eval_samples 4033 --per_device_eval_batch_size 64 --downstream_eval_suite training '
    '--logging_steps 32 --dataloader_num_workers 2 --max_train_hours 3.25'
)


def run_flags(size: Size, budget: str, lr: float, recipe: Recipe = Recipe()) -> str:
    """Flags of one run: body, data budget (the first blocks of the training file, one epoch), warmup, rate, and
    the evaluations: dev CE 20 times, the `training` downstream suite at about 25%, 50%, 75% and 100%.

    A run names only the block directories its budget reaches, so that it checks no more blocks than it reads.
    """
    samples = steps(budget) * BATCH  # the budget's blocks, whatever the batch
    total = samples // recipe.batch
    overrides = f'--text_config_overrides {recipe.overrides(size)} ' if recipe.overrides(size) else ''
    files = TRAIN_FILES[: max(1, math.ceil(BUDGETS[budget]))]
    eval_steps = max(1, math.ceil(total / 20))
    micro = min(MICRO_BATCH.get(size.name, recipe.batch), recipe.batch)
    batch = f' --per_device_train_batch_size {micro} --gradient_accumulation_steps {recipe.batch // micro}'
    return (
        f'--train_blocks {" ".join(BLOCKS.format(file) for file in files)} '
        f'--config_name {recipe.config(size)} {overrides}{recipe.schedule_flags(total)} '
        f'--max_train_samples {samples} --warmup_steps {warmup_steps(size, budget, recipe.body) * BATCH // recipe.batch} '
        f'{recipe.optimisation_flags()} '
        f'--learning_rate {lr:.3e} '
        f'--eval_steps {eval_steps} --downstream_eval_steps {5 * eval_steps}{batch}'
    )


def _grid(
    name: str, group: str, axes: dict[str, dict[str, str]], rules: list[dict[str, Any]], recipe: Recipe
) -> dict[str, Any]:
    return {
        'name': name,
        'group': group,
        'entry': 'research',
        'evals': '512',
        'train_config': 'code/examples/config/train/lm_baseline_fineweb_blocks.yaml',
        'flags': COMMON,
        'axes': axes,
        'rules': rules,
    }


def _family_axis() -> dict[str, str]:
    return {
        family: f'--config_overrides input_embedding={embedding},output_embedding=learned'
        for family, embedding in FAMILIES.items()
    }


def _seed_rules() -> list[dict[str, Any]]:
    # The largest body is the last tier: launched once everything else is in.
    return [{'when': {'size': ['S7']}, 'tier': 1}]


def extension_steps(extend: tuple[str, ...]) -> dict[str, float]:
    """The rates beyond the sweep's ends that `extend` asks for (`<family>:<size>:<high|low>`, repeated for a further
    step), as labels and multipliers: each step a factor of sqrt(2) past the last, `x2.83`, `x4`, ... or `x0.35`,
    `x0.25`, ...; the labels of `LR_MULTIPLIERS` keep their runs' names."""
    steps: dict[str, float] = {}
    for side in ('high', 'low'):
        most = max((extend.count(item) for item in extend if item.endswith(f':{side}')), default=0)
        for step in range(1, most + 1):
            multiplier = (2.0 if side == 'high' else 0.5) * (2**0.5 if side == 'high' else 2**-0.5) ** step
            steps[f'x{multiplier:.3g}'] = multiplier
    return steps


def lr_sweep_grid(budget: str = '0.353', recipe: Recipe = Recipe(), extend: tuple[str, ...] = ()) -> dict[str, Any]:
    """Pilot P1: every size, both families, five rates a factor of about sqrt(2) apart around the size's centre, and
    the steps past either end that `extend` asks for (`<family>:<size>:<high|low>` once per step), where a size's best
    rate sat at an end of its sweep.

    Raises:
        ValueError: An `extend` item names an unknown family, size or side.
    """
    for item in extend:
        family, size_name, side = (item.split(':') + ['', '', ''])[:3]
        if family not in FAMILIES or size_name not in {size.name for size in SIZES} or side not in ('high', 'low'):
            raise ValueError(f'extend item {item!r} is not <family>:<size>:<high|low>')
    extra = extension_steps(extend)
    multipliers = LR_MULTIPLIERS | extra
    # The rate of a cell depends on its size, so the flags of each (size, rate) pair come from a rule.
    rules: list[dict[str, Any]] = []
    for size in SIZES:
        for label, multiplier in multipliers.items():
            rules.append(
                {
                    'when': {'size': [size.name], 'lr': [label]},
                    'flags': run_flags(size, budget, lr_centre(size, recipe.body) * multiplier, recipe),
                }
            )
    # An extension step runs only for the family and size that asked for it, as far as it asked.
    for family in FAMILIES:
        for size in SIZES:
            for side in ('high', 'low'):
                wanted = extend.count(f'{family}:{size.name}:{side}')
                side_labels = [label for label, m in extra.items() if (m > 2) == (side == 'high')]
                ordered = sorted(side_labels, key=lambda label: abs(math.log(extra[label])))
                skipped = ordered[wanted:]
                if skipped:
                    rules.append({'when': {'family': [family], 'size': [size.name], 'lr': skipped}, 'skip': True})
    axes = {
        'family': _family_axis(),
        'size': {size.name: '' for size in SIZES},
        'lr': dict.fromkeys(multipliers, ''),
        'seed': {'s0': '--seed 0'},
    }
    return _grid(f'p1lr_d{budget}_{recipe.tag}', 'p1-pilot', axes, rules + _seed_rules(), recipe)


def column_grid(
    budget: str, fit: dict[str, Any], seeds: tuple[int, ...] = (0,), recipe: Recipe = Recipe()
) -> dict[str, Any]:
    """One data budget of the grid at every size, both families, with each family's fitted rate.

    Raises:
        ValueError: `fit` was fitted on a sweep of another recipe.
    """
    if fit.get('recipe_tag') not in (None, recipe.tag):
        raise ValueError(f'the rate law was fitted on the sweep of recipe {fit["recipe_tag"]}, not {recipe.tag}')
    rules: list[dict[str, Any]] = []
    for size in SIZES:
        for family in FAMILIES:
            # Each family's law is fitted on its own runs' trainable parameters, so it is read at its own count.
            body = recipe.body
            trainable = size.trainable_static(body) if family == 'static' else size.trainable_twin(body)
            lr = fitted_lr(fit[family], trainable)
            flags = run_flags(size, budget, lr, recipe)
            rules.append({'when': {'size': [size.name], 'family': [family]}, 'flags': flags})
    if budget == '5.65':
        rules.append({'when': {'size': ['S7']}, 'skip': True})  # left out of the grid (design 2.3)
    axes = {
        'family': _family_axis(),
        'size': {size.name: '' for size in SIZES},
        'seed': {f's{seed}': f'--seed {seed}' for seed in seeds},
    }
    return _grid(f'p1_d{budget}_{recipe.tag}', 'p1-grid', axes, rules + _seed_rules(), recipe)


def fitted_lr(fit: dict[str, float], trainable: int) -> float:
    return math.exp(fit['intercept'] + fit['slope'] * math.log(trainable))


def best_lr(points: list[tuple[float, float]]) -> tuple[float, bool]:
    """The rate at the minimum of a parabola fitted to (log rate, loss) (the swept argmin when the parabola has no
    minimum inside the range), and whether the swept argmin is an end of the range: then the sweep needs a step
    further out before its fit is read."""
    x = np.log([lr for lr, _ in points])
    y = np.array([loss for _, loss in points])
    argmin = int(np.argmin(y))
    at_edge = argmin in (0, len(y) - 1)
    a, b, _ = np.polyfit(x, y, 2)
    if a > 0 and x.min() <= -b / (2 * a) <= x.max():
        return float(math.exp(-b / (2 * a))), at_edge
    return float(math.exp(x[argmin])), at_edge


SWEEP_RUN = re.compile(r'^p1lr_d(?P<budget>[0-9.]+)_(?P<tag>r[0-9a-f]{6})_(?P<family>[a-z]+)_(?P<size>S[0-9]+)_')
RECIPE_COLUMNS = (
    'config_name',
    'lr_scheduler_type',
    'lr_scheduler_kwargs',
    'data',
    'adam_beta1',
    'adam_beta2',
    'weight_decay',
    'max_grad_norm',
    'max_train_samples',
)
"""Columns of the export that every row of a sweep must have, and that must agree within one family (the model
config with its size's name taken out: the lfm2 body has one file per size)."""


def recipe_values(row: dict[str, str]) -> tuple[str, ...]:
    values = {column: row.get(column) or '' for column in RECIPE_COLUMNS}
    values['config_name'] = re.sub(r'S[0-9]+', '{size}', values['config_name'])
    batch = int(row.get('per_device_train_batch_size') or 0) * int(row.get('gradient_accumulation_steps') or 1)
    return (*values.values(), str(batch))


def fit_lr(rows: list[dict[str, str]], budget: str = '0.353') -> dict[str, Any]:
    """Per family, the best rate of each size's sweep and the line `log LR* = intercept + slope log N_trainable`
    through them, from the rows of `staticlm_research.export` (`run`, `learning_rate`, `dev_ce`,
    `params_trainable` and the recipe columns) of the runs of one `lr_sweep_grid(budget, recipe)`.

    Raises:
        ValueError: The rows hold sweeps of several recipes (run name tags), or rows of one sweep disagree on the
            model config, the schedule or the data path; or a family has fewer than 3 complete sizes.
    """
    sweep = [(match, row) for row in rows if (match := SWEEP_RUN.match(row['run'])) and match['budget'] == budget]
    tags = sorted({match['tag'] for match, _ in sweep})
    if len(tags) > 1:
        raise ValueError(
            f'the table holds sweeps of {len(tags)} recipes ({tags}); export one: --runs "p1lr_d{budget}_<tag>_*"'
        )
    result: dict[str, Any] = {'recipe_tag': tags[0] if tags else None}
    for match, row in sweep:
        missing_columns = [column for column in RECIPE_COLUMNS if not row.get(column)]
        if missing_columns:
            raise ValueError(f'{row["run"]} has no {missing_columns}: export it again with this code')
    for family in FAMILIES:
        mine = [(match, row) for match, row in sweep if match['family'] == family]
        recipes = sorted({recipe_values(row) for _, row in mine})
        if len(recipes) > 1:
            differing = [
                name
                for index, name in enumerate([*RECIPE_COLUMNS, 'batch'])
                if len({recipe[index] for recipe in recipes}) > 1
            ]
            raise ValueError(f'{family}: the sweep mixes values of {differing}')
        points: dict[str, list[tuple[float, float]]] = {}
        params: dict[str, int] = {}
        for match, row in mine:
            points.setdefault(match['size'], []).append((float(row['learning_rate']), float(row['dev_ce'])))
            params[match['size']] = int(row['params_trainable'])
        if not points:
            continue
        # A size whose sweep lacks a rate (a run that failed or never finished) is left out of the fit, by name.
        missing = sorted(size for size, p in points.items() if len(p) < len(LR_MULTIPLIERS))
        points = {size: p for size, p in points.items() if size not in missing}
        if len(points) < 3:
            raise ValueError(
                f'{family}: {len(points)} sizes have a complete sweep, the fit needs at least 3; incomplete: {missing}'
            )
        best = {size: best_lr(sorted(p)) for size, p in points.items()}
        n = [params[size] for size in sorted(best)]
        lr = [best[size][0] for size in sorted(best)]
        slope, intercept = np.polyfit(np.log(n), np.log(lr), 1)
        result[family] = {
            'slope': float(slope),
            'intercept': float(intercept),
            'incomplete_sizes': missing,
            'best': {
                size: {'lr': lr_, 'at_edge': edge, 'params_trainable': params[size]}
                for size, (lr_, edge) in best.items()
            },
        }
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    grid = commands.add_parser('grid', help='Print a grid file.')
    grid.add_argument('kind', choices=('lr_sweep', 'column'))
    grid.add_argument('--budget', choices=sorted(BUDGETS), default='0.353')
    grid.add_argument('--lr_fit', type=Path, help='The output of `fit`, for a column.')
    grid.add_argument('--seeds', type=int, nargs='+', default=[0])
    grid.add_argument('--body', choices=BODIES, default=Recipe.body)
    grid.add_argument('--model_config', default='', help="A model config other than the body's ({size}: S0-S7).")
    grid.add_argument('--size_overrides', help="text_config_overrides of a size other than the body's.")
    grid.add_argument('--schedule', default=Recipe.schedule, help='cosine:<floor> or wsd:<decay share>.')
    grid.add_argument(
        '--extend', nargs='+', default=[], help='Sweep steps past an end: <family>:<size>:<high|low>, once per step.'
    )
    table = commands.add_parser('table', help='Print the ladder: parameters and FLOPs per token of each size.')
    table.add_argument('--body', choices=BODIES, default=Recipe.body)
    configs = commands.add_parser('configs', help='Write the model config of every size of the lfm2 body.')
    configs.add_argument('output_dir', type=Path)
    fit = commands.add_parser('fit', help='Fit the learning rate to size from an exported table of the LR sweep.')
    fit.add_argument('table', type=Path)
    fit.add_argument('--budget', choices=sorted(BUDGETS), default='0.353')
    args = parser.parse_args(argv)
    if args.command == 'table':
        body = args.body
        print('size\td_model\tn_layer\theads\tffn\tN_body\ttrainable_static\ttrainable_twin\tMFLOP_per_token')
        for size in SIZES:
            ffn = size.intermediate if body == 'llama' else size.lfm2_intermediate()
            print(
                f'{size.name}\t{size.d_model}\t{size.n_layer}\t{size.heads}\t{ffn}\t{size.body(body)}\t'
                f'{size.trainable_static(body)}\t{size.trainable_twin(body)}\t{size.flops_per_token(body) / 1e6:.1f}'
            )
        return
    if args.command == 'configs':
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for size in SIZES:
            path = args.output_dir / f'lm_lfm2_{size.name}.json'
            path.write_text(json.dumps(size.lfm2_config(), indent=2) + '\n')
            print(path)
        return
    if args.command == 'fit':
        rows = list(csv.DictReader(args.table.open()))
        json.dump(fit_lr(rows, args.budget), sys.stdout, indent=2)
        print()
        return
    try:
        recipe = Recipe(args.body, args.model_config, args.size_overrides, args.schedule)
        recipe.schedule_flags(1)  # fails here on a malformed schedule
    except ValueError as error:
        parser.error(str(error))
    if args.kind == 'lr_sweep':
        out = lr_sweep_grid(args.budget, recipe, tuple(args.extend))
    else:
        if args.lr_fit is None:
            parser.error('a column needs --lr_fit')
        out = column_grid(args.budget, json.loads(args.lr_fit.read_text()), tuple(args.seeds), recipe)
    print(f'# Written by python -m staticlm_research.scaling grid {args.kind} --budget {args.budget} {recipe}')
    print(yaml.safe_dump(out, sort_keys=False, width=1000), end='')


if __name__ == '__main__':
    main()
