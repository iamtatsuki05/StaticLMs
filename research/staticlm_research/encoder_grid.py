"""The grids of the encoder paper (P2): masked-language-model pretraining of StaticLM encoders.

    python -m staticlm_research.encoder_grid table                      # parameters of the ladder (design 4.2)
    python -m staticlm_research.encoder_grid grid canary > p2canary.yaml  # PP1's 300-step canary, masked-only or not
    python -m staticlm_research.encoder_grid grid pp2 > p2pp2.yaml        # PP2: learning-rate centre, three bodies
    python -m staticlm_research.encoder_grid grid pp1 --lr eurobert=3e-3 modernbert=2e-3 bert=1e-3 twin=3e-3
    python -m staticlm_research.encoder_grid grid lr_sweep > p2lr.yaml    # B1a: five rates per size, both families
    python -m staticlm_research.encoder_grid grid schedule --lr eurobert=3e-3 --schedule wsd:0.3  # PP2's cell, P1's WSD

The rules come from the P2 design (sections 2, 4 and 8.2). The ladder is P1's eight sizes (`scaling.SIZES`) with a
bidirectional Llama-type body (`eurobert`: RoPE, RMSNorm, SwiGLU, no biases), so N_body is P1's (P1's own ladder body
became the `lfm2` type on 2026-12-03; the encoder keeps the Llama type, which has a bidirectional twin in
transformers). The data, budgets and batch are P1's; the schedule is a cosine to 10% of the peak; the warmup is
min(N_trainable tokens of the StaticLM masked LM, 20% of the budget) (`--schedule wsd:0.3` gives P1's instead); the rate centre is P1's law
3e-3 x (N_trainable / 12.85M)^-0.36 read at the masked LM's trainable count. `modernbert` and `bert` are PP1's
alternative bodies, at S2 only. Every run trains with `score_masked_only` unless a grid says otherwise, is scored at
the end on the masked dev CE with a fixed mask (`staticlm_research.evaluate`), and runs the cheap probes
(`staticlm_research.probes`) at 25, 50, 75 and 100% of its steps.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from typing import Any

import yaml

from staticlm_research.scaling import (
    BATCH,
    BLOCKS,
    BUDGETS,
    MICRO_BATCH,
    SIZES,
    SMALL_DIM,
    STATIC_DIM,
    STATIC_REVISION,
    TOKENS_PER_STEP,
    TRAIN_FILES,
    VOCAB,
    Size,
    best_lr,
    steps,
)

GROUP = 'p2-pilot'
SCHEDULES = ('cosine', 'wsd:0.3')
"""`cosine`: a cosine to 10% of the peak (design 4.4). `wsd:<share>`: warmup_stable_decay with a linear decay to 0
over that share of the steps, P1's schedule (2026-12-03), checked against cosine for the masked LM in PP2."""


def schedule_flags(schedule: str, total_steps: int) -> str:
    if schedule == 'cosine':
        return '--lr_scheduler_type cosine_with_min_lr --lr_scheduler_kwargs {"min_lr_rate":0.1}'
    kind, _, share = schedule.partition(':')
    if kind != 'wsd':
        raise ValueError(f'schedule must be cosine or wsd:<share>, got {schedule!r}')
    kwargs = f'{{"num_decay_steps":{round(float(share) * total_steps)},"decay_type":"linear","min_lr_ratio":0.0}}'
    return f'--lr_scheduler_type warmup_stable_decay --lr_scheduler_kwargs {kwargs}'


def schedule_tag(schedule: str) -> str:
    """The schedule in a grid name: nothing for cosine, the default, so that the PP2 names stay as they ran."""
    return '' if schedule == 'cosine' else '_' + schedule.replace(':', '')


FAMILIES = {'static': 'static_small', 'twin': 'learned'}
"""Family -> input_embedding: StaticLM and its twin with a learned input table, both with an untied learned output."""


@dataclass(frozen=True)
class Body:
    """A Transformer of `text_config`: its model config (run-root relative), the `text_config_overrides` of a size
    (with `{d}`, `{layers}`, `{heads}` and `{ffn}` = round(8d/3)), and the sizes it may take."""

    config: str
    size_overrides: str
    sizes: tuple[str, ...]

    def overrides(self, size: Size) -> str:
        return self.size_overrides.format(d=size.d_model, layers=size.n_layer, heads=size.heads, ffn=size.intermediate)


BODIES = {
    'eurobert': Body(
        'code/research/config/model/mlm_eurobert.json',
        'hidden_size={d},num_hidden_layers={layers},num_attention_heads={heads},num_key_value_heads={heads},'
        'intermediate_size={ffn}',
        tuple(size.name for size in SIZES),
    ),
    # Two alternatives at S2 alone: ModernBERT's layer_types and BERT's FFN width are written for 4 layers of 256.
    'modernbert': Body(
        'code/research/config/model/mlm_modernbert.json',
        'hidden_size={d},num_hidden_layers={layers},num_attention_heads={heads},intermediate_size={ffn}',
        ('S2',),
    ),
    'bert': Body(
        'code/research/config/model/mlm_bert.json',
        'hidden_size={d},num_hidden_layers={layers},num_attention_heads={heads}',
        ('S2',),
    ),
}

COMMON = (
    f'--mlm true --mlm_probability 0.15 --validation_blocks {BLOCKS.format("007")} --block_size 512 '
    f'--num_train_epochs 1 --dataloader_drop_last true --adam_beta1 0.9 --adam_beta2 0.95 --weight_decay 0.01 '
    '--max_grad_norm 1.0 --bf16 true --torch_compile true --eval_strategy steps --max_eval_samples 4033 '
    '--per_device_eval_batch_size 64 --logging_steps 32 --dataloader_num_workers 2 --max_train_hours 3.25 '
    '--checkpoint_hours 1 '
    f'{STATIC_REVISION}'
)
TRAIN_CONFIG = 'code/research/config/grid/base.yaml'


def head(d: int) -> int:
    """The masked LM's head: the transform (dense d x d with its bias, LayerNorm) and the untied V x d output."""
    return d * d + 3 * d + d * VOCAB + VOCAB


def trainable(size: Size, family: str) -> int:
    """Trainable parameters of the masked LM of a `eurobert` body in pretraining (design 4.2): the body (shaped as
    P1's Llama body), the input (StaticLM: the 64-d table and the projection of the static and learned rows; twin: a
    V x d table), the head."""
    d = size.d_model
    inputs = VOCAB * SMALL_DIM + (STATIC_DIM + SMALL_DIM + 1) * d if family == 'static' else VOCAB * d
    return size.body('llama') + inputs + head(d)


def lr_centre(size: Size) -> float:
    return 3e-3 * (trainable(size, 'static') / 12.85e6) ** -0.36


def warmup_steps(size: Size, budget: str) -> int:
    tokens = min(trainable(size, 'static'), 0.2 * steps(budget) * TOKENS_PER_STEP)
    return max(1, round(tokens / TOKENS_PER_STEP))


def run_flags(size: Size, budget: str, lr: float, body: str = 'eurobert', schedule: str = 'cosine') -> str:
    """Flags of one run but its input (`overrides`): body and size, data budget (the first blocks of the training
    files, one epoch), schedule, warmup, rate, dev CE 20 times, and the probes every fifth evaluation (about 25, 50,
    75 and 100%). The 20 in-training dev CEs are evenly spaced and drawn with the training collator's random masks
    (design 6.5 asks for log-spaced, fixed-mask ones; the random masks move the value by about 0.005); only the
    final `eval.json` uses a fixed mask."""
    spec = BODIES[body]
    if size.name not in spec.sizes:
        raise ValueError(f'{body} is written for sizes {spec.sizes}, not {size.name}')
    total = steps(budget)
    files = TRAIN_FILES[: max(1, math.ceil(BUDGETS[budget]))]
    eval_steps = max(1, math.ceil(total / 20))
    micro = MICRO_BATCH.get(size.name, BATCH)
    flags = [
        f'--config_name {spec.config} --train_blocks {" ".join(BLOCKS.format(file) for file in files)}',
        f'--text_config_overrides {spec.overrides(size)} {schedule_flags(schedule, total)}',
        f'--max_train_samples {total * BATCH} --warmup_steps {warmup_steps(size, budget)} --learning_rate {lr:.3e}',
        f'--per_device_train_batch_size {micro} --eval_steps {eval_steps}',
    ]
    if micro < BATCH:
        flags.append(f'--gradient_accumulation_steps {BATCH // micro}')
    flags.append(f'--encoder_probe_steps {5 * eval_steps}')
    return ' '.join(flags)


def _grid(name: str, axes: dict[str, dict[str, str]], rules: list[dict[str, Any]], flags: str = '') -> dict[str, Any]:
    return {
        'name': name,
        'group': GROUP,
        'entry': 'research',
        'evals': '512',
        'train_config': TRAIN_CONFIG,
        'flags': f'{COMMON} {flags}'.strip(),
        'axes': axes,
        'rules': rules,
    }


def overrides(family: str, masked_only: bool) -> str:
    """The one `--config_overrides` of a run: its family's input and, unless disabled, masked-only scoring."""
    fields = [f'input_embedding={FAMILIES[family]}', 'output_embedding=learned']
    if masked_only:
        fields.append('score_masked_only=true')
    return f'--config_overrides {",".join(fields)}'


def cell_flags(
    size: Size, budget: str, lr: float, body: str, family: str, masked_only: bool = True, schedule: str = 'cosine'
) -> str:
    """`run_flags` of a cell and its `overrides`."""
    return f'{run_flags(size, budget, lr, body, schedule)} {overrides(family, masked_only)}'


S2 = next(size for size in SIZES if size.name == 'S2')
PP2_RATES = {'1e-3': 1e-3, '2e-3': 2e-3, '3e-3': 3e-3, '6e-3': 6e-3}


def _body_family_cells() -> list[tuple[str, str]]:
    """PP2 and PP1's cells: StaticLM with each body, and the `eurobert` twin."""
    return [(body, 'static') for body in BODIES] + [('eurobert', 'twin')]


def canary_grid(budget: str = '0.706') -> dict[str, Any]:
    """PP1's canary: 300 steps of S2 StaticLM, scoring every position or the masked ones only, to time both."""
    rules = [
        {'when': {'score': [label]}, 'flags': cell_flags(S2, budget, 3e-3, 'eurobert', 'static', masked_only)}
        for label, masked_only in (('dense', False), ('masked', True))
    ]
    axes = {'score': {'dense': '', 'masked': ''}, 'seed': {'s0': '--seed 0'}}
    # The probes and the dev CE are left out: the canary times the training step.
    return _grid(f'p2canary_d{budget}', axes, rules, '--max_steps 300 --eval_strategy no')


def pp2_grid(budget: str = '0.353') -> dict[str, Any]:
    """PP2: four peak rates at S2 for StaticLM with each body and for the `eurobert` twin (16 runs)."""
    rules: list[dict[str, Any]] = []
    for body, family in _body_family_cells():
        for label, lr in PP2_RATES.items():
            rules.append(
                {
                    'when': {'cell': [f'{body}-{family}'], 'lr': [label]},
                    'flags': cell_flags(S2, budget, lr, body, family),
                }
            )
    axes = {
        'cell': {f'{body}-{family}': '' for body, family in _body_family_cells()},
        'lr': dict.fromkeys(PP2_RATES, ''),
        'seed': {'s0': '--seed 0'},
    }
    return _grid(f'p2pp2_d{budget}', axes, rules)


def pp1_grid(rates: dict[str, float], budget: str = '0.706', schedule: str = 'cosine') -> dict[str, Any]:
    """PP1: S2 at 0.706B, StaticLM with each body at its PP2 rate (`rates[body]`) and the twin (`rates['twin']`)."""
    rules = [
        {
            'when': {'cell': [f'{body}-{family}']},
            'flags': cell_flags(
                S2, budget, rates['twin' if family == 'twin' else body], body, family, schedule=schedule
            ),
        }
        for body, family in _body_family_cells()
    ]
    axes = {'cell': {f'{body}-{family}': '' for body, family in _body_family_cells()}, 'seed': {'s0': '--seed 0'}}
    # The rates are in the name, so a grid with other rates never takes these runs' outputs as its own.
    tag = hashlib.sha256(json.dumps(rates, sort_keys=True).encode()).hexdigest()[:6]
    return _grid(f'p2pp1_d{budget}_r{tag}{schedule_tag(schedule)}', axes, rules)


def schedule_grid(lr: float, schedule: str, budget: str = '0.353') -> dict[str, Any]:
    """One PP2 cell, S2 `eurobert` StaticLM at `lr`, under another schedule, to set beside PP2's cosine run."""
    axes = {'cell': {'eurobert-static': ''}, 'lr': {f'{lr:g}': ''}, 'seed': {'s0': '--seed 0'}}
    rules = [{'when': {}, 'flags': cell_flags(S2, budget, lr, 'eurobert', 'static', schedule=schedule)}]
    return _grid(f'p2sched_d{budget}{schedule_tag(schedule)}', axes, rules)


SIZE_NAMES = tuple(size.name for size in SIZES)
LR_MULTIPLIERS = {'x0.5': 0.5, 'x0.71': 0.71, 'x1': 1.0, 'x1.41': 1.41, 'x2': 2.0}


def lr_sweep_grid(
    budget: str = '0.353', sizes: tuple[str, ...] = SIZE_NAMES, schedule: str = 'cosine'
) -> dict[str, Any]:
    """B1a: five rates a factor of about sqrt(2) apart around each size's centre, StaticLM and twin, `eurobert`."""
    chosen = [size for size in SIZES if size.name in sizes]
    rules: list[dict[str, Any]] = []
    for size in chosen:
        for family in FAMILIES:
            for label, multiplier in LR_MULTIPLIERS.items():
                flags = cell_flags(size, budget, lr_centre(size) * multiplier, 'eurobert', family, schedule=schedule)
                rules.append({'when': {'size': [size.name], 'family': [family], 'lr': [label]}, 'flags': flags})
    if 'S7' in sizes:
        rules.append({'when': {'size': ['S7']}, 'tier': 1})  # the largest body last, as in P1
    axes = {
        'family': dict.fromkeys(FAMILIES, ''),
        'size': {size.name: '' for size in chosen},
        'lr': dict.fromkeys(LR_MULTIPLIERS, ''),
        'seed': {'s0': '--seed 0'},
    }
    return _grid(f'p2lr_d{budget}{schedule_tag(schedule)}', axes, rules)


def fit_lr(rows: list[dict[str, str]], budget: str = '0.353', schedule: str = 'cosine') -> dict[str, Any]:
    """Per family, each size's best rate (`scaling.best_lr`) and the line `log LR* = intercept + slope log N` through
    them, from the export rows (`run`, `learning_rate`, `dev_ce`, `params_trainable`) of
    `lr_sweep_grid(budget, schedule=schedule)`.
    Sizes whose sweep lacks a rate are left out and named; fewer than three complete sizes is an error."""
    import numpy as np

    result: dict[str, Any] = {}
    for family in FAMILIES:
        points: dict[str, list[tuple[float, float]]] = {}
        params: dict[str, int] = {}
        for row in rows:
            prefix = f'p2lr_d{budget}{schedule_tag(schedule)}_{family}_'
            if row['run'].startswith(prefix):
                size = row['run'].removeprefix(prefix).split('_')[0]
                points.setdefault(size, []).append((float(row['learning_rate']), float(row['dev_ce'])))
                params[size] = int(row['params_trainable'])
        if not points:
            continue
        missing = sorted(size for size, p in points.items() if len(p) < len(LR_MULTIPLIERS))
        complete = {size: p for size, p in points.items() if size not in missing}
        if len(complete) < 3:
            raise ValueError(
                f'{family}: {len(complete)} sizes have a complete sweep, the fit needs 3; incomplete: {missing}'
            )
        best = {size: best_lr(sorted(p)) for size, p in complete.items()}
        slope, intercept = np.polyfit(
            np.log([params[size] for size in sorted(best)]), np.log([best[size][0] for size in sorted(best)]), 1
        )
        result[family] = {
            'slope': float(slope),
            'intercept': float(intercept),
            'incomplete_sizes': missing,
            'best': {
                size: {'lr': lr, 'at_edge': edge, 'params_trainable': params[size]}
                for size, (lr, edge) in best.items()
            },
        }
    return result


def in_checkout(grid: dict[str, Any], code: str) -> dict[str, Any]:
    """`grid` with its `code/` paths (the train config and the model configs) under the run root's link `code`."""
    if code == 'code':
        return grid
    if not re.fullmatch(r'[A-Za-z0-9._-]+', code):
        raise ValueError(f'code must be the name of a link in the run root, got {code!r}')
    text = yaml.safe_dump(grid, sort_keys=False, width=1000)
    return yaml.safe_load(re.sub(r'(?<![\w/])code/', f'{code}/', text))


def _rates(pairs: list[str], needed: tuple[str, ...] = (*BODIES, 'twin')) -> dict[str, float]:
    rates = {}
    for pair in pairs:
        name, _, value = pair.partition('=')
        rates[name] = float(value)
    if set(rates) != set(needed):
        raise SystemExit(f'--lr needs one rate for each of {sorted(needed)}, got {sorted(rates)}')
    return rates


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    grid = commands.add_parser('grid', help='Print a grid file.')
    grid.add_argument('kind', choices=('canary', 'pp2', 'pp1', 'schedule', 'lr_sweep'))
    grid.add_argument('--budget', choices=sorted(BUDGETS))
    grid.add_argument(
        '--lr', nargs='+', default=[], help='pp1: body=rate for each body and twin=rate; schedule: eurobert=rate.'
    )
    grid.add_argument('--schedule', default='cosine', help='pp1, schedule, lr_sweep: cosine or wsd:<share>.')
    grid.add_argument('--sizes', nargs='+', default=list(SIZE_NAMES), help='lr_sweep: the sizes.')
    grid.add_argument(
        '--code', default='code', help="The run root's link to the checkout the runs read their configs from."
    )
    commands.add_parser('table', help='Print the ladder: parameters of the encoders in pretraining.')
    fit = commands.add_parser('fit', help='Fit the learning rate to size from an exported table of the LR sweep.')
    fit.add_argument('table')
    fit.add_argument('--budget', choices=sorted(BUDGETS), default='0.353')
    fit.add_argument('--schedule', default='cosine', help='The schedule the sweep ran: cosine or wsd:<share>.')
    args = parser.parse_args(argv)
    if args.command == 'table':
        print('size\td_model\tn_layer\tN_body\ttrainable_static\ttrainable_twin\tlr_centre\twarmup_0.706')
        for size in SIZES:
            print(
                f'{size.name}\t{size.d_model}\t{size.n_layer}\t{size.body("llama")}\t{trainable(size, "static")}\t'
                f'{trainable(size, "twin")}\t{lr_centre(size):.3e}\t{warmup_steps(size, "0.706")}'
            )
        return
    if args.command == 'fit':
        import csv
        import json

        with open(args.table) as table:
            json.dump(fit_lr(list(csv.DictReader(table)), args.budget, args.schedule), sys.stdout, indent=2)
        print()
        return
    if args.kind == 'canary':
        out = canary_grid(args.budget or '0.706')
    elif args.kind == 'pp2':
        out = pp2_grid(args.budget or '0.353')
    elif args.kind == 'pp1':
        out = pp1_grid(_rates(args.lr), args.budget or '0.706', args.schedule)
    elif args.kind == 'schedule':
        out = schedule_grid(_rates(args.lr, ('eurobert',))['eurobert'], args.schedule, args.budget or '0.353')
    else:
        out = lr_sweep_grid(args.budget or '0.353', tuple(args.sizes), args.schedule)
    print(f'# Written by python -m staticlm_research.encoder_grid {" ".join(sys.argv[1:] if argv is None else argv)}')
    print(yaml.safe_dump(in_checkout(out, args.code), sort_keys=False, width=1000), end='')


if __name__ == '__main__':
    main()
