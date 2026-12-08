"""The grids of P3, block diffusion (p3-design.md sections 6 and 8, step 5, with its amendments after Q0 and after P1's
grid changed). P3 trains the next-token model nowhere P1's grid has it: its block-diffusion models share P1's recipe
(the Llama body, cosine to 10% of the peak, P1's fitted rate law) and P1's budgets, so that every P3 cell has P1's
next-token cell of the same size, budget and schedule as its reference.

    python -m staticlms_research.block_grid grid q1 --lr_fit fit.json RECIPE > p3_q1.yaml
    python -m staticlms_research.block_grid grid q1init --lr_fit fit.json --init_from outputs/<P1 S2 0.353B run> RECIPE
    python -m staticlms_research.block_grid list                # the presets and what each holds

RECIPE is the recipe of the P1 sweep the fit comes from (`--body llama --schedule cosine:0.1 --lr_centre ...
--lr_exponent ...`); the fit's recipe tag must match it. The model is P1's model of the size and family (its model
config and trained count); block diffusion is the training flag `--block_diffusion_size` and the dev loss becomes the
bound (`staticlms_research.block_diffusion`), so the grids score no downstream suite.

A preset that starts from P1's model (`q1init`, `g1init`) reads the training files after those its model read, so that
it continues on data that model has not seen: `q1init` the first 0.353B of file 001 after the model of 0.353B (half of
file 000), `g1init` file 002 after the models of 1.41B (files 000-001). The training refuses a start whose model's
`run_identity.json` names a block directory the run reads (`staticlms_research.train`).
"""

import argparse
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from staticlms_research.scaling import (
    BATCH,
    BLOCKS,
    FAMILIES,
    LR_MULTIPLIERS,
    SIZE,
    SIZES,
    TRAIN_FILES,
    Family,
    Recipe,
    _cell_grid,
    _fitted_rate,
    fit_tag,
    steps,
    train_files,
)

BLOCK_SIZES = {'bd2': 2, 'bd4': 4, 'bd8': 8, 'bd16': 16, 'mdlm': 512}
"""Block-diffusion families of StaticLM by label: the block size; `mdlm` is one block of the whole sequence."""


def _block(family: Family, size: int) -> Family:
    return replace(family, objective=f'--block_diffusion_size {size}')


P3_FAMILIES: dict[str, Family] = {
    **{label: _block(FAMILIES['static'], size) for label, size in BLOCK_SIZES.items()},
    # C4's controls under block diffusion (L = 4) and their next-token counterparts at P3's seeds and budget.
    'bd4-twin': _block(FAMILIES['twin'], 4),
    'bd4-normperm': _block(FAMILIES['normperm'], 4),
    'static': FAMILIES['static'],
    'twin': FAMILIES['twin'],
    'normperm': FAMILIES['normperm'],
}


@dataclass(frozen=True)
class Preset:
    """A grid of the design: `families` x `sizes` x `seeds` at `budget`, rates times `lr_multipliers`."""

    what: str
    budget: str
    families: tuple[str, ...]
    sizes: tuple[str, ...]
    seeds: tuple[int, ...] = (0,)
    lr_multipliers: tuple[str, ...] = ()
    group: str = 'p3-pilot'
    init_budget: str | None = None
    """The budget of P1's model a preset starts from; None for a preset that starts from scratch."""


PRESETS = {
    'q1': Preset(
        "Q1: BD L4, L16 and MDLM at S2 at P1's 0.353B column (Q4 reads them)",
        '0.353',
        ('bd4', 'bd16', 'mdlm'),
        ('S2',),
    ),
    'q1scratch': Preset('Q1: BD L4 at S2 from scratch at 0.706B, the control of q1init', '0.706', ('bd4',), ('S2',)),
    'q1init': Preset(
        "Q1: BD L4 at S2 for 0.353B from P1's S2 0.353B model (0.706B in all)",
        '0.353',
        ('bd4',),
        ('S2',),
        init_budget='0.353',
    ),
    'g1init': Preset(
        "X7: the BD L4 ladder from P1's next-token model of each size at 1.41B, 0.353B more",
        '0.353',
        ('bd4',),
        tuple(s.name for s in SIZES),
        group='p3-ladder',
        init_budget='1.41',
    ),
    'q2': Preset(
        "Q2: BD L4 at S2 and S5, x0.5-x2 of P1's rate, 0.353B",
        '0.353',
        ('bd4',),
        ('S2', 'S5'),
        lr_multipliers=tuple(LR_MULTIPLIERS),
    ),
    'g1': Preset(
        "G1: the BD L4 ladder at P1's 1.41B column", '1.41', ('bd4',), tuple(s.name for s in SIZES), group='p3-ladder'
    ),
    'g2': Preset(
        'G2: block sizes 2, 8, 16 at S2 and S5, 1.41B', '1.41', ('bd2', 'bd8', 'bd16'), ('S2', 'S5'), group='p3-ladder'
    ),
    'g3': Preset(
        'G3: seeds 1 and 2 of BD L4 at S2 and S5, 1.41B', '1.41', ('bd4',), ('S2', 'S5'), (1, 2), group='p3-ladder'
    ),
    'g4': Preset(
        'G4: C4 under block diffusion: StaticLM, twin and permuted table, 3 seeds, S2 and S5, 0.353B',
        '0.353',
        ('bd4', 'bd4-twin', 'bd4-normperm'),
        ('S2', 'S5'),
        (0, 1, 2),
        group='p3-control',
    ),
    'g4ar': Preset(
        "G4's next-token side where P1 has no cell: the twin and the permuted table at seeds 0-2, StaticLM at seeds "
        "1-2 (P1's 0.353B column holds StaticLM seed 0), S2 and S5, 0.353B",
        '0.353',
        ('static', 'twin', 'normperm'),
        ('S2', 'S5'),
        (0, 1, 2),
        group='p3-control',
    ),
    'g7': Preset('G7: the MDLM reference at S5, 1.41B', '1.41', ('mdlm',), ('S5',), group='p3-ladder'),
}
"""The design's training grids by label. Q3 and G5 (speculative heads), Q5 and G6 (step distillation) are not built
yet; Q4 and Q6 train nothing."""
SKIPPED = {'g4ar': [{'family': ['static'], 'seed': ['s0']}]}
"""Cells a preset leaves to P1's grid."""


def halve_micro_batch(flags: str) -> str:
    """`flags` with half the micro-batch and twice the accumulation: a block-diffusion step reads 2N positions, so
    P1's micro-batches, chosen for N in 24 GB, would not fit (not measured; a canary per size checks it)."""
    match = re.search(r'--per_device_train_batch_size (\d+) --gradient_accumulation_steps (\d+)', flags)
    assert match is not None
    micro, steps = int(match[1]), int(match[2])
    return flags.replace(
        match[0], f'--per_device_train_batch_size {micro // 2} --gradient_accumulation_steps {steps * 2}'
    )


def unseen_blocks(flags: str, init_budget: str) -> str:
    """`flags` reading the training files that follow those of `init_budget` (`scaling.train_files`), as many as
    they named before."""
    match = re.search(r'--train_blocks (\S+(?: [^-\s]\S*)*)', flags)
    assert match is not None
    needed = len(match[1].split())
    first = len(train_files(steps(init_budget) * BATCH))
    files = TRAIN_FILES[first : first + needed]
    if len(files) < needed:
        raise ValueError(
            f'init_budget {init_budget!r} leaves {len(files)} training files after its {first}, fewer than {needed}'
        )
    return flags.replace(match[0], f'--train_blocks {" ".join(BLOCKS.format(file) for file in files)}')


def grid(name: str, fit: dict[str, Any], recipe: Recipe, init_from: str | None = None) -> dict[str, Any]:
    """The grid file of preset `name`.

    Raises:
        ValueError: `init_from` is missing for a preset that starts from P1's model, or given for another; or the
            fit is of another recipe; or the recipe gives StaticLM another input (`Recipe.require_default_input`).
    """
    recipe.require_default_input(f'block_grid {name}')
    preset = PRESETS[name]
    if (preset.init_budget is not None) != (init_from is not None):
        raise ValueError(f'{name} {"needs" if preset.init_budget else "does not take"} init_from')
    registry = P3_FAMILIES
    if init_from is not None:
        path = Path(init_from)
        if path.is_absolute() or init_from.startswith('~') or '..' in path.parts:
            raise ValueError(f'init_from must be a path inside the run root: {init_from}')
        if len(preset.sizes) > 1 and '{size}' not in init_from:
            raise ValueError(f'{name} spans sizes, so init_from must name the model of each by {{size}}')
    out = _cell_grid(
        f'p3{name}_d{preset.budget}_{recipe.tag}_{fit_tag(fit, preset.families, registry)}',
        preset.group,
        preset.budget,
        preset.families,
        [SIZE[size] for size in preset.sizes],
        _fitted_rate(fit, recipe, registry),
        recipe,
        preset.seeds,
        {label: LR_MULTIPLIERS[label] for label in preset.lr_multipliers},
        registry=registry,
        downstream=False,
    )
    for rule in out['rules']:
        if 'flags' not in rule:
            continue
        if '--block_diffusion_size' in registry[rule['when']['family'][0]].objective:
            rule['flags'] = halve_micro_batch(rule['flags'])
        if init_from is not None:
            assert preset.init_budget is not None
            rule['flags'] = unseen_blocks(rule['flags'], preset.init_budget)
            rule['flags'] += f' --init_from {init_from.format(size=rule["when"]["size"][0])}'
    out['rules'] += [{'when': when, 'skip': True} for when in SKIPPED.get(name, [])]
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list', help='Print the presets.')
    command = commands.add_parser('grid', help='Print the grid file of a preset.')
    command.add_argument('preset', choices=sorted(PRESETS))
    command.add_argument('--lr_fit', type=Path, required=True, help="P1's fit of the recipe's sweep (scaling fit).")
    command.add_argument(
        '--init_from', help="Run-root relative directory of P1's saved model (q1init); {size} for each size (g1init)."
    )
    command.add_argument('--body', default='llama', help="P1's body (default: llama).")
    command.add_argument('--model_config', default='')
    command.add_argument('--size_overrides')
    command.add_argument('--schedule', default='cosine:0.1')
    command.add_argument('--lr_centre', type=float, default=Recipe.lr_centre)
    command.add_argument('--lr_exponent', type=float, default=Recipe.lr_exponent)
    args = parser.parse_args(argv)
    if args.command == 'list':
        for label, preset in PRESETS.items():
            print(f'{label}: {preset.what}')
        return
    try:
        recipe = Recipe(
            args.body,
            args.model_config,
            args.size_overrides,
            args.schedule,
            lr_centre=args.lr_centre,
            lr_exponent=args.lr_exponent,
        )
        out = grid(args.preset, json.loads(args.lr_fit.read_text()), recipe, args.init_from)
    except ValueError as error:
        parser.error(str(error))
    # The arguments, not the command line: --lr_fit names a file of the machine.
    print(f'# Written by python -m staticlms_research.block_grid grid {args.preset} {recipe}')
    print(yaml.safe_dump(out, sort_keys=False, width=1000), end='')


if __name__ == '__main__':
    main()
