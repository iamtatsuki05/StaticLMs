"""Print the grid (`staticlm_research.sweep`) of the P1 objective ablations: S2, the StaticLM family, the grid's recipe
at one pass over the training file, the size's centre rate, and per family only the objective's flags.

    python research/tools/objective_grid.py --code code-obj --seeds 0 1 2 > obj.yaml
    python research/tools/objective_grid.py --code code-obj --canary --families nextchunk meap > obj_canary.yaml

`--code` is the run root's link to the checkout the runs use; `--canary` stops each run after 300 steps.
"""

import argparse

import yaml

from staticlm_research.scaling import COMMON, SIZES, Recipe, _family_axis, _grid, lr_centre, run_flags

OBJECTIVES = {
    'control': '',
    # Chunk 16 and weight 0.2, chosen without a sweep: see the PR.
    'nextchunk': '--next_chunk_loss_weight 0.2 --next_chunk_size 16',
    'meap': '--input_mask_rate 0.15',
}
BUDGET = '0.706'
CANARY_STEPS = 300


def objective_grid(code: str, families: list[str], seeds: list[int], canary: bool) -> dict[str, object]:
    size = next(size for size in SIZES if size.name == 'S2')
    recipe = Recipe(model_config=f'{code}/research/config/model/lfm2/lm_lfm2_{{size}}.json')
    flags = run_flags(size, BUDGET, lr_centre(size, recipe.body), recipe)
    name = f'p1obj{"canary" if canary else ""}_d{BUDGET}_{recipe.tag}'
    grid = _grid(name, 'p1-objectives', {}, [], recipe)
    grid['train_config'] = f'{code}/examples/config/train/lm_baseline_fineweb_blocks.yaml'
    grid['flags'] = f'{COMMON} {_family_axis()["static"]} {flags}' + (f' --max_steps {CANARY_STEPS}' if canary else '')
    grid['axes'] = {
        'objective': {family: OBJECTIVES[family] for family in families},
        'size': {size.name: ''},
        'seed': {f's{seed}': f'--seed {seed}' for seed in seeds},
    }
    return grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--code', required=True, help='The run root link of the checkout, e.g. code-obj.')
    parser.add_argument('--families', nargs='+', choices=sorted(OBJECTIVES), default=list(OBJECTIVES))
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--canary', action='store_true')
    args = parser.parse_args()
    grid = objective_grid(args.code, args.families, args.seeds, args.canary)
    print(yaml.safe_dump(grid, sort_keys=False, width=1000), end='')


if __name__ == '__main__':
    main()
