"""Throwaway: print the result JSONs of one output directory as Markdown tables.

usage: summarize.py <out dir> [--select] [run names to print examples for ...]
--select keeps, per (task, condition, layers, seed), the step budget with the lowest final dev CE.
"""

import glob
import json
import sys


def label(a):
    if a['cond'] == 'none':
        return 'LM only (no vector)'
    s = {'raw': 'raw', 'show': 'show rows', 'res': 'residual'}[a['cond']] + (' + map' if a['map'] else '')
    return s + (' [oracle: target vector]' if a['vec'] == 'oracle' else '')


def key(a):
    return (a['task'], a['vec'], a['cond'], a['map'], a['layers'], a['seed'])


args = [x for x in sys.argv[2:] if x != '--select']


def read(path):
    with open(path) as f:
        return json.load(f)


rows = [read(f) for f in sorted(glob.glob(f'{sys.argv[1]}/*.json'))]
if '--select' in sys.argv:
    best = {}
    for j in rows:
        k = key(j['args'])
        if k not in best or j['eval']['dev_ce'] < best[k]['eval']['dev_ce']:
            best[k] = j
    budgets = {}
    for j in rows:
        budgets.setdefault(key(j['args']), []).append(f'{j["args"]["steps"]}:{j["eval"]["dev_ce"]:.3f}')
    rows = list(best.values())
rows.sort(key=lambda j: (key(j['args']), j['args']['steps']))
print(
    '| name | task | condition | layers | seed | steps | best dev step in run | dev CE | test CE | BLEU | chrF | copy BLEU / chrF | hyp/ref len | params (body) | train s | GPU |'
)
print('|' + '---|' * 16)
for j in rows:
    a, e = j['args'], j['eval']
    print(
        f'| {a["name"]} | {a["task"]} | {label(a)} | {a["layers"]} | {a["seed"]} | {a["steps"]} | {j["best_dev_step"]} | {e["dev_ce"]:.3f} | {e["test_ce"]:.3f} | '
        f'{e["bleu"]:.1f} | {e["chrf"]:.1f} | {e["copy_bleu"]:.1f} / {e["copy_chrf"]:.1f} | {e["hyp_len"]:.1f}/{e["ref_len"]:.1f} | '
        f'{j["params"] / 1e6:.2f}M ({j["params_body"] / 1e6:.2f}M) | {j["train_sec"]:.0f} | {j["gpu"].replace("NVIDIA ", "")} |'
    )
if '--select' in sys.argv:
    print('\nfinal dev CE per budget (steps:dev CE)\n')
    for j in rows:
        print(
            f'- {j["args"]["name"].rsplit("_s", 1)[0]}: {", ".join(sorted(budgets[key(j["args"])], key=lambda s: int(s.split(":")[0])))}'
        )
for name in args:
    j = next(r for r in rows if r['args']['name'] == name)
    print(f'\n{name}\n')
    for x in j['examples']:
        print(f'- src: {x["src"]} | ref: {x["ref"]} | hyp: {x["hyp"]}')
