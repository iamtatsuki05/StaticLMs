"""Throwaway: turn the per-run JSON files into Markdown tables. Usage: python summarize.py <out_dir>"""

import glob
import json
import math
import sys

V, L1 = 29528, 12 * 256 * 256


def macs_direct(layers, scan=V):
    return scan * 256 + layers * L1


def macs_span(lp, lr, k, cand=1280):
    return cand * 256 + lr * L1 + 3 * 65536 + lp * L1 / k + V * 256 / k + 8 * 65536 / k


def f(x, d=3):
    return '-' if x is None else f'{x:.{d}f}'


def ci(e, k):
    return f'{e[k][0]:.3f} [{e[k][1]:.3f}, {e[k][2]:.3f}]' if k in e else '-'


runs = {}
for p in sorted(glob.glob(f'{sys.argv[1]}/*.json')):
    with open(p) as run_file:
        d = json.load(run_file)
    runs[d['args']['name']] = d
print(
    f'{len(runs)} runs. steps={sorted({d["args"]["steps"] for d in runs.values()})}, tokens seen={sorted({d["tokens_seen"] for d in runs.values()})}\n'
)

print('## Direct (next-token LM)\n')
print(
    '| run | layers | input table | params | dev CE (95% CI) | ppl | accept len | CE top-8192 only (delta) | CE top-2048 only (delta) | MACs/token full | MACs/token top-8192 |'
)
print('|---|---|---|---|---|---|---|---|---|---|---|')
for n, d in runs.items():
    a, e = d['args'], d['eval']
    if a['mode'] != 'direct':
        continue
    s8, s2 = e['slce_F8192_best'], e['slce_F2048_best']
    print(
        f'| {n} | {a["layers"]} | {a["in_table"]} | {d["params"] / 1e6:.1f}M | {ci(e, "ce")} | {math.exp(e["ce"][0]):.1f} | {f(e["accept_len"][0], 2)} | '
        f'{f(s8["ce"][0])} (+{f(s8["loss_vs_full"])}) | {f(s2["ce"][0])} (+{f(s2["loss_vs_full"])}) | {macs_direct(a["layers"]) / 1e4:.0f}万 | {macs_direct(a["layers"], 8192) / 1e4:.0f}万 |'
    )

print('\n## Planner only (regression to the content vector of the next K tokens)\n')
print(
    '| run | plan layers | K | cos(c) | cos(o) | first-token acc from o | coverage N=64 | N=256 | N=512 | frequent 1,024 only |'
)
print('|---|---|---|---|---|---|---|---|---|---|')
for n, d in runs.items():
    a, e = d['args'], d['eval']
    if a['mode'] != 'planner':
        continue
    print(
        f'| {n} | {a["plan_layers"]} | {a["K"]} | {f(e["cos_c"][0])} | {f(e["cos_o"][0])} | {f(e["first_tok_acc"][0])} | '
        f'{f(e["cov_N64_F1024"][0])} | {f(e["cov_N256_F1024"][0])} | {f(e["cov_N512_F1024"][0])} | {f(e["cov_F1024_only"][0])} |'
    )

print('\n## Two-stage (planner + realizer)\n')
print(
    '| run | plan src | cond | target | table | Lp | Lr | K | dev CE (95% CI) | ppl | accept len | cos(c) | coverage N=256 | shortlist delta (unigram) | shortlist delta (plan-aware) | MACs/token shortlist | MACs/token full scan |'
)
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for n, d in runs.items():
    a, e = d['args'], d['eval']
    if a['mode'] != 'span':
        continue
    lp = 0 if a['plan'] == 'true' else a['plan_layers']
    su = e.get('slce_uni_best', {}).get('loss_vs_full')
    sp = e.get('slce_plan_best', {}).get('loss_vs_full')
    full = V * 256 + a['layers'] * L1 + 3 * 65536 + lp * L1 / a['K'] + 8 * 65536 / a['K']
    print(
        f'| {n} | {a["plan"]} | {a["cond"]} | {a["target"]} | {a["table"]} | {lp} | {a["layers"]} | {a["K"]} | {ci(e, "ce")} | {math.exp(e["ce"][0]):.1f} | {f(e["accept_len"][0], 2)} | '
        f'{f(e["cos_c"][0]) if "cos_c" in e else "-"} | {f(e["cov_N256_F1024"][0]) if "cov_N256_F1024" in e else "-"} | {f(su)} | {f(sp)} | {macs_span(lp, a["layers"], a["K"]) / 1e4:.0f}万 | {full / 1e4:.0f}万 |'
    )

print('\n## CE by position inside the span (two-stage)\n')
print('| run | ' + ' | '.join(f'k={k}' for k in range(8)) + ' |')
print('|---|' + '---|' * 8)
for n, d in runs.items():
    a, e = d['args'], d['eval']
    if a['mode'] == 'span' and a['K'] == 8:
        print(f'| {n} | ' + ' | '.join(f(e[f'ce_k{k}'][0], 2) for k in range(8)) + ' |')
ref = runs.get('d_L1')
if ref:
    print(
        '| d_L1 (direct, same 8-token grid) | ' + ' | '.join(f(ref['eval'][f'ce_k{k}'][0], 2) for k in range(8)) + ' |'
    )
