"""Throwaway: an upper bound for a deterministic plan.

Samples M continuations of K tokens from a trained LM, averages their content codes, and uses the average as the plan.
This approximates the best regression target a planner could reach if it knew what that LM knows.
"""

import argparse
import json
import os

import numpy as np
import sd
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--ckpt', required=True)
p.add_argument('--layers', type=int, required=True)
p.add_argument('--out', required=True)
p.add_argument('--name', required=True)
p.add_argument('--K', type=int, default=8)
p.add_argument('--M', type=int, default=32)
p.add_argument('--windows', type=int, default=64)
p.add_argument('--gamma', type=float, default=0.7)
p.add_argument('--width', type=int, default=256)
p.add_argument('--T', type=int, default=512)
a = p.parse_args()
torch.manual_seed(0)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
val = torch.from_numpy(np.fromfile(f'{a.data}/valid.bin', dtype=np.uint16).astype(np.int32))
train = torch.from_numpy(np.fromfile(f'{a.data}/train.bin', dtype=np.uint16).astype(np.int32))
uni = torch.from_numpy(np.load(f'{a.data}/unigram.npy')).float().to(dev)
E = torch.from_numpy(np.load(f'{a.data}/table.npy')).float().to(dev)
V = E.shape[0]
Ec, Eu = E / E.norm(dim=1).median(), F.normalize(E, dim=1)
gk = a.gamma ** torch.arange(a.K, device=dev).float()
m = sd.Direct(V, a.width, a.layers, a.T).to(dev)
m.load_state_dict(torch.load(a.ckpt, map_location=dev))
m.eval()
order = torch.argsort(uni, descending=True)
fset = torch.zeros(V, dtype=torch.bool, device=dev)
fset[order[:1024]] = True


def code(tok):
    return Ec[tok].sum(-2), (Eu[tok] * gk[:, None]).sum(-2)


def next_logits(seq):
    inp = torch.cat([torch.full_like(seq[:, :1], V), seq], 1)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
        return m.out(m.stack(m.emb(inp))[:, -1]).float()


with torch.no_grad():
    chunk = train[: 200000 * a.K].view(-1, a.K).to(dev).long()
    const_c, const_o = (v.mean(0) for v in code(chunk))
    K, S, M = a.K, a.T // a.K, a.M
    W = min(a.windows, len(val) // a.T)
    xw = val[: W * a.T].view(W, a.T)
    acc = {}

    def add(k, v):
        acc.setdefault(k, []).append(v.float().cpu())

    def cover(c_plan, y, N=256):
        top = (F.normalize(c_plan, dim=-1) @ F.normalize(Ec, dim=-1).T).topk(N, -1).indices
        ins = fset[None].expand(c_plan.shape[0], V).clone()
        ins.scatter_(1, top, True)
        return ins.gather(1, y).float().mean(1)

    for i in range(0, W, 8):
        x = xw[i : i + 8].to(dev).long()
        B = x.shape[0]
        for s in (S // 4, S // 2, 3 * S // 4, S - 1):
            pos = s * K
            y = x[:, pos : pos + K]
            seq = x[:, :pos].repeat_interleave(M, 0)
            for k in range(K):
                lg = next_logits(seq)
                if k == 0:
                    add('lm_top1_first_token', (lg[::M].argmax(-1) == y[:, 0]))
                seq = torch.cat([seq, torch.multinomial(torch.softmax(lg, -1), 1)], 1)
            sc, so = code(seq[:, pos:].view(B, M, K))
            tc, to = code(y)
            for label, pc, po in (
                ('mean_of_samples', sc.mean(1), so.mean(1)),
                ('one_sample', sc[:, 0], so[:, 0]),
                ('constant', const_c.expand(B, -1), const_o.expand(B, -1)),
            ):
                add(f'{label}/cos_c', F.cosine_similarity(pc, tc, dim=-1))
                add(f'{label}/cos_o', F.cosine_similarity(po, to, dim=-1))
                add(f'{label}/first_tok_acc', ((po @ Eu.T).argmax(-1) == y[:, 0]))
                add(f'{label}/cov_N256_F1024', cover(pc, y))
            add('true/cov_N256_F1024', cover(tc, y))
            add('frequent_1024_only', fset[y].float().mean(1))
res = {k: sd.boot(torch.cat(v).numpy()) for k, v in acc.items()}
os.makedirs(a.out, exist_ok=True)
with open(f'{a.out}/{a.name}.json', 'w') as out_file:
    json.dump({'args': vars(a), 'eval': res}, out_file)
for k in sorted(res):
    print(k, [round(v, 3) for v in res[k]], flush=True)
