"""Throwaway prototype: sample the content vector of the next span with a small flow-matching head, then decode it.

Tests whether generation works when the plan is sampled (sharp) instead of regressed (blurry).
The decoder is the oracle-plan realizer from sd.py, trained here with noisy plans so it tolerates imperfect samples.
Scores 64 generated tokens after a 256-token gold prefix with a separately trained 8-layer LM as evaluator.
"""

import argparse
import json
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import sd
import torch
import torch.nn.functional as F
from torch import nn


class PlanFlow(nn.Module):
    def __init__(self, V, Ec, Eu, K, gamma, d, layers, T, content_only=False, uncond=False):
        super().__init__()
        dE = Ec.shape[1]
        self.K, self.dz = K, dE if content_only else 2 * dE
        self.content_only, self.uncond = content_only, uncond
        self.register_buffer('Ec', Ec)
        self.register_buffer('Eu', Eu)
        self.register_buffer('gk', gamma ** torch.arange(K).float())
        self.register_buffer('mu', torch.zeros(self.dz))
        self.register_buffer('sd', torch.ones(self.dz))
        self.small = nn.Embedding(V, 64)
        self.sum_in = nn.Linear(3 * dE + 64 + 4 * 64, d)
        self.bos = nn.Parameter(torch.zeros(d))
        self.planner = sd.Stack(d, layers, T // K)
        w = 1024
        self.inp = nn.Linear(self.dz + d + 64, w)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.GELU(), nn.Linear(w, w)) for _ in range(4)
        )
        self.out = nn.Linear(w, self.dz)

    def full_code(self, xs):
        c = self.Ec[xs].sum(2)
        o = (self.Eu[xs] * self.gk[None, None, :, None]).sum(2)
        return torch.cat([c, o], -1)

    def code(self, xs):
        z = self.full_code(xs)
        return z[..., : z.shape[-1] // 2] if self.content_only else z

    def context(self, xs):
        B, S, _ = xs.shape
        z = self.full_code(xs)
        dE = z.shape[-1] // 2
        back = (self.Eu[xs] * self.gk.flip(0)[None, None, :, None]).sum(2)
        sm = self.small(xs)
        u = self.sum_in(torch.cat([z[..., :dE], z[..., dE:], back, sm.sum(2), sm[:, :, -4:].reshape(B, S, -1)], -1))
        h = self.planner(torch.cat([self.bos.expand(B, 1, -1), u[:, :-1]], 1))
        return torch.zeros_like(h) if self.uncond else h

    def velocity(self, zt, h, t):
        f = torch.exp(-math.log(1000.0) * torch.arange(32, device=zt.device) / 32)
        te = torch.cat([torch.sin(t[..., None] * 1000 * f), torch.cos(t[..., None] * 1000 * f)], -1)
        y = self.inp(torch.cat([zt, h, te.to(zt.dtype)], -1))
        for b in self.blocks:
            y = y + b(y)
        return self.out(y)

    def loss(self, x):
        xs = x.view(x.shape[0], -1, self.K)
        zn = (self.code(xs) - self.mu) / self.sd
        h = self.context(xs)
        t = torch.rand(zn.shape[:2], device=zn.device)
        eps = torch.randn_like(zn)
        zt = (1 - t[..., None]) * eps + t[..., None] * zn
        return ((self.velocity(zt, h, t).float() - (zn - eps)) ** 2).mean()

    @torch.no_grad()
    def sample(self, h, steps):
        z = torch.randn(h.shape[0], self.dz, device=h.device)
        for i in range(steps):
            t = torch.full((h.shape[0],), i / steps, device=h.device)
            z = z + self.velocity(z, h, t).float() / steps
        return z * self.sd + self.mu


def distinct(tokens):
    return float(np.mean([len(set(r)) / len(r) for r in tokens.tolist()]))


@torch.no_grad()
def nll(evaluator, gen, lo, hi):
    lg = evaluator.logits(gen).float()[:, lo:hi]
    return (
        F.cross_entropy(lg.reshape(-1, lg.shape[-1]), gen[:, lo:hi].reshape(-1), reduction='none')
        .view(gen.shape[0], -1)
        .mean(1)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--ckpt_dir', required=True, help='holds sv_d_L1.pt, sv_d_L2.pt, sv_d_L8.pt from sd.py --save')
    p.add_argument('--K', type=int, default=8)
    p.add_argument('--gamma', type=float, default=0.7)
    p.add_argument('--plan_layers', type=int, default=4)
    p.add_argument('--layers', type=int, default=1)
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--T', type=int, default=512)
    p.add_argument('--bs', type=int, default=64)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--warmup', type=int, default=300)
    p.add_argument('--noise', type=float, default=0.3)
    p.add_argument('--flow_steps', type=int, default=32)
    p.add_argument('--prefix', type=int, default=256)
    p.add_argument('--gen_spans', type=int, default=8)
    p.add_argument('--eval_windows', type=int, default=256)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument(
        '--code',
        choices=['co', 'c'],
        default='co',
        help='what the flow samples: content+order sums, or the content sum only',
    )
    p.add_argument('--uncond', action='store_true', help='drop the context (baseline for the flow loss)')
    a = p.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = lambda: torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda')
    train = torch.from_numpy(np.fromfile(f'{a.data}/train.bin', dtype=np.uint16).astype(np.int32)).to(dev)
    val = torch.from_numpy(np.fromfile(f'{a.data}/valid.bin', dtype=np.uint16).astype(np.int32))
    E = torch.from_numpy(np.load(f'{a.data}/table.npy')).float()
    V = E.shape[0]
    Ec, Eu = E / E.norm(dim=1).median(), F.normalize(E, dim=1)
    ra = SimpleNamespace(
        mode='span',
        plan='true',
        cond='res',
        target=a.code,
        K=a.K,
        gamma=a.gamma,
        width=a.width,
        T=a.T,
        layers=a.layers,
        plan_layers=0,
        noise=a.noise,
        lam=1.0,
    )
    real = sd.Span(ra, V, Ec, Eu).to(dev)
    pf = PlanFlow(V, Ec, Eu, a.K, a.gamma, a.width, a.plan_layers, a.T, a.code == 'c', a.uncond).to(dev)
    ar = torch.arange(a.T, device=dev)
    batch = lambda n: train[torch.randint(0, len(train) - a.T, (n,), device=dev)[:, None] + ar[None]].long()
    with torch.no_grad():
        z = pf.code(batch(256).view(256, -1, a.K)).reshape(-1, pf.dz)
        pf.mu.copy_(z.mean(0))
        pf.sd.copy_(z.std(0).clamp_min(1e-4))
    params = list(real.parameters()) + list(pf.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))
    t0, curve = time.time(), []
    for step in range(a.steps):
        for g in opt.param_groups:
            g['lr'] = a.lr * sched(step)
        x = batch(a.bs)
        with amp():
            ce, _ = real(x)
            fl = pf.loss(x)
        opt.zero_grad(set_to_none=True)
        (ce + fl).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 250 == 0 or step == a.steps - 1:
            curve.append({'step': step, 'ce_real': ce.item(), 'flow': fl.item(), 'sec': round(time.time() - t0, 1)})
            print(json.dumps(curve[-1]), flush=True)
    real.eval()
    pf.eval()

    direct = {}
    for n, layers in (('sv_d_L1', 1), ('sv_d_L2', 2), ('sv_d_L8', 8)):
        m = sd.Direct(V, a.width, layers, a.T).to(dev)
        m.load_state_dict(torch.load(f'{a.ckpt_dir}/{n}.pt', map_location=dev))
        direct[n] = m.eval()
    evaluator = direct['sv_d_L8']
    K, S, P = a.K, a.T // a.K, a.prefix
    G = a.gen_spans * K
    W = min(a.eval_windows, len(val) // a.T)
    xw = val[: W * a.T].view(W, a.T)
    acc = {}

    def add(k, v):
        acc.setdefault(k, []).append(torch.as_tensor(v, dtype=torch.float32).reshape(-1).cpu())

    with torch.no_grad():
        for i in range(0, W, 64):
            x = xw[i : i + 64].to(dev).long()
            B = x.shape[0]
            add('gold/nll', nll(evaluator, x, P, P + G))
            add('gold/distinct', distinct(x[:, P : P + G]))
            for n, m in direct.items():
                for temp in (1.0, 0.7):
                    gen = x.clone()
                    for pos in range(P, P + G):
                        with amp():
                            lg = m.logits(gen)[:, pos].float() / temp
                        gen[:, pos] = torch.multinomial(torch.softmax(lg, -1), 1)[:, 0]
                    add(f'{n}@t{temp}/nll', nll(evaluator, gen, P, P + G))
                    add(f'{n}@t{temp}/distinct', distinct(gen[:, P : P + G]))
            for label, steps in (('flow', a.flow_steps), ('flow8', 8), ('oracle', 0)):
                gen = x.clone()
                cc, co = [], []
                for s in range(P // K, P // K + a.gen_spans):
                    xs = gen.view(B, S, K)
                    pc, po = real.targets(xs)
                    if steps:
                        with amp():
                            h = pf.context(xs)[:, s].float()
                            zs = pf.sample(h, steps)
                        pc, po = pc.clone(), po.clone()
                        if a.code == 'c':
                            pc[:, s] = zs
                        else:
                            pc[:, s], po[:, s] = zs[:, : pf.dz // 2], zs[:, pf.dz // 2 :]
                        tz = pf.code(x.view(B, S, K))[:, s]
                        add(f'{label}/cos_to_gold_code', F.cosine_similarity(zs, tz, dim=-1))
                    for k in range(K):
                        with amp():
                            lg = real.logits(gen, xs_emitted=gen.view(B, S, K), plan=(pc, po, None, None))[0][
                                :, s * K + k
                            ]
                        gen[:, s * K + k] = lg.float().argmax(-1)
                    if steps:
                        tc, to = real.targets(gen.view(B, S, K))
                        cc.append(F.cosine_similarity(pc[:, s], tc[:, s], dim=-1))
                        co.append(F.cosine_similarity(po[:, s], to[:, s], dim=-1))
                add(f'{label}/nll', nll(evaluator, gen, P, P + G))
                add(f'{label}/distinct', distinct(gen[:, P : P + G]))
                add(f'{label}/match_gold', (gen[:, P : P + G] == x[:, P : P + G]).float().mean(1))
                if steps:
                    add(f'{label}/recode_cos_c', torch.stack(cc, 1).mean(1))
                    add(f'{label}/recode_cos_o', torch.stack(co, 1).mean(1))
    res = {
        k: sd.boot(torch.cat(v).numpy()) if len(torch.cat(v)) > 8 else [float(torch.cat(v).mean())]
        for k, v in acc.items()
    }
    os.makedirs(a.out, exist_ok=True)
    with open(f'{a.out}/{a.name}.json', 'w') as f:
        json.dump({'args': vars(a), 'eval': res, 'curve': curve, 'train_sec': curve[-1]['sec']}, f)
    for k in sorted(res):
        print(k, [round(v, 3) for v in res[k]], flush=True)


if __name__ == '__main__':
    main()
