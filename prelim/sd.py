"""Throwaway prototype for a direction-finding experiment (static decoder vs. direct LM).

Not production code. One file on purpose: every run trains one small model and writes one JSON.
"""

import argparse
import collections
import itertools
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--mode', choices=['direct', 'span', 'planner'], required=True)
    p.add_argument('--layers', type=int, default=1, help='direct: depth. span: realizer depth')
    p.add_argument('--plan_layers', type=int, default=4)
    p.add_argument('--K', type=int, default=8)
    p.add_argument('--cond', choices=['z', 'res'], default='res')
    p.add_argument(
        '--plan',
        choices=['joint', 'detach', 'true', 'true_unit', 'free'],
        default='joint',
        help='true_unit: the L2-normalized content sum is given and its scale is estimated',
    )
    p.add_argument('--target', choices=['co', 'c'], default='co', help='content+order sums, or content sum only')
    p.add_argument(
        '--in_table',
        choices=['learned', 'static', 'static_small', 'static_unit', 'small_only'],
        default='learned',
        help='direct only',
    )
    p.add_argument('--table', choices=['p8', 'random'], default='p8')
    p.add_argument('--gamma', type=float, default=0.7)
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--T', type=int, default=512)
    p.add_argument('--bs', type=int, default=64)
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--warmup', type=int, default=300)
    p.add_argument('--lam', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--eval_bs', type=int, default=16)
    p.add_argument('--max_eval_windows', type=int, default=480)
    p.add_argument('--noise', type=float, default=0.0, help='relative noise on a true plan during training')
    p.add_argument('--save', action='store_true')
    p.add_argument(
        '--tok_static', action='store_true', help='span: also feed the static rows of emitted tokens as token input'
    )
    p.add_argument('--arch', choices=['tf', 'gru', 'lstm'], default='tf', help='span: realizer architecture')
    return p.parse_args()


class Attn(nn.Module):
    def __init__(self, d, h=4):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = Attn(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.att(self.n1(x))
        return x + self.ff(self.n2(x))


class Stack(nn.Module):
    """Causal Transformer stack. With zero layers it is only position embedding + LayerNorm."""

    def __init__(self, d, layers, maxlen):
        super().__init__()
        self.pos = nn.Embedding(maxlen, d)
        self.blocks = nn.ModuleList(Block(d) for _ in range(layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        if len(self.blocks):
            x = x + self.pos(torch.arange(x.shape[1], device=x.device))
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


class Rnn(nn.Module):
    """Unidirectional GRU/LSTM realizer with the same interface as Stack (no position embedding)."""

    def __init__(self, kind, d, layers):
        super().__init__()
        self.rnn = getattr(nn, kind.upper())(d, d, num_layers=layers, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        # cuDNN RNNs have no bfloat16 kernels, so this part runs in float32 even under autocast.
        with torch.autocast(x.device.type, enabled=False):
            return self.norm(self.rnn(x.float())[0])


class Direct(nn.Module):
    """Next-token LM. in_table='static' freezes the static embedding rows as the only token input."""

    def __init__(self, V, d, layers, T, E_static=None, small=0):
        super().__init__()
        self.V = V
        self.full = E_static is None and not small
        if self.full:
            self.emb = nn.Embedding(V + 1, d)
        else:
            dE = 0
            if E_static is not None:
                self.register_buffer('E', torch.cat([E_static, torch.zeros(1, E_static.shape[1])]))
                dE = E_static.shape[1]
            self.small = nn.Embedding(V + 1, small) if small else None
            self.proj = nn.Linear(dE + small, d)
            self.bos = nn.Parameter(torch.zeros(d))
        self.stack = Stack(d, layers, T)
        self.out = nn.Linear(d, V)

    def logits(self, x):
        inp = torch.cat([torch.full_like(x[:, :1], self.V), x[:, :-1]], 1)
        if self.full:
            h = self.emb(inp)
        else:
            parts = ([self.E[inp]] if hasattr(self, 'E') else []) + (
                [self.small(inp)] if self.small is not None else []
            )
            h = self.proj(torch.cat(parts, -1))
            h[:, 0] = h[:, 0] + self.bos
        return self.out(self.stack(h))

    def forward(self, x):
        lg = self.logits(x)
        ce = F.cross_entropy(lg.float().reshape(-1, self.V), x.reshape(-1))
        return ce, {'ce': ce.item()}


class Span(nn.Module):
    """Planner predicts the content vector of the next K tokens; realizer emits them with a residual state."""

    def __init__(self, a, V, Ec, Eu):
        super().__init__()
        self.a, self.V, self.K = a, V, a.K
        d, dE, K = a.width, Ec.shape[1], a.K
        self.register_buffer('Ec', Ec)
        self.register_buffer('Eu', Eu)
        self.register_buffer('gk', a.gamma ** torch.arange(K).float())
        self.dz = dE * 2
        self.oracle = a.plan in ('true', 'true_unit')
        if a.plan == 'true_unit':
            self.scale = nn.Sequential(nn.Linear(dE, 256), nn.GELU(), nn.Linear(256, 1))
        if not self.oracle:
            self.small = nn.Embedding(V, 64)
            self.sum_in = nn.Linear(3 * dE + 64 + 4 * 64, d)
            self.bos_span = nn.Parameter(torch.zeros(d))
            self.planner = Stack(d, a.plan_layers, a.T // K)
            self.plan_out = nn.Linear(d, self.dz)
        if a.mode == 'span':
            self.tok = nn.Embedding(V + 1, d)
            if getattr(a, 'tok_static', False):
                self.register_buffer('Ecz', torch.cat([Ec, torch.zeros(1, dE)]))
                self.tok_s = nn.Linear(dE, d, bias=False)
            self.Wc = nn.Linear(dE, d, bias=False)
            self.Wo = nn.Linear(dE, d, bias=False)
            self.offs = nn.Embedding(K, d)
            self.log_s = nn.Parameter(-math.log(a.gamma) * torch.arange(K).float())
            self.real = Stack(d, a.layers, a.T) if a.arch == 'tf' else Rnn(a.arch, d, a.layers)
            self.out = nn.Linear(d, V)

    def targets(self, xs):
        """xs: (B,S,K) token ids -> content sum c and order-weighted sum o, each (B,S,dE)."""
        c = self.Ec[xs].sum(2)
        o = (self.Eu[xs] * self.gk[None, None, :, None]).sum(2)
        return c, o

    def plan(self, xs):
        """Predict z for every span from the spans before it. Returns (B,S,2*dE)."""
        B, S, _ = xs.shape
        c, o = self.targets(xs)
        back = (self.Eu[xs] * self.gk.flip(0)[None, None, :, None]).sum(2)
        sm = self.small(xs)
        u = self.sum_in(torch.cat([c, o, back, sm.sum(2), sm[:, :, -4:].reshape(B, S, -1)], -1))
        inp = torch.cat([self.bos_span.expand(B, 1, -1), u[:, :-1]], 1)
        return self.plan_out(self.planner(inp))

    def cond(self, xs, pc, po):
        """Conditioning vector for every target position, (B,S*K,d). xs holds the tokens already emitted."""
        B, S, K = xs.shape
        a = self.a
        if a.cond == 'res':
            ec = self.Ec[xs]
            eo = self.Eu[xs] * self.gk[None, None, :, None]
            rc = pc[:, :, None] - (ec.cumsum(2) - ec)
            ro = (po[:, :, None] - (eo.cumsum(2) - eo)) * self.log_s.clamp(max=3.5).exp()[None, None, :, None]
        else:
            rc = pc[:, :, None].expand(B, S, K, -1)
            ro = po[:, :, None].expand(B, S, K, -1)
        v = self.Wc(rc) + self.offs.weight[None, None]
        if a.target == 'co':
            v = v + self.Wo(ro)
        return v.reshape(B, S * K, -1)

    def plan_vectors(self, xs):
        """Returns (pc, po, zhat, ztrue) according to the plan source."""
        c, o = self.targets(xs)
        zt = torch.cat([c, o], -1)
        self.aux = None
        if self.a.plan == 'true_unit':
            ls = self.scale(F.normalize(c, dim=-1)).squeeze(-1)
            self.aux = ((ls.float() - c.norm(dim=-1).clamp_min(1e-6).log()) ** 2).mean()
            return F.normalize(c, dim=-1) * ls.exp()[..., None], o, None, zt
        if self.a.plan == 'true':
            if self.training and self.a.noise > 0:
                c, o = (
                    v + F.normalize(torch.randn_like(v), dim=-1) * v.norm(dim=-1, keepdim=True) * self.a.noise
                    for v in (c, o)
                )
            return c, o, None, zt
        zh = self.plan(xs)
        zu = zh.detach() if self.a.plan == 'detach' else zh
        dE = c.shape[-1]
        return zu[..., :dE], zu[..., dE:], zh, zt

    def logits(self, x, xs_emitted=None, plan=None):
        B, T = x.shape
        xs = x.view(B, T // self.K, self.K)
        pc, po, zh, zt = plan if plan is not None else self.plan_vectors(xs)
        inp = torch.cat([torch.full_like(x[:, :1], self.V), x[:, :-1]], 1)
        h = self.tok(inp) + self.cond(xs if xs_emitted is None else xs_emitted, pc, po)
        if hasattr(self, 'tok_s'):
            h = h + self.tok_s(self.Ecz[inp])
        return self.out(self.real(h)), zh, zt

    def reg(self, zh, zt):
        dE = zt.shape[-1] // 2
        lc = ((zh[..., :dE] - zt[..., :dE]) ** 2).sum(-1).mean()
        lo = ((zh[..., dE:] - zt[..., dE:]) ** 2).sum(-1).mean()
        return lc + (lo if self.a.target == 'co' else 0.0), lc, lo

    def forward(self, x):
        a = self.a
        if a.mode == 'planner':
            xs = x.view(x.shape[0], -1, self.K)
            zh = self.plan(xs)
            zt = torch.cat(self.targets(xs), -1)
            r, lc, lo = self.reg(zh.float(), zt.float())
            return r, {'reg_c': lc.item(), 'reg_o': lo.item()}
        lg, zh, zt = self.logits(x)
        ce = F.cross_entropy(lg.float().reshape(-1, self.V), x.reshape(-1))
        loss, info = ce, {'ce': ce.item()}
        if self.aux is not None:
            loss = ce + self.aux
            info['scale_mse'] = self.aux.item()
        if a.plan in ('joint', 'detach'):
            r, lc, lo = self.reg(zh.float(), zt.float())
            loss = ce + a.lam * r
            info.update(reg_c=lc.item(), reg_o=lo.item())
        return loss, info


def boot(v, n=1000, seed=0):
    """Mean and 95% interval over evaluation windows (windows are the resampling unit)."""
    v = np.asarray(v, dtype=np.float64)
    r = np.random.default_rng(seed)
    m = v[r.integers(0, len(v), (n, len(v)))].mean(1)
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


@torch.no_grad()
def shortlist_ce(lg, y, in_set, uni, eps_grid, plan_w=None):
    """CE when only `in_set` is scored; mass eps goes to tokens outside it (unigram, or plan-weighted unigram).

    lg (N,V) float, y (N,), in_set (N,V) bool, uni (V,), plan_w (N,V) or None. Returns {eps: per-token CE (N,)}.
    """
    lp_in = torch.log_softmax(lg.masked_fill(~in_set, -1e9), -1).gather(1, y[:, None])[:, 0]
    w = uni[None] if plan_w is None else plan_w
    w_out = torch.where(in_set, torch.zeros((), device=lg.device), w)
    lq = torch.log(w_out.gather(1, y[:, None])[:, 0].clamp_min(1e-30)) - torch.log(w_out.sum(-1).clamp_min(1e-30))
    hit = in_set.gather(1, y[:, None])[:, 0]
    return {e: -torch.where(hit, math.log(1 - e) + lp_in, math.log(e) + lq) for e in eps_grid}, hit


@torch.no_grad()
def evaluate(model, a, val, uni, dev):
    model.eval()
    V, K, T = model.V, a.K, a.T
    W = min(a.max_eval_windows, len(val) // T)
    xw = val[: W * T].view(W, T)
    S = T // K
    order = torch.argsort(uni, descending=True)
    eps_grid = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
    res, per_win = {}, {}

    def add(k, v):
        per_win.setdefault(k, []).append(v.float().cpu())

    test_spans = sorted({max(0, v) for v in (S // 4 - 1, S // 2 - 1, 3 * S // 4 - 1, S - 1)})
    for i in range(0, W, a.eval_bs):
        x = xw[i : i + a.eval_bs].to(dev).long()
        B = x.shape[0]
        xs = x.view(B, S, K)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            if a.mode == 'direct':
                lg, plan = model.logits(x), None
            elif a.mode == 'span':
                plan = model.plan_vectors(xs)
                lg = model.logits(x, plan=plan)[0]
            else:
                lg, plan = None, (None, None, model.plan(xs), torch.cat(model.targets(xs), -1))
        if lg is not None:
            lg = lg.float()
            ce = F.cross_entropy(lg.reshape(-1, V), x.reshape(-1), reduction='none').view(B, T)
            add('ce', ce.mean(1))
            if a.mode == 'span' and a.plan == 'true':
                for rho in (0.2, 0.5):
                    pn = (
                        tuple(
                            v + F.normalize(torch.randn_like(v), dim=-1) * v.norm(dim=-1, keepdim=True) * rho
                            for v in plan[:2]
                        )
                        + plan[2:]
                    )
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                        ln = model.logits(x, plan=pn)[0].float()
                    add(
                        f'ce_noise{rho}',
                        F.cross_entropy(ln.reshape(-1, V), x.reshape(-1), reduction='none').view(B, T).mean(1),
                    )
            for k in range(K):
                add(f'ce_k{k}', ce.view(B, S, K)[:, :, k].mean(1))
        # plan quality and shortlist coverage
        if a.mode != 'direct' and a.plan != 'free':
            _, _, zh, zt = plan
            dE = zt.shape[-1] // 2
            if zh is not None:
                zh = zh.float()
                add('cos_c', F.cosine_similarity(zh[..., :dE], zt[..., :dE], dim=-1).mean(1))
                if a.target == 'co':
                    add('cos_o', F.cosine_similarity(zh[..., dE:], zt[..., dE:], dim=-1).mean(1))
                    add('first_tok_acc', ((zh[..., dE:] @ model.Eu.T).argmax(-1) == xs[:, :, 0]).float().mean(1))
                chat = zh[..., :dE]
            else:
                chat = zt[..., :dE]
            score = F.normalize(chat, dim=-1) @ F.normalize(model.Ec, dim=-1).T
            for N, Fq in ((64, 1024), (256, 1024), (512, 1024)):
                ins = torch.zeros(B, S, V, dtype=torch.bool, device=dev)
                ins.scatter_(2, score.topk(N, -1).indices, True)
                ins[:, :, order[:Fq]] = True
                add(f'cov_N{N}_F{Fq}', ins.gather(2, xs).float().mean((1, 2)))
                if lg is not None and N == 256:
                    insf = ins[:, :, None].expand(B, S, K, V).reshape(-1, V)
                    for nm, pw in (
                        ('uni', None),
                        (
                            'plan',
                            (uni[None, None] * torch.exp(10.0 * score))[:, :, None].expand(B, S, K, V).reshape(-1, V),
                        ),
                    ):
                        d, _ = shortlist_ce(lg.reshape(-1, V), x.reshape(-1), insf, uni, eps_grid, pw)
                        for e, v in d.items():
                            add(f'slce_{nm}_e{e}', v.view(B, T).mean(1))
            fset = torch.zeros(V, dtype=torch.bool, device=dev)
            fset[order[:1024]] = True
            add('cov_F1024_only', fset[xs].float().mean((1, 2)))
        if a.mode == 'direct':
            for Fq in (2048, 8192):
                ins = torch.zeros(V, dtype=torch.bool, device=dev)
                ins[order[:Fq]] = True
                d, hit = shortlist_ce(lg.reshape(-1, V), x.reshape(-1), ins[None].expand(B * T, V), uni, eps_grid)
                add(f'cov_F{Fq}', hit.view(B, T).float().mean(1))
                for e, v in d.items():
                    add(f'slce_F{Fq}_e{e}', v.view(B, T).mean(1))
        # greedy rollout of one span from gold history: how many leading tokens match the real continuation
        if lg is not None:
            acc = torch.zeros(B, device=dev)
            for s in test_spans:
                gen = x.clone()
                alive = torch.ones(B, dtype=torch.bool, device=dev)
                n_ok = torch.zeros(B, device=dev)
                for k in range(K):
                    pos = s * K + k
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                        if a.mode == 'direct':
                            l2 = model.logits(gen)
                        else:
                            l2 = model.logits(gen, xs_emitted=gen.view(B, S, K), plan=plan)[0]
                    nxt = l2[:, pos].float().argmax(-1)
                    alive &= nxt == x[:, pos]
                    n_ok += alive.float()
                    gen[:, pos] = nxt
                acc += n_ok
                g, y = gen[:, s * K : (s + 1) * K].tolist(), x[:, s * K : (s + 1) * K].tolist()
                bag, big = [], []
                for gi, yi in zip(g, y):
                    cg, cy = collections.Counter(gi), collections.Counter(yi)
                    bag.append(sum((cg & cy).values()) / K)
                    by = collections.Counter(itertools.pairwise(yi))
                    big.append(sum((collections.Counter(itertools.pairwise(gi)) & by).values()) / (K - 1))
                add('gen_bag_overlap', torch.tensor(bag))
                add('gen_bigram_overlap', torch.tensor(big))
                add('gen_pos_match', (gen[:, s * K : (s + 1) * K] == x[:, s * K : (s + 1) * K]).float().mean(1))
            add('accept_len', acc / len(test_spans))
    for k, v in per_win.items():
        res[k] = boot(torch.cat(v).numpy())
    for fam in sorted({k.rsplit('_e', 1)[0] for k in res if k.startswith('slce_')}):
        best = min((k for k in res if k.startswith(fam + '_e')), key=lambda k: res[k][0])
        res[fam + '_best'] = {
            'eps': float(best.rsplit('_e', 1)[1]),
            'ce': res[best],
            'loss_vs_full': res[best][0] - res['ce'][0],
        }
    model.train()
    return res


def main():
    a = parse()
    assert a.T % a.K == 0
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train = torch.from_numpy(np.fromfile(f'{a.data}/train.bin', dtype=np.uint16).astype(np.int32)).to(dev)
    val = torch.from_numpy(np.fromfile(f'{a.data}/valid.bin', dtype=np.uint16).astype(np.int32))
    uni = torch.from_numpy(np.load(f'{a.data}/unigram.npy')).float().to(dev)
    uni = (uni + 1) / (uni + 1).sum()
    E = torch.from_numpy(np.load(f'{a.data}/table.npy')).float()
    V = E.shape[0]
    if a.table == 'random':
        g = torch.Generator().manual_seed(12345)
        E = torch.randn(E.shape, generator=g)
    Ec = E / E.norm(dim=1).median()
    Eu = F.normalize(E, dim=1)
    if a.mode == 'direct':
        model = Direct(
            V,
            a.width,
            a.layers,
            a.T,
            {'learned': None, 'small_only': None, 'static_unit': Eu}.get(a.in_table, Ec),
            64 if a.in_table in ('static_small', 'small_only') else 0,
        )
    else:
        model = Span(a, V, Ec, Eu)
    model.to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))
    ar = torch.arange(a.T, device=dev)
    curve, t0 = [], time.time()
    print(json.dumps({'name': a.name, 'params': n_params, 'device': str(dev), 'train_tokens': len(train)}), flush=True)
    for step in range(a.steps):
        for g in opt.param_groups:
            g['lr'] = a.lr * sched(step)
        ix = torch.randint(0, len(train) - a.T, (a.bs,), device=dev)
        x = train[ix[:, None] + ar[None]].long()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            loss, info = model(x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 250 == 0 or step == a.steps - 1:
            info.update(step=step, sec=round(time.time() - t0, 1))
            curve.append(info)
            print(json.dumps(info), flush=True)
    train_sec = time.time() - t0
    res = evaluate(model, a, val, uni, dev)
    out = {
        'args': vars(a),
        'params': n_params,
        'train_sec': round(train_sec, 1),
        'tokens_seen': a.steps * a.bs * a.T,
        'eval': res,
        'curve': curve,
        'gpu': torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu',
    }
    os.makedirs(a.out, exist_ok=True)
    if a.save:
        torch.save(model.state_dict(), f'{a.out}/{a.name}.pt')
    with open(f'{a.out}/{a.name}.json', 'w') as f:
        json.dump(out, f)
    print(
        json.dumps(
            {
                'name': a.name,
                'train_sec': out['train_sec'],
                **{
                    k: v
                    for k, v in res.items()
                    if k
                    in (
                        'ce',
                        'accept_len',
                        'cos_c',
                        'cos_o',
                        'first_tok_acc',
                        'cov_N256_F1024',
                        'ce_noise0.2',
                        'ce_noise0.5',
                        'gen_bag_overlap',
                        'gen_bigram_overlap',
                        'gen_pos_match',
                    )
                },
            }
        ),
        flush=True,
    )


if __name__ == '__main__':
    main()
