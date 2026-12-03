"""Throwaway: seq2seq with a sum-of-static-rows encoder and a shallow causal decoder.

One run trains one model and writes one JSON (CE, greedy BLEU / chrF, copy baseline, examples).
The decoder mirrors rescan's ReScanDecoder (token + conditioning + offset embedding, pre-LN Transformer),
with padding / EOS, a target-side vocabulary shortlist, and an optional learned map on the sentence vector.
"""

import argparse
import json
import os
import pickle
import time

import numpy as np
import sacrebleu
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from tokenizers import Tokenizer
from torch import nn

MODELS = {
    'para': ('minishlab/potion-base-8M', 'model.safetensors', 'embeddings', 'tokenizer.json'),
    'ende': (
        'sentence-transformers/static-similarity-mrl-multilingual-v1',
        '0_StaticEmbedding/model.safetensors',
        'embedding.weight',
        '0_StaticEmbedding/tokenizer.json',
    ),
}
MAXT = 64


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--task', choices=list(MODELS), required=True)
    p.add_argument(
        '--cond',
        choices=['none', 'raw', 'show', 'res'],
        required=True,
        help='show: raw plus the static row of the previous target token (control for res)',
    )
    p.add_argument('--vec', choices=['src', 'oracle'], default='src', help='oracle: sum of the target sentence rows')
    p.add_argument('--map', action='store_true', help='learned D x D map on the sentence vector (identity init)')
    p.add_argument('--layers', type=int, default=1)
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--bs', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--eval_every', type=int, default=500)
    p.add_argument('--max_eval', type=int, default=2000)
    return p.parse_args()


class Layer(nn.Module):
    def __init__(self, d, h=4):
        super().__init__()
        self.h = h
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.norm2(x))


class S2S(nn.Module):
    def __init__(self, a, out_rows):
        super().__init__()
        self.a = a
        V, D = out_rows.shape  # V includes EOS (last row, zero)
        d = a.width
        self.V, self.bos = V, V
        self.register_buffer('rows', out_rows)
        self.tok = nn.Embedding(V + 1, d)
        self.offs = nn.Embedding(MAXT + 1, d)
        self.pos = nn.Embedding(MAXT + 1, d) if a.layers else None
        self.layers = nn.ModuleList(Layer(d) for _ in range(a.layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, V)
        if a.cond != 'none':
            self.proj = nn.Linear(D, d, bias=False)
        if a.cond == 'show':
            self.row_proj = nn.Linear(D, d, bias=False)
        if a.map:
            self.M = nn.Linear(D, D, bias=False)
            nn.init.eye_(self.M.weight)

    def forward(self, z, y):
        """z (B,D) sentence vectors, y (B,T) target ids (compact, EOS-terminated, EOS-padded) -> logits (B,T,V)."""
        B, T = y.shape
        h = self.tok(torch.cat([y.new_full((B, 1), self.bos), y[:, :-1]], 1)) + self.offs.weight[:T]
        if self.a.cond != 'none':
            if self.a.map:
                # fp32 so that the residual below is not taken from a bf16-rounded vector.
                with torch.autocast(z.device.type, enabled=False):
                    z = self.M(z.float())
            if self.a.cond == 'res':
                r = self.rows[y]
                h = h + self.proj(z[:, None] - (r.cumsum(1) - r))
            else:
                h = h + self.proj(z)[:, None]
            if self.a.cond == 'show':
                r = self.rows[y]
                h = h + self.row_proj(torch.cat([torch.zeros_like(r[:, :1]), r[:, :-1]], 1))
        if self.pos is not None:
            h = h + self.pos.weight[:T]
        for layer in self.layers:
            h = layer(h)
        return self.head(self.norm(h))


def wsd(step, total):
    w, d = max(1, int(0.03 * total)), int(0.30 * total)
    if step < w:
        return (step + 1) / w
    if step < total - d:
        return 1.0
    return max(0.0, (total - step) / d)


def batch(tgt, idx, eos, dev):
    ys = [tgt[i] for i in idx]
    T = max(len(y) for y in ys) + 1
    y = torch.full((len(ys), T), eos, dtype=torch.long)
    lab = torch.full((len(ys), T), -100, dtype=torch.long)
    for j, s in enumerate(ys):
        y[j, : len(s)] = torch.as_tensor(s)
        lab[j, : len(s) + 1] = y[j, : len(s) + 1]
    return y.to(dev), lab.to(dev)


@torch.no_grad()
def ce_eval(model, Z, tgt, eos, dev, bs=512):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(tgt), bs):
        idx = list(range(i, min(i + bs, len(tgt))))
        y, lab = batch(tgt, idx, eos, dev)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            lg = model(Z[idx], y)
        tot += F.cross_entropy(
            lg.float().reshape(-1, model.V), lab.reshape(-1), reduction='sum', ignore_index=-100
        ).item()
        n += (lab != -100).sum().item()
    model.train()
    return tot / n


@torch.no_grad()
def greedy(model, Z, eos, dev, bs=500):
    model.eval()
    outs = []
    for i in range(0, len(Z), bs):
        z = Z[i : i + bs]
        B = len(z)
        y = torch.full((B, MAXT), eos, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        for t in range(MAXT):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                nxt = model(z, y[:, : t + 1])[:, t].float().argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
            y[:, t] = nxt
            done |= nxt == eos
            if done.all():
                break
        for row in y.tolist():
            outs.append(row[: row.index(eos)] if eos in row else row)
    model.train()
    return outs


def main():
    a = parse()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    repo, wfile, key, tfile = MODELS[a.task]
    E = torch.from_numpy(load_file(hf_hub_download(repo, wfile))[key].astype(np.float32))
    E = E / E.norm(dim=1).median()
    tok = Tokenizer.from_file(hf_hub_download(repo, tfile))
    with open(f'{a.data}/{a.task}.pkl', 'rb') as f:
        data = pickle.load(f)
    for k in ('dev', 'test'):
        for c in ('src', 'tgt', 'src_text', 'tgt_text'):
            data[k][c] = data[k][c][: a.max_eval]

    # Output shortlist: tokens seen on the target side of train, plus UNK and EOS.
    unk = tok.token_to_id('[UNK]')
    keep = sorted({t for s in data['train']['tgt'] for t in s} | {unk})
    full2c = np.full(E.shape[0], keep.index(unk), dtype=np.int64)
    full2c[keep] = np.arange(len(keep))
    eos = len(keep)
    out_rows = torch.cat([E[keep], torch.zeros(1, E.shape[1])])
    ctgt = {k: [full2c[s].tolist() for s in data[k]['tgt']] for k in data}
    oov = {
        k: float(
            np.mean(
                [t == keep.index(unk) and o != unk for s, so in zip(ctgt[k], data[k]['tgt']) for t, o in zip(s, so)]
            )
        )
        for k in ('dev', 'test')
    }

    Eg = E.to(dev)

    def vecs(k):
        ids = data[k]['tgt' if a.vec == 'oracle' else 'src']
        out = []
        for i in range(0, len(ids), 8192):
            chunk = ids[i : i + 8192]
            flat = torch.as_tensor([t for s in chunk for t in s], device=dev)
            seg = torch.as_tensor([j for j, s in enumerate(chunk) for _ in s], device=dev)
            out.append(torch.zeros(len(chunk), Eg.shape[1], device=dev).index_add_(0, seg, Eg[flat]))
        return torch.cat(out)

    Z = {k: vecs(k) for k in data}
    model = S2S(a, out_rows).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    n_body = n_params - sum(p.numel() for n, p in model.named_parameters() if n.startswith(('tok.', 'head.')))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    N = len(ctgt['train'])
    print(
        json.dumps(
            {
                'name': a.name,
                'params': n_params,
                'params_body': n_body,
                'vocab_out': eos + 1,
                'train_pairs': N,
                'oov': oov,
                'device': str(dev),
            }
        ),
        flush=True,
    )
    perm, pi = torch.randperm(N).tolist(), 0
    curve, t0 = [], time.time()
    for step in range(a.steps):
        for g in opt.param_groups:
            g['lr'] = a.lr * wsd(step, a.steps)
        if pi + a.bs > N:
            perm, pi = torch.randperm(N).tolist(), 0
        idx = perm[pi : pi + a.bs]
        pi += a.bs
        y, lab = batch(ctgt['train'], idx, eos, dev)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            lg = model(Z['train'][idx], y)
        loss = F.cross_entropy(lg.float().reshape(-1, model.V), lab.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            rec = {
                'step': step + 1,
                'train_ce': round(loss.item(), 4),
                'dev_ce': round(ce_eval(model, Z['dev'], ctgt['dev'], eos, dev), 4),
                'sec': round(time.time() - t0, 1),
            }
            curve.append(rec)
            print(json.dumps(rec), flush=True)
    train_sec = time.time() - t0

    res = {
        'dev_ce': ce_eval(model, Z['dev'], ctgt['dev'], eos, dev),
        'test_ce': ce_eval(model, Z['test'], ctgt['test'], eos, dev),
    }
    keep_t = torch.as_tensor(keep)

    def detok(ids):
        return tok.decode(ids, skip_special_tokens=False)

    hyp_c = greedy(model, Z['test'], eos, dev)
    hyp = [detok(keep_t[torch.as_tensor(h, dtype=torch.long)].tolist()) if h else '' for h in hyp_c]
    ref = [detok(s) for s in data['test']['tgt']]
    src = [detok(s) for s in data['test']['src']]
    res['bleu'] = sacrebleu.corpus_bleu(hyp, [ref]).score
    res['chrf'] = sacrebleu.corpus_chrf(hyp, [ref]).score
    res['copy_bleu'] = sacrebleu.corpus_bleu(src, [ref]).score
    res['copy_chrf'] = sacrebleu.corpus_chrf(src, [ref]).score
    res['hyp_len'] = float(np.mean([len(h) for h in hyp_c]))
    res['ref_len'] = float(np.mean([len(s) for s in data['test']['tgt']]))
    best = min(curve, key=lambda r: r['dev_ce'])
    out = {
        'args': vars(a),
        'params': n_params,
        'params_body': n_body,
        'vocab_out': eos + 1,
        'train_pairs': N,
        'oov': oov,
        'train_sec': round(train_sec, 1),
        'best_dev_step': best['step'],
        'best_dev_ce': best['dev_ce'],
        'eval': res,
        'curve': curve,
        'examples': [{'src': s, 'ref': r, 'hyp': h} for s, r, h in zip(src[:10], ref[:10], hyp[:10])],
        'gpu': torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu',
    }
    os.makedirs(a.out, exist_ok=True)
    with open(f'{a.out}/{a.name}.json', 'w') as f:
        json.dump(out, f, ensure_ascii=False)
    print(
        json.dumps({'name': a.name, 'train_sec': out['train_sec'], 'best_dev_step': best['step'], **res}), flush=True
    )


if __name__ == '__main__':
    main()
