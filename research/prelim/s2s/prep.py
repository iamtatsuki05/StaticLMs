"""Throwaway: build the paraphrase (TaPaCo en) and translation (Tatoeba en->de) pair data.

Writes <out>/<task>.pkl with token ids (no special tokens) and the raw texts for train / dev / test.
"""

import collections
import pickle
import random
import sys

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

MAXLEN = 62
TASKS = {
    'para': {'model': 'minishlab/potion-base-8M', 'tok': 'tokenizer.json'},
    'ende': {
        'model': 'sentence-transformers/static-similarity-mrl-multilingual-v1',
        'tok': '0_StaticEmbedding/tokenizer.json',
    },
}


def tokenizer(task):
    t = Tokenizer.from_file(hf_hub_download(TASKS[task]['model'], TASKS[task]['tok']))
    t.no_padding()
    t.no_truncation()
    return t


def encode(tok, pairs):
    """pairs: list of (src_text, tgt_text) -> dict of ids and texts, dropping empty or long ones."""
    s = tok.encode_batch([p[0] for p in pairs], add_special_tokens=False)
    t = tok.encode_batch([p[1] for p in pairs], add_special_tokens=False)
    out = {'src': [], 'tgt': [], 'src_text': [], 'tgt_text': []}
    for (a, b), ea, eb in zip(pairs, s, t):
        if 0 < len(ea.ids) <= MAXLEN and 0 < len(eb.ids) <= MAXLEN:
            out['src'].append(ea.ids)
            out['tgt'].append(eb.ids)
            out['src_text'].append(a)
            out['tgt_text'].append(b)
    return out


def norm(s):
    return ' '.join(s.lower().split())


def para():
    d = pq.read_table(
        hf_hub_download('community-datasets/tapaco', 'en/train-00000-of-00001.parquet', repo_type='dataset')
    ).to_pydict()
    sets = collections.defaultdict(list)
    for sid, text in zip(d['paraphrase_set_id'], d['paraphrase']):
        if norm(text) not in {norm(x) for x in sets[sid]}:
            sets[sid].append(text)
    ids = sorted(k for k, v in sets.items() if len(v) >= 2)
    rng = random.Random(0)
    rng.shuffle(ids)
    held = {'test': ids[:2000], 'dev': ids[2000:4000]}
    held_text = {norm(x) for k in held.values() for sid in k for x in sets[sid]}
    splits = {}
    for name, keys in held.items():
        splits[name] = [tuple(rng.sample(sets[sid], 2)) for sid in keys]
    train = []
    for sid in ids[4000:]:
        v = [x for x in sets[sid] if norm(x) not in held_text]
        pairs = [(a, b) for a in v for b in v if a != b]
        # Large sets would otherwise dominate (a set of n gives n(n-1) ordered pairs).
        train += rng.sample(pairs, min(len(pairs), 12))
    splits['train'] = train
    return splits


def ende():
    def load(split):
        p = hf_hub_download(
            'sentence-transformers/parallel-sentences-tatoeba',
            f'en-de/{split}-00000-of-00001.parquet',
            repo_type='dataset',
        )
        d = pq.read_table(p).to_pydict()
        return list(zip(d['english'], d['non_english']))

    train, dev = load('train'), load('dev')
    rng = random.Random(0)
    rng.shuffle(train)
    test = train[:2000]
    held_en = {norm(a) for a, _ in test + dev}
    held_de = {norm(b) for _, b in test + dev}
    rest = [(a, b) for a, b in train[2000:] if norm(a) not in held_en and norm(b) not in held_de]
    print('ende: dropped from train for overlap with dev/test:', len(train) - 2000 - len(rest), flush=True)
    return {'train': rest, 'dev': dev, 'test': test}


def main():
    out = sys.argv[1]
    for task, build in (('para', para), ('ende', ende)):
        tok = tokenizer(task)
        splits = {k: encode(tok, v) for k, v in build().items()}
        for k, v in splits.items():
            n_tok = sum(len(x) for x in v['tgt'])
            print(
                task,
                k,
                'pairs',
                len(v['tgt']),
                'tgt tokens',
                n_tok,
                'mean len',
                round(n_tok / max(1, len(v['tgt'])), 2),
                flush=True,
            )
        with open(f'{out}/{task}.pkl', 'wb') as f:
            pickle.dump(splits, f)


if __name__ == '__main__':
    main()
