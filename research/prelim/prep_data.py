"""Throwaway: tokenize WikiText-103 with the potion-base-8M tokenizer and dump the static table.

Writes train.bin / valid.bin / test.bin (uint16 token ids), table.npy (V x 256), unigram.npy (train counts).
"""

import sys

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from tokenizers import Tokenizer

out = sys.argv[1]
P8 = 'minishlab/potion-base-8M'
E = load_file(hf_hub_download(P8, 'model.safetensors'))['embeddings'].astype(np.float32)
tok = Tokenizer.from_file(hf_hub_download(P8, 'tokenizer.json'))
tok.no_padding()
tok.no_truncation()
assert E.shape[0] == tok.get_vocab_size() < 65535, (E.shape, tok.get_vocab_size())
np.save(f'{out}/table.npy', E)

files = {
    'train': ['train-00000-of-00002.parquet', 'train-00001-of-00002.parquet'],
    'valid': ['validation-00000-of-00001.parquet'],
    'test': ['test-00000-of-00001.parquet'],
}
for split, names in files.items():
    ids = []
    for n in names:
        path = hf_hub_download('Salesforce/wikitext', f'wikitext-103-raw-v1/{n}', repo_type='dataset')
        lines = [t for t in pq.read_table(path).column('text').to_pylist() if t.strip()]
        for i in range(0, len(lines), 20000):
            for e in tok.encode_batch(lines[i : i + 20000], add_special_tokens=False):
                ids.append(np.asarray(e.ids, dtype=np.uint16))
    arr = np.concatenate(ids)
    arr.tofile(f'{out}/{split}.bin')
    print(split, 'tokens', len(arr), flush=True)
    if split == 'train':
        np.save(f'{out}/unigram.npy', np.bincount(arr, minlength=E.shape[0]).astype(np.int64))
