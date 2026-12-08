"""Write the token subsets of the partly learned inputs (`staticlms_research.input_variants`) to a JSON file.

- `row_lt_0.5`, `row_lt_0.9`: the tokens whose static row, scaled as the model reads it (median row length 1), is
  shorter than 0.5 or 0.9.
- `top_1000`: the 1,000 most frequent tokens of the training file, tokenized as training does (with [CLS] and [SEP]
  around every document); ties go to the smaller id.

Usage:
    PYTHONPATH=src:research python research/tools/input_subsets.py --static_model minishlab/potion-base-8M \
        --revision <commit> --train_file <000_00000.parquet> --output research/staticlms_research/input_subsets.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from staticlms.static_table import load_static_table

ROW_THRESHOLDS = (0.5, 0.9)
TOP = 1000
BATCH = 10_000


def token_counts(train_file: str, tokenizer: PreTrainedTokenizerBase, vocab_size: int) -> np.ndarray:
    """How often each token id occurs in the `text` column of `train_file`."""
    counts = np.zeros(vocab_size, dtype=np.int64)
    for batch in pq.ParquetFile(train_file).iter_batches(columns=['text'], batch_size=BATCH):
        texts = [text for text in batch.column('text').to_pylist() if text.strip()]  # as staticlms.data drops them
        ids = tokenizer(texts, add_special_tokens=True)['input_ids']
        counts += np.bincount(np.concatenate(ids), minlength=vocab_size)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--static_model', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--train_file', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    table = load_static_table(args.static_model, args.revision)
    lengths = table.norm(dim=1).numpy()
    tokenizer = AutoTokenizer.from_pretrained(args.static_model, revision=args.revision)
    counts = token_counts(args.train_file, tokenizer, len(lengths))
    order = np.lexsort((np.arange(len(counts)), -counts))
    subsets = {f'row_lt_{t}': np.flatnonzero(lengths < t).tolist() for t in ROW_THRESHOLDS}
    subsets[f'top_{TOP}'] = sorted(order[:TOP].tolist())
    record = {
        'static_model': args.static_model,
        'revision': args.revision,
        'vocab_size': len(lengths),
        # The file name only: the path is the machine's.
        'train_file': Path(args.train_file).name,
        'train_tokens': int(counts.sum()),
        'subsets': subsets,
    }
    args.output.write_text(json.dumps(record) + '\n')
    for name, ids in subsets.items():
        print(f'{name}: {len(ids)} tokens, {counts[ids].sum() / counts.sum():.1%} of the training tokens')


if __name__ == '__main__':
    main()
