# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "staticlm @ git+https://github.com/iamtatsuki05/staticlm",
#     "sentence-transformers>=6.3.0",
# ]
# ///
"""Score the sentence embeddings of a sentence-transformers model on STS-B, with sentence-transformers' evaluator.

`EmbeddingSimilarityEvaluator` embeds both sentences of each pair, takes their cosine similarity and reports its
Spearman correlation with the human scores of the pairs (higher is better, at most 1). Any sentence-transformers
model works; a staticlm encoder (saved by examples/train_masked_lm.py) needs `import staticlm` before it loads.

    uv run examples/evaluate_embeddings.py outputs/sentence_encoder
    uv run examples/evaluate_embeddings.py outputs/sentence_encoder --split validation
    uv run examples/evaluate_embeddings.py outputs/sentence_encoder --eval_file pairs.jsonl

An `--eval_file` holds `sentence1`, `sentence2` and `score` (0 to 1) in each row, as JSON lines or CSV.
"""

import argparse
from pathlib import Path

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import EmbeddingSimilarityEvaluator

import staticlm  # noqa: F401  # registers the staticlm models with transformers' Auto classes

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('model', help='directory or Hub id of a sentence-transformers model')
parser.add_argument('--dataset_name', default='sentence-transformers/stsb')
parser.add_argument('--split', default='test')
parser.add_argument('--eval_file', help='a JSON lines or CSV file of pairs to score instead of the dataset')
args = parser.parse_args()

if args.eval_file:
    builder = 'csv' if Path(args.eval_file).suffix == '.csv' else 'json'
    pairs = load_dataset(builder, data_files=args.eval_file, split='train')
else:
    pairs = load_dataset(args.dataset_name, split=args.split)

model = SentenceTransformer(args.model)
evaluator = EmbeddingSimilarityEvaluator(
    sentences1=pairs['sentence1'],
    sentences2=pairs['sentence2'],
    scores=pairs['score'],
    name='sts',
    write_csv=False,
)
results = evaluator(model)
print(f'Spearman correlation of the cosine similarity: {results[evaluator.primary_metric]:.4f}')
