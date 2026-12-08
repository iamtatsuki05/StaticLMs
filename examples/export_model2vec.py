# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "staticlms[model2vec] @ git+https://github.com/iamtatsuki05/StaticLMs",
# ]
# ///
"""Export the input token embeddings of a saved StaticLM model to model2vec format and encode sample sentences.

`to_static_model` materializes one input vector per vocabulary token and drops the Transformer backbone.
model2vec then encodes text by averaging token vectors in NumPy without PyTorch. The input path can be any saved
StaticLM causal LM, masked LM, or sentence-transformers encoder from `examples/train_masked_lm.py`.

    uv run examples/export_model2vec.py outputs/masked_lm
    uv run examples/export_model2vec.py outputs/causal_lm --output_dir outputs/causal_lm_model2vec
"""

import argparse

from model2vec import StaticModel
from transformers import AutoModel, AutoTokenizer

import staticlms  # noqa: F401  # registers the staticlms models with transformers' Auto classes

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('model', help='directory or Hub id of a saved StaticLM model, with its tokenizer')
parser.add_argument('--output_dir', default='outputs/model2vec')
args = parser.parse_args()

# AutoModel loads StaticLMModel, which holds the input embedding layer.
model = AutoModel.from_pretrained(args.model)
tokenizer = AutoTokenizer.from_pretrained(args.model)
# Save to a separate directory so model2vec does not overwrite the StaticLM config.json.
model.to_static_model(tokenizer).save_pretrained(args.output_dir)

static_model = StaticModel.from_pretrained(args.output_dir)
embeddings = static_model.encode(['The cat sat on the mat.', 'A dog ran in the park.'])
print(f'saved the model2vec model to {args.output_dir}; it embeds 2 sentences as {embeddings.shape}')
