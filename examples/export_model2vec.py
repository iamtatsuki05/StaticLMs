# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "staticlm[model2vec] @ git+https://github.com/iamtatsuki05/staticlm",
# ]
# ///
"""Export the token rows of a saved staticlm model as a model2vec model, and embed a few sentences with model2vec.

`to_static_model` computes, for each token, the vector it feeds the Transformer: one row per token, without the
Transformer. model2vec embeds a text as the mean of its tokens' rows, with numpy and no torch model. The model
directory can be any saved staticlm model: a causal or masked language model, or the encoder saved by
examples/train_masked_lm.py.

    uv run examples/export_model2vec.py outputs/masked_lm
    uv run examples/export_model2vec.py outputs/causal_lm --output_dir outputs/causal_lm_model2vec
"""

import argparse

from model2vec import StaticModel
from transformers import AutoModel, AutoTokenizer

import staticlm  # noqa: F401  # registers the staticlm models with transformers' Auto classes

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('model', help='directory or Hub id of a saved staticlm model, with its tokenizer')
parser.add_argument('--output_dir', default='outputs/model2vec')
args = parser.parse_args()

# AutoModel reads the model's body, StaticLMModel, which holds the input embedding.
model = AutoModel.from_pretrained(args.model)
tokenizer = AutoTokenizer.from_pretrained(args.model)
# The model2vec model's own config.json, so a directory of its own, not the model's.
model.to_static_model(tokenizer).save_pretrained(args.output_dir)

static_model = StaticModel.from_pretrained(args.output_dir)
embeddings = static_model.encode(['The cat sat on the mat.', 'A dog ran in the park.'])
print(f'saved the model2vec model to {args.output_dir}; it embeds 2 sentences as {embeddings.shape}')
