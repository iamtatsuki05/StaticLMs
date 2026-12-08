# StaticLMs, model2vec and sentence-transformers

A [model2vec](https://github.com/MinishLab/model2vec) model such as `minishlab/potion-base-8M` is a static embedding table with one fixed vector per token ID. `model2vec`, `sentence-transformers`, and StaticLMs all read that table, differing in what they compute from it:

- **model2vec `StaticModel`**
  - Computes: the mean of the table rows of a text's tokens, scaled to length 1 when the model sets `normalize`, with no Transformer at inference.
  - Output: one vector per text.
- **sentence-transformers `StaticEmbedding`**
  - Computes: the same token-row mean as a module inside a `SentenceTransformer`, with no Transformer at inference.
  - Output: one vector per text.
- **StaticLMs**
  - Computes: a Transformer that reads table rows through `input_embedding`, plus an output head that can score next-token predictions against the rows through `output_embedding`. Runs the Transformer at inference.
  - Output: next-token scores and generated text from `StaticLMForCausalLM`; masked-token predictions from `StaticLMForMaskedLM`, whose `StaticLMModel` body encodes a text into one contextual vector per token.

Where model2vec and `StaticEmbedding` use the static table itself for sentence embeddings, StaticLMs builds a trainable language model around the table. You can obtain sentence vectors from StaticLMs in two ways: pool the token representations of a trained `StaticLMForMaskedLM` body in sentence-transformers, or export any StaticLM model's input token rows back to model2vec format and average them like a standard model2vec table.

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="StaticLMs between model2vec, sentence-transformers, and Transformers. StaticLMs loads its static table from model2vec (load_static_table) and exports token vectors back as a model2vec model (to_static_model). sentence-transformers loads the trained body of a masked language model (StaticLMModel) as a sentence encoder, and Hugging Face Transformers provides PreTrainedModel, AutoModel, Trainer, and the GPT-2 and BERT bodies." src="../../_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>

The examples below require `model2vec` and `sentence-transformers`, which StaticLMs does not install by default (see [Installation](../installation.md)):

```bash
pip install 'staticlms[model2vec] @ git+https://github.com/iamtatsuki05/StaticLMs.git'
pip install sentence-transformers
```

## From model2vec to StaticLMs, and back

`from_model2vec` builds a StaticLM model on top of a model2vec table. Going in the reverse direction, `to_static_model` exports each token's input vector for the Transformer as a model2vec `StaticModel` that both `model2vec` and sentence-transformers' `StaticEmbedding` can load.

```python
import staticlms  # registers static_lm with transformers' Auto classes
from model2vec import StaticModel
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, pipeline

from staticlms import StaticLMForCausalLM

name = 'minishlab/potion-base-8M'
tokenizer = AutoTokenizer.from_pretrained(name)
model = StaticLMForCausalLM.from_model2vec(name, input_embedding='static')
model.save_pretrained('my_lm')
# from_model2vec does not save the tokenizer.
tokenizer.save_pretrained('my_lm')

generator = pipeline('text-generation', model='my_lm')
# Without add_special_tokens=False the prompt would be [CLS] ... [SEP], and
# [SEP] starts a new document instead of continuing this one. Before training,
# the model outputs random tokens.
generated = generator(
    'the cat sat on',
    max_new_tokens=8,
    add_special_tokens=False,
)
print(generated[0]['generated_text'])

model.to_static_model(tokenizer).save_pretrained('my_lm_rows')
text = ['the cat sat on the mat']
rows = StaticModel.from_pretrained('my_lm_rows').encode(text)  # (1, 256)
# Produces the same mean through StaticEmbedding when the text has no unknown tokens.
same = SentenceTransformer('my_lm_rows').encode(text)
```

`to_static_model` exports the input side only, omitting the Transformer and output head. Under `input_embedding='static'`, each exported row is the learned projection applied to the static row rather than the raw static row itself (see [Training and evaluation](../guides/training.md#export-the-token-rows-to-model2vec)). Note that `model2vec` excludes the unknown token `[UNK]` from the mean whereas `StaticEmbedding` includes its row, so their output vectors differ on texts containing unknown tokens.

## A masked language model in sentence-transformers

You can load the body of `StaticLMForMaskedLM` as a sentence-transformers `Transformer` module and add mean pooling to produce one vector per text:

```python
from sentence_transformers.sentence_transformer.modules import (
    Pooling,
    Transformer,
)

from staticlms import StaticLMForMaskedLM

bert = {
    'model_type': 'bert',
    'hidden_size': 256,
    'num_hidden_layers': 1,
    'num_attention_heads': 4,
    'intermediate_size': 1024,
    'vocab_size': 1,  # staticlms removes BERT's token table
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
}
masked = StaticLMForMaskedLM.from_model2vec(
    name,
    input_embedding='static',
    text_config=bert,
)
masked.save_pretrained('my_mlm')
tokenizer.save_pretrained('my_mlm')

# 512 matches BERT's max_position_embeddings.
body = Transformer('my_mlm', max_seq_length=512)
pooling = Pooling(body.get_embedding_dimension(), 'mean')
SentenceTransformer(modules=[body, pooling]).save_pretrained('my_encoder')
encoder = SentenceTransformer('my_encoder')
embeddings = encoder.encode(['the cat sat on the mat', 'a dog barked'])
```

Train the masked language model before using its body as an encoder ([Training and evaluation](../guides/training.md#masked-language-model)); [examples/train_masked_lm.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/train_masked_lm.py) runs a complete training and export example.

## What a user has to do

- **Import `staticlms` first.** `transformers` and `sentence-transformers` recognize `model_type: static_lm` after `import staticlms` registers it. Without that import, loading a saved StaticLM checkpoint raises a `ValueError` for the unknown model type. Because StaticLMs writes no `auto_map`, passing `trust_remote_code=True` has no effect.
- **Save the tokenizer alongside the model.** `staticlms train` writes the tokenizer into `output_dir`. When building a model in Python with `from_model2vec`, call `tokenizer.save_pretrained` to write the model2vec tokenizer into the same directory.
- **Pass `max_seq_length` to sentence-transformers.** Sentence-transformers' `Transformer` module reads its sequence limit from the tokenizer rather than the model config, and potion tokenizers allow up to 1,000,000 tokens. Without an explicit limit, sentence-transformers skips truncation and texts longer than `max_position_embeddings` raise `ValueError`. Passing `max_seq_length` once (as in the snippet above) writes `model_max_length` into `tokenizer_config.json` on `save_pretrained`, so subsequent `SentenceTransformer(directory)` calls inherit the limit.
- **Enable normalization if needed.** Calling `to_static_model(tokenizer, normalize=True)` sets `normalize` in the exported model2vec config. Both `model2vec` and `SentenceTransformer(directory)` then scale each vector to unit length (the latter appends a `Normalize` module), whereas `StaticEmbedding.from_model2vec(directory)` on its own leaves vectors unnormalized.

## What has and has not been measured

Benchmarked in these docs, with measurement conditions stated alongside each figure: CPU generation latency on trained checkpoints ([Fast generation on a CPU](../guides/generation.md#choose-a-backend)) and validation cross-entropy from `staticlms eval` ([Architecture](architecture.md#language-model)).

Unmeasured: embedding quality on downstream benchmarks for sentence vectors produced either by pooling a `StaticLMForMaskedLM` body or by exporting token rows with `to_static_model`, including comparisons against `model2vec` or `StaticEmbedding`. StaticLMs trains masked language models with masked-token cross-entropy alone and includes no contrastive sentence-embedding objective. Running a `StaticLMForMaskedLM` encoder also executes a Transformer pass over every token, which requires more compute per text than averaging static rows; these docs do not benchmark encoder latency. To evaluate your own trained encoder on STS-B Spearman correlation, run [examples/evaluate_embeddings.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/evaluate_embeddings.py).
