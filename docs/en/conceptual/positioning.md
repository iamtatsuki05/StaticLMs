# staticlm, model2vec and sentence-transformers

A [model2vec](https://github.com/MinishLab/model2vec) model such as `minishlab/potion-base-8M` is a static embedding table: one fixed vector per token id. model2vec, sentence-transformers and staticlm all read that table. They differ in what they compute from it.

| | model2vec `StaticModel` | sentence-transformers `StaticEmbedding` | staticlm |
|---|---|---|---|
| What it computes | The mean of the rows of a text's tokens, scaled to length 1 when the model sets `normalize` | The same mean, as a module of a `SentenceTransformer` | A Transformer that reads the rows as its input embedding (`input_embedding`), and an output layer that can score the next token against the rows (`output_embedding`) |
| What you get | One vector per text | One vector per text | `StaticLMForCausalLM`: next-token scores and generated text. `StaticLMForMaskedLM`: a masked language model whose body, `StaticLMModel`, encodes a text into one vector per token |
| A Transformer at inference | No | No | Yes |

So model2vec and `StaticEmbedding` are the table used as sentence embeddings, and staticlm is a language model built around the table. staticlm gives a sentence vector in two ways: the body of a masked language model, pooled by sentence-transformers, or the token rows of any staticlm model exported back to model2vec, averaged like a model2vec table.

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="staticlm in the middle. It loads its static table from model2vec (load_static_table) and can export the token rows back as a model2vec model (to_static_model). sentence-transformers loads the body of a masked language model (StaticLMModel) as a sentence encoder. Everything builds on Transformers: PreTrainedModel, AutoModel, Trainer, and the GPT-2 and BERT bodies." src="../../_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>

## From model2vec to staticlm, and back

`from_model2vec` builds a staticlm model on a model2vec model's table. `to_static_model` goes the other way: it writes, for each token, the vector the token contributes to the Transformer's input as a model2vec model, which model2vec and sentence-transformers' `StaticEmbedding` read.

```python
import staticlm  # registers static_lm with transformers' Auto classes
from model2vec import StaticModel
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, pipeline

from staticlm import StaticLMForCausalLM

name = 'minishlab/potion-base-8M'
tokenizer = AutoTokenizer.from_pretrained(name)
model = StaticLMForCausalLM.from_model2vec(name, input_embedding='static', output_embedding='static')
model.save_pretrained('my_lm')
tokenizer.save_pretrained('my_lm')  # from_model2vec does not save the tokenizer
generator = pipeline('text-generation', model='my_lm')  # untrained, so the text is noise until you train it
print(generator('the cat sat on', max_new_tokens=8)[0]['generated_text'])

model.to_static_model(tokenizer).save_pretrained('my_lm_rows')
rows = StaticModel.from_pretrained('my_lm_rows').encode(['the cat sat on the mat'])  # (1, 256)
same = SentenceTransformer('my_lm_rows').encode(['the cat sat on the mat'])  # the same mean, through StaticEmbedding
```

The exported rows are the input side alone, with no Transformer and no output layer. For `input_embedding='static'` a row is the trained projection of the table row, not the table row itself (see [Training and evaluation](../guides/training.md#export-the-token-rows-to-model2vec)).

## A masked language model in sentence-transformers

The body of a `StaticLMForMaskedLM` is a sentence-transformers `Transformer` module; mean pooling turns its token vectors into one vector per text:

```python
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

from staticlm import StaticLMForMaskedLM

bert = {
    'model_type': 'bert',
    'hidden_size': 256,
    'num_hidden_layers': 1,
    'num_attention_heads': 4,
    'intermediate_size': 1024,
    'vocab_size': 1,  # staticlm removes BERT's token table
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
}
masked = StaticLMForMaskedLM.from_model2vec(name, input_embedding='static', text_config=bert)
masked.save_pretrained('my_mlm')
tokenizer.save_pretrained('my_mlm')

body = Transformer('my_mlm', max_seq_length=512)  # BERT's max_position_embeddings
encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')])
encoder.save_pretrained('my_encoder')
embeddings = SentenceTransformer('my_encoder').encode(['the cat sat on the mat', 'a dog barked'])  # (2, 256)
```

Train the masked language model before you use its body ([Training and evaluation](../guides/training.md#masked-language-model)); [examples/train_masked_lm.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/train_masked_lm.py) trains one and saves its encoder this way.

## What you have to do

- **Import staticlm first.** transformers and sentence-transformers know `model_type: static_lm` only after `import staticlm`. Without it, loading a saved staticlm model fails with transformers' `ValueError` about the unknown model type. staticlm saves no `auto_map`, so `trust_remote_code` does not help.
- **Save the tokenizer next to the model.** `staticlm train` does. A model you build with `from_model2vec` has no tokenizer in its directory until you save the model2vec model's tokenizer there.
- **Give sentence-transformers the maximum length.** `Transformer` takes it from the tokenizer, which for the potion models allows a million tokens, not from the model's config. A text longer than the Transformer's `max_position_embeddings` then raises `ValueError`. Pass `max_seq_length` once, as above: `save_pretrained` records it as the tokenizer's `model_max_length` in `tokenizer_config.json`, and `SentenceTransformer(directory)` reads it back.
- **Normalize where you need it.** `to_static_model(tokenizer, normalize=True)` writes `normalize` into the model2vec config. model2vec and `SentenceTransformer(directory)` then scale each vector to length 1 (the latter adds a `Normalize` module); `StaticEmbedding.from_model2vec(directory)` alone does not.

## What has and has not been measured

Measured, with the conditions next to each number: generation speed on a CPU with trained weights ([Fast generation on a CPU](../guides/generation.md#choose-a-backend)), and the dev cross-entropy of language models that `staticlm eval` reports ([Architecture](architecture.md#language-model) gives some runs).

Not measured: the quality of the sentence vectors that staticlm gives, from a masked language model's body or from exported rows, on any benchmark, and how they compare with model2vec or `StaticEmbedding`. staticlm trains the masked language model on its masked-token loss only; it has no contrastive training for sentence vectors. The encoder from a masked language model's body also runs a Transformer over every token, so it costs more per text than the mean of table rows; no timing of it is in these docs. To score your own encoder, run [examples/evaluate_embeddings.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/evaluate_embeddings.py), which reports the Spearman correlation on STS-B with sentence-transformers' evaluator.
