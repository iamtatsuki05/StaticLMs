# StaticLM

The language model (`StaticLMForCausalLM`) is an ordinary causal language model over long blocks of text, whose Transformer is any Hugging Face model (GPT-2 by default) fed through `inputs_embeds`. Its input embedding is either learned (the baseline) or the fixed static table, alone or with a small learned table. The masked language model (`StaticLMForMaskedLM`) puts the same input embedding in front of a bidirectional Transformer such as BERT or ModernBERT; its trained body is a sentence encoder for sentence-transformers, and `StaticLMForSequenceClassification` fine-tunes it on a classification or regression task. Each model is a Hugging Face `PreTrainedModel`: it saves and loads with `save_pretrained` / `from_pretrained`, works with `AutoModelForCausalLM` or, for the masked language model, `AutoModelForMaskedLM` (the body of either also with `AutoModel`, and with a new classifier with `AutoModelForSequenceClassification`), and trains with `transformers.Trainer`.

To build a new model, start from a model2vec model with `from_model2vec`: its embedding matrix becomes the static table, which sets `vocab_size` and `embedding_size`. The other keywords are `StaticLMConfig` fields ([Quickstart](../quickstart.md#python-api)).

```python
from transformers import AutoTokenizer

from staticlm import StaticLMForCausalLM

name = 'minishlab/potion-base-8M'
model = StaticLMForCausalLM.from_model2vec(name, input_embedding='static')
model.save_pretrained('my_model')  # the static table is saved with the weights
AutoTokenizer.from_pretrained(name).save_pretrained('my_model')
```

## StaticLMConfig

```{eval-rst}
.. autoclass:: staticlm.StaticLMConfig
   :members:
   :exclude-members: validate
```

## StaticLMPreTrainedModel

```{eval-rst}
.. autoclass:: staticlm.StaticLMPreTrainedModel
   :members:
   :exclude-members: config_class
```

## StaticLMModel

Inherits from {py:class}`StaticLMPreTrainedModel <staticlm.StaticLMPreTrainedModel>` (see there for {py:meth}`~staticlm.StaticLMPreTrainedModel.from_model2vec` and {py:meth}`~staticlm.StaticLMPreTrainedModel.to_static_model`).

```{eval-rst}
.. autoclass:: staticlm.StaticLMModel
   :members:
   :exclude-members: config_class
```

## StaticLMForCausalLM

Inherits from {py:class}`StaticLMPreTrainedModel <staticlm.StaticLMPreTrainedModel>` (see there for {py:meth}`~staticlm.StaticLMPreTrainedModel.from_model2vec` and {py:meth}`~staticlm.StaticLMPreTrainedModel.to_static_model`) and from transformers' `GenerationMixin`, which gives it `generate`.

```{eval-rst}
.. autoclass:: staticlm.StaticLMForCausalLM
   :members:
   :exclude-members: config_class
```

## StaticLMForMaskedLM

Inherits from {py:class}`StaticLMPreTrainedModel <staticlm.StaticLMPreTrainedModel>` (see there for {py:meth}`~staticlm.StaticLMPreTrainedModel.from_model2vec` and {py:meth}`~staticlm.StaticLMPreTrainedModel.to_static_model`).

```{eval-rst}
.. autoclass:: staticlm.StaticLMForMaskedLM
   :members:
   :exclude-members: config_class
```

## StaticLMForSequenceClassification

Inherits from {py:class}`StaticLMPreTrainedModel <staticlm.StaticLMPreTrainedModel>` (see there for {py:meth}`~staticlm.StaticLMPreTrainedModel.from_model2vec` and {py:meth}`~staticlm.StaticLMPreTrainedModel.to_static_model`).

```{eval-rst}
.. autoclass:: staticlm.StaticLMForSequenceClassification
   :members:
   :exclude-members: config_class
```
