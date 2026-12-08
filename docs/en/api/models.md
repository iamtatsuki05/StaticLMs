# StaticLM

`StaticLMForCausalLM` is a causal language model over token blocks that pairs a StaticLM input and output layer with any Hugging Face Transformer backbone (`gpt2` by default) via `inputs_embeds`. You can configure its input embedding as a standard learned table (the baseline) or build it on a frozen static embedding table, alone or combined with a narrow trainable table. `StaticLMForMaskedLM` places the same input embedding in front of a bidirectional encoder such as BERT or ModernBERT; its trained `StaticLMModel` body loads into `sentence-transformers` as a sentence encoder, and `StaticLMForSequenceClassification` fine-tunes it on classification or regression tasks.

Every model class inherits from Hugging Face `PreTrainedModel`: it saves and loads with `save_pretrained` and `from_pretrained`, trains with `transformers.Trainer`, and integrates with `AutoModel` (`AutoModelForCausalLM`, `AutoModelForMaskedLM`, `AutoModelForSequenceClassification`, which adds a newly initialized classifier when it loads a trained body, and `AutoModel` for the headless body).

To construct a fresh model from a model2vec checkpoint, call `from_model2vec`. StaticLMs reads the model2vec matrix as the static table to set `vocab_size` and `embedding_size`, and forwards remaining keyword arguments to `StaticLMConfig` (see [Quickstart](../quickstart.md#python-api)).

```python
from transformers import AutoTokenizer

from staticlms import StaticLMForCausalLM

name = 'minishlab/potion-base-8M'
model = StaticLMForCausalLM.from_model2vec(name, input_embedding='static')
model.save_pretrained('my_model')  # the static table is saved with the weights
AutoTokenizer.from_pretrained(name).save_pretrained('my_model')
```

## StaticLMConfig

```{eval-rst}
.. autoclass:: staticlms.StaticLMConfig
   :members:
   :exclude-members: validate
```

## StaticLMPreTrainedModel

```{eval-rst}
.. autoclass:: staticlms.StaticLMPreTrainedModel
   :members:
   :exclude-members: config_class
```

## StaticLMModel

Headless encoder/decoder body combining the static table, `input_embedding`, and Transformer `text_model`. Inherits {py:meth}`~staticlms.StaticLMPreTrainedModel.from_model2vec` and {py:meth}`~staticlms.StaticLMPreTrainedModel.to_static_model` from {py:class}`StaticLMPreTrainedModel <staticlms.StaticLMPreTrainedModel>`.

```{eval-rst}
.. autoclass:: staticlms.StaticLMModel
   :members:
   :exclude-members: config_class
```

## StaticLMForCausalLM

Causal language model adding `lm_head` on top of `StaticLMModel`. Inherits {py:meth}`~staticlms.StaticLMPreTrainedModel.from_model2vec` and {py:meth}`~staticlms.StaticLMPreTrainedModel.to_static_model` from {py:class}`StaticLMPreTrainedModel <staticlms.StaticLMPreTrainedModel>`, and `generate` from Hugging Face's `GenerationMixin`.

```{eval-rst}
.. autoclass:: staticlms.StaticLMForCausalLM
   :members:
   :exclude-members: config_class
```

## StaticLMForMaskedLM

Masked language model adding `lm_head` on top of `StaticLMModel` for bidirectional encoders. Inherits {py:meth}`~staticlms.StaticLMPreTrainedModel.from_model2vec` and {py:meth}`~staticlms.StaticLMPreTrainedModel.to_static_model` from {py:class}`StaticLMPreTrainedModel <staticlms.StaticLMPreTrainedModel>`.

```{eval-rst}
.. autoclass:: staticlms.StaticLMForMaskedLM
   :members:
   :exclude-members: config_class
```

## StaticLMForSequenceClassification

Sequence classification and regression head on top of `StaticLMModel`. Inherits {py:meth}`~staticlms.StaticLMPreTrainedModel.from_model2vec` and {py:meth}`~staticlms.StaticLMPreTrainedModel.to_static_model` from {py:class}`StaticLMPreTrainedModel <staticlms.StaticLMPreTrainedModel>`.

```{eval-rst}
.. autoclass:: staticlms.StaticLMForSequenceClassification
   :members:
   :exclude-members: config_class
```
