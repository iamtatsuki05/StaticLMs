# Trainer

`StaticLMTrainer` and `StaticLMTrainingArguments` extend Hugging Face's `Trainer` and `TrainingArguments` with global batch-size arithmetic, Muon and per-component learning-rate multipliers, deterministic checkpoint resumption, and extra throughput and norm metrics (see [Training and evaluation](../guides/training.md) and [Configuration](../guides/configuration.md)). `PackedCausalLMCollator` and `PackedMaskedLMCollator` assemble document-packed sequences with per-document position IDs and attention boundaries so tokens do not attend across document boundaries.

## StaticLMTrainer

```{eval-rst}
.. autoclass:: staticlm.StaticLMTrainer
   :members:
```

## StaticLMTrainingArguments

```{eval-rst}
.. autoclass:: staticlm.StaticLMTrainingArguments
   :members:
```

## PackedCausalLMCollator

```{eval-rst}
.. autoclass:: staticlm.PackedCausalLMCollator
   :members:
```

## PackedMaskedLMCollator

```{eval-rst}
.. autoclass:: staticlm.PackedMaskedLMCollator
   :members:
```
