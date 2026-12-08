# Trainer

`StaticLMTrainer` and `StaticLMTrainingArguments` extend Hugging Face's `Trainer` and `TrainingArguments` with global batch-size arithmetic, Muon and per-component learning-rate multipliers, deterministic checkpoint resumption, and extra throughput and norm metrics (see [Training and evaluation](../guides/training.md) and [Configuration](../guides/configuration.md)). `PackedCausalLMCollator` and `PackedMaskedLMCollator` collate packed rows into right-padded batches with `document_ids`, from which `StaticLMModel` builds per-document position IDs and an attention mask so tokens do not attend across document boundaries.

## StaticLMTrainer

```{eval-rst}
.. autoclass:: staticlms.StaticLMTrainer
   :members:
```

## StaticLMTrainingArguments

```{eval-rst}
.. autoclass:: staticlms.StaticLMTrainingArguments
   :members:
```

## PackedCausalLMCollator

```{eval-rst}
.. autoclass:: staticlms.PackedCausalLMCollator
   :members:
```

## PackedMaskedLMCollator

```{eval-rst}
.. autoclass:: staticlms.PackedMaskedLMCollator
   :members:
```
