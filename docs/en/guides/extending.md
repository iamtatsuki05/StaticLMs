# Extending StaticLM

Each extension point is a registry: write one class or function, add one dict entry, and the name becomes valid in configs. No other file needs a new branch.

## Use another Transformer in the language model

The language model's Transformer is whatever `text_config` describes, so a new one needs no StaticLM code: write its config, with its `model_type` and every dropout rate whose default is not 0, as `text_config`. The model must accept `inputs_embeds`, and for `generate` with a cache also `cache` and `use_cache`. Its type decides whether attention is causal. A bidirectional model (for example `bert` without `is_decoder: true`) belongs in `StaticLMForMaskedLM`. Under `StaticLMForCausalLM` it sees the token each position is scored on: the loss falls toward zero, the result is not a language model, and the model logs a warning if the attention modules declare `is_causal = False`. A Transformer whose class takes `add_pooling_layer` is built without its pooler. A model that transformers does not ship is registered the transformers way, with `AutoConfig.register` and `AutoModel.register`, before the config is read.

A Transformer whose config has no `max_position_embeddings` (Bloom, Mamba, xLSTM, MPT) has no position limit: the forward checks none, and `staticlm train` and `staticlm eval` need `block_size` set, which then takes no upper bound. Checked on a CPU with tiny bodies, `staticlm train` for a few steps and `staticlm eval` work for `bloom`, `mamba`, `xlstm` and `mpt`, and `generate` works for `bloom` and `mpt`. `mamba` and `xlstm` keep a recurrent state in a cache of their own that `generate` does not build, so `generate` refuses them with a `ValueError`; `xlstm` also needs `mode: train`, `return_last_states: true` and a `chunk_size` that divides `block_size`, and no `use_cache` when scoring or training (`staticlm train` and `staticlm eval` set it).

## Add an input embedding to the language model

1. Write an `nn.Module` with `__init__(self, vocab_size, embedding_size, hidden_size)` and `forward(self, input_ids, static_table) -> (B, T, H)`. Its output is the Transformer's `inputs_embeds`. `static_table` is the `(V, D)` static table when the mode reads it, else `None`.
2. Register it under a name, with how it uses the static table (a `TableUse`, see [architecture.md](../conceptual/architecture.md#registries)):

   ```python
   from staticlm import INPUT_EMBEDDINGS, InputSpec, TableUse

   INPUT_EMBEDDINGS['mine'] = InputSpec(TableUse.READ, MyInput)
   ```

   With `TableUse.READ` the model holds the table, saves it and passes it to `forward`. With `TableUse.INIT` the module has a trained `rows_table` parameter of shape `(V, D)`, which the model fills from the table when it is built; it holds no table. With `TableUse.NONE` the model holds no table for the input. The name is now valid in configs. A mode added to StaticLM itself goes into the `INPUT_EMBEDDINGS` literal in `src/staticlm/models/static_lm/modeling_static_lm.py`; the model tests are parametrized over the registries and pick it up.

A process that loads a saved model with the new name needs the same entry. `to_static_model` exports the module's output for each token alone as that token's row (see [training.md](training.md#export-the-token-rows-to-model2vec)).

## Add an output layer to the language model

1. Write an `nn.Module` with `__init__(self, vocab_size, embedding_size, hidden_size, small_size)` and `forward(self, hidden, static_table) -> (B, T, V)`. Under `TableUse.READ`, `static_table` is the output table: the separate one when the config names it, else the input's, and `embedding_size` is its width; otherwise it is `None`. A `cost() -> OutputCost` method is optional: `output_cost()` returns it, raises `NotImplementedError` without it, and `staticlm train` logs the cost, or that the module has none, before training. A parameter that `_init_weights` does not know, such as the learned table of `ProjectedOutput`, is initialized in `StaticLMHeadModel._init_weights`. A variant of the projected output is usually a `functools.partial` of `ProjectedOutput`.
2. Register it under a name, with how it uses the output table and whether it takes `output_small_size`:

   ```python
   from staticlm import OUTPUT_EMBEDDINGS, OutputSpec, TableUse

   OUTPUT_EMBEDDINGS['scaled'] = OutputSpec(TableUse.READ, small=False, build=ScaledOutput)
   ```

   The config then accepts `output_embedding='scaled'`, takes from the entry whether `output_small_size`, `output_static_unit` (`READ` only) and a separate output table (`READ` or `INIT`) apply, and the head models hold, save and pass the table as for the input. A mode added to StaticLM itself goes into the `OUTPUT_EMBEDDINGS` literal in `src/staticlm/models/static_lm/modeling_static_lm.py`.

## Add a head to the language model

`StaticLMModel` is the model without an output layer: the static table, the input embedding and the Transformer. A model for another task reuses it the way `StaticLMForCausalLM` and `StaticLMForMaskedLM` do.

1. In `src/staticlm/models/static_lm/modeling_static_lm.py`, write a `StaticLMPreTrainedModel` subclass named after the task, as transformers does (`StaticLMFor...`).
2. In `__init__`, build `self.model = StaticLMModel(config, static_table)` and the head, then call `self.post_init()`. Keep the attribute name `model`: it is `base_model_prefix`, which lets `from_pretrained` load the body from a checkpoint of another head.
3. In `forward`, read `self.model(input_ids, attention_mask=attention_mask, **kwargs).last_hidden_state` `(B, T, H)`, passing `**kwargs` on so that `StaticLMModel` takes the tokenizer's `token_type_ids`, and compute the loss with transformers' `self.loss_function`. The static table, when the input reads it, is `self.model.static_table`. A head built on `StaticLMHeadModel` gets `lm_head`, `output_table` and the separate output table from `_add_lm_head(config, static_table, output_static_table, hidden_size)`, called after building `self.model` and before `post_init`. Keep `accepts_loss_kwargs = False` unless the loss uses the Trainer's `num_items_in_batch`.
4. Register the class with the matching `AutoModelFor...` class in `src/staticlm/__init__.py`.

A task that needs to see later tokens, as masked language modeling does, needs a bidirectional `text_config` such as `bert`.

## Add a generation backend

`StaticLMGenerator` runs a model on a backend from the `GENERATION_BACKENDS` registry (see [generation.md](generation.md)). A backend is a class with three methods:

- `from_pretrained(model_name_or_path, *, revision=None, token=None, **model_kwargs)`, a classmethod that loads it from a local directory or a Hub repository. `model_kwargs` are those the user passes to `StaticLMGenerator.from_pretrained`; name the ones you take, so that a misspelled one raises `TypeError`.
- `logits(input_ids, position_ids) -> (B, V)`: the float32 scores of the token after the last of `input_ids` `(B, T)`, at positions `position_ids` `(B, T)`, both int64. The backend keeps the keys and values of the tokens it has seen: the first call gets the whole prompt, each later call one token per row.
- `reset()`: forget the tokens seen, before a new batch.

Register it under a name:

```python
from staticlm import GENERATION_BACKENDS

GENERATION_BACKENDS['openvino'] = OpenVINOBackend
```

`StaticLMGenerator.from_pretrained(path, backend='openvino')` then loads it, and the generator picks the tokens from its scores as for the shipped backends. Import the backend's own packages inside `from_pretrained`, so that `import staticlm` does not load them.

## Research models

Conditioning modes, backbones and learning-rate schedules belong to the research models in the repository's `research/` directory; see [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#extending).
