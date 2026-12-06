# Extending StaticLM

StaticLM exposes its extension points as dictionary registries (`INPUT_EMBEDDINGS`, `OUTPUT_EMBEDDINGS`, `GENERATION_BACKENDS`) and Hugging Face `AutoModel` dispatch. Write one class or factory function and add one dictionary entry to make a new name valid in configuration files without adding branches elsewhere in the codebase.

## Use another Transformer in the language model

`StaticLMModel` builds whatever Transformer `text_config` describes, so switching to another Hugging Face backbone requires no new StaticLM code. Specify `model_type` and every dropout rate whose default is non-zero inside `text_config`. The backbone must accept `inputs_embeds`, and cached generation (`generate`) also requires `cache` and `use_cache`. If the backbone's `__init__` accepts `add_pooling_layer`, `StaticLMModel` builds it without the pooler. To use a custom backbone outside `transformers`, register it with `AutoConfig.register` and `AutoModel.register` before loading the configuration.

The backbone's architecture determines its attention mask. Use bidirectional encoders (such as `bert` without `is_decoder: true`) in `StaticLMForMaskedLM`. Placing a bidirectional backbone inside `StaticLMForCausalLM` lets each position attend to the target token it predicts, driving training loss toward zero without learning next-token prediction; `StaticLMForCausalLM` logs a warning when attention modules declare `is_causal = False`.

Backbones whose config omits `max_position_embeddings` (Bloom, Mamba, xLSTM, MPT) impose no position limit in `forward`; `staticlm train` and `staticlm eval` then require an explicit `block_size` with no upper bound. On CPU smoke tests with tiny configs, `staticlm train` (a few steps) and `staticlm eval` run with `bloom`, `mamba`, `xlstm`, and `mpt`, while `generate` runs with `bloom` and `mpt`. Because `mamba` and `xlstm` store recurrent state in custom cache objects that `generate` does not construct, `generate` rejects them with `ValueError`. For `xlstm`, set `mode: train`, `return_last_states: true`, and a `chunk_size` that divides `block_size`, and omit `use_cache` during training and evaluation (`staticlm train` and `staticlm eval` handle `use_cache`).

## Add an input embedding to the language model

Implement a custom input embedding when you want to change how token IDs map to the Transformer's `inputs_embeds`.

1. Implement an `nn.Module` with `__init__(self, vocab_size, embedding_size, hidden_size)` and `forward(self, input_ids, static_table) -> (B, T, H)`. Its output becomes `inputs_embeds` for the Transformer. Modes that read the static table receive the `(V, D)` tensor as `static_table`; other modes receive `None`.
2. Register the module in `INPUT_EMBEDDINGS` alongside a `TableUse` value declaring how it uses the static table (see [architecture.md](../conceptual/architecture.md#registries)):

   ```python
   from staticlm import INPUT_EMBEDDINGS, InputSpec, TableUse

   INPUT_EMBEDDINGS['mine'] = InputSpec(TableUse.READ, MyInput)
   ```

   - `TableUse.READ`: the model stores the static table in the checkpoint and passes it to `forward`.
   - `TableUse.INIT`: the module defines a trainable `rows_table` parameter of shape `(V, D)`, which the model initializes from the static table at construction without keeping a separate frozen table.
   - `TableUse.NONE`: the model stores no static table for the input layer.

   Registering the entry makes `input_embedding='mine'` valid in configs. Any process that loads a checkpoint saved with `'mine'` must register the same entry first. To add a built-in mode to StaticLM itself, add the entry to `INPUT_EMBEDDINGS` in `src/staticlm/models/static_lm/modeling_static_lm.py`; the model tests parametrize over the registry and pick up new entries. `to_static_model` exports each token's isolated module output as its row in a model2vec model (see [training.md](training.md#export-the-token-rows-to-model2vec)).

## Add an output layer to the language model

Add a custom output layer when you want to change how hidden states `(B, T, H)` produce vocabulary logits `(B, T, V)`.

1. Implement an `nn.Module` with `__init__(self, vocab_size, embedding_size, hidden_size, small_size)` and `forward(self, hidden, static_table) -> (B, T, V)`. Under `TableUse.READ`, `static_table` is the dedicated output table when configured, or the input static table otherwise, and `embedding_size` is its width; under other `TableUse` modes, `static_table` is `None`. You may also implement `cost() -> OutputCost`: `model.output_cost()` returns that value (or raises `NotImplementedError` if omitted), and `staticlm train` logs the cost or its absence before training starts. Initialize any custom parameters that Hugging Face's `_init_weights` does not cover (such as the trainable table in `ProjectedOutput`) inside `StaticLMHeadModel._init_weights`. You can define variants of `ProjectedOutput` with `functools.partial`.
2. Register the module in `OUTPUT_EMBEDDINGS` with its `TableUse` mode and whether it accepts `output_small_size`:

   ```python
   from staticlm import OUTPUT_EMBEDDINGS, OutputSpec, TableUse

   OUTPUT_EMBEDDINGS['scaled'] = OutputSpec(TableUse.READ, small=False, build=ScaledOutput)
   ```

   `StaticLMConfig` then accepts `output_embedding='scaled'` and derives from the `OutputSpec` whether `output_small_size`, `output_static_unit` (`READ` only), and a separate output static table (`READ` or `INIT`) are valid. Head models store, save, and pass the output table using the same rules as the input table. Built-in modes belong in `OUTPUT_EMBEDDINGS` in `src/staticlm/models/static_lm/modeling_static_lm.py`.

## Add a head to the language model

`StaticLMModel` encapsulates the static table, the input embedding, and the Transformer without an output head. Build a model class for a new task on top of `StaticLMModel`, following `StaticLMForCausalLM` and `StaticLMForMaskedLM`:

1. Subclass `StaticLMPreTrainedModel` in `src/staticlm/models/static_lm/modeling_static_lm.py`, naming the class `StaticLMFor<Task>` to match `transformers` conventions.
2. In `__init__`, assign `self.model = StaticLMModel(config, static_table)`, build your task head, and call `self.post_init()`. Keep the attribute name `model` (`base_model_prefix`) so `from_pretrained` can load the body weights from checkpoints trained with other heads.
3. In `forward`, run `self.model(input_ids, attention_mask=attention_mask, **kwargs).last_hidden_state` to obtain `(B, T, H)` hidden states, forwarding `**kwargs` so `StaticLMModel` receives arguments such as `token_type_ids`, and compute the loss via `self.loss_function`. When the input reads the static table, access it at `self.model.static_table`. If your class inherits from `StaticLMHeadModel`, call `self._add_lm_head(config, static_table, output_static_table, hidden_size)` between creating `self.model` and calling `self.post_init()` to set up `lm_head`, `output_table`, and any separate output static table. Keep `accepts_loss_kwargs = False` unless your loss consumes `num_items_in_batch` from `Trainer`.
4. Register the new class with the corresponding `AutoModelFor...` mapping in `src/staticlm/__init__.py`.

Tasks that attend to future tokens (such as masked language modeling or token classification) require a bidirectional `text_config` such as `bert`.

## Add a generation backend

Add a generation backend to run `StaticLMGenerator` and `staticlm serve` on another inference runtime (see [generation.md](generation.md)). Implement a class with three methods:

- `from_pretrained(model_name_or_path, *, revision=None, token=None, **model_kwargs)`: a `@classmethod` that loads the model from a local directory or Hugging Face Hub repository. List accepted `model_kwargs` as explicit keyword parameters so unknown or misspelled options raise `TypeError`.
- `logits(input_ids, position_ids) -> (B, V)`: returns a float32 NumPy array of next-token logits after the final position of `input_ids` `(B, T)` at `position_ids` `(B, T)` (both int64 NumPy arrays). The backend maintains its own KV or recurrent cache across calls: the first call after `reset()` receives the full prompt, and each subsequent decode step passes one token per row.
- `reset()`: clears cached state before starting a new batch.

Register the class in `GENERATION_BACKENDS`:

```python
from staticlm import GENERATION_BACKENDS

GENERATION_BACKENDS['openvino'] = OpenVINOBackend
```

`StaticLMGenerator.from_pretrained(path, backend='openvino')` then loads your backend and applies the standard greedy or sampling token selection to its logits. Import runtime-specific packages inside `from_pretrained` so `import staticlm` stays fast when those packages are not installed.

## Research models

Conditioning modes, research backbones, and custom learning-rate schedules live in the repository's `research/` package rather than `staticlm`; see [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#extending).
