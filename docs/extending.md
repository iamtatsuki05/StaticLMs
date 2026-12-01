# Extending staticlm

Each extension point is a registry: write one class or function, add one dict entry, and the name becomes valid in configs. No other file needs a new branch.

## Add a conditioning mode

1. In `src/staticlm/experimental/rescan/conditioning.py`, add a member to `Conditioning`, for example `GATED = 'gated'`.
2. Write an `nn.Module` with `__init__(self, embedding_size, hidden_size)` and `forward(self, sentence_embedding, target_rows) -> (B, T, H)`. Position `t` may only use `target_rows[:, :t]`.
3. Add it to `CONDITIONINGS`.
4. Add a case to `test_logits_do_not_depend_on_later_tokens` (it is parametrized over `Conditioning`, so it picks up the new member automatically) and a test of the vector your module should produce.

`ReScanConfig` and `ReScanArguments` accept the new name as soon as the enum has it.

## Add a backbone

1. In `src/staticlm/models/backbones.py`, add a member to `Backbone`.
2. Write an `nn.Module` whose constructor takes `(hidden_size, num_hidden_layers, num_attention_heads, max_position_embeddings)` and whose `forward` maps `(B, T, H)` to `(B, T, H)` causally.
3. Add it to `BACKBONES`. Use `functools.partial` if one class serves several names, as `RecurrentBackbone` does for `gru` and `lstm`.
4. If it uses module types other than `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.GRU` and `nn.LSTM`, extend `StaticLMPreTrainedModel._init_weights` (`src/staticlm/models/static_lm/modeling_static_lm.py`) so `from_pretrained` can initialize missing weights.
5. To support `activation_checkpointing`, make each repeated layer a `transformers.modeling_layers.GradientCheckpointingLayer` and pass the hidden states to it positionally, as `TransformerLayer` does. A backbone without such layers rejects `activation_checkpointing`.

## Add an input embedding to the language model

1. In `src/staticlm/models/input_embeddings.py`, add a member to `InputEmbedding`.
2. Write an `nn.Module` with `__init__(self, vocab_size, embedding_size, hidden_size)` and `forward(self, input_ids, static_table) -> (B, T, H)`. `input_ids` are the tokens read at each position, with the BOS id `vocab_size` at position 0, so the module must handle that id.
3. Add it to `INPUT_EMBEDDINGS`. The model tests are parametrized over `InputEmbedding` and pick it up.

## Add a head to the language model

`StaticLMModel` is the model without an output layer: the static table, the input embedding and the causal Transformer. A model for another task reuses it the way `StaticLMForCausalLM` does.

1. In `src/staticlm/models/static_lm/modeling_static_lm.py`, write a `StaticLMPreTrainedModel` subclass named after the task, as transformers does (`StaticLMFor...`).
2. In `__init__`, build `self.static_lm = StaticLMModel(config, static_table)` and the head, then call `self.post_init()`. Keep the attribute name `static_lm`: it is `base_model_prefix`, which lets `from_pretrained` load the body from a checkpoint of another head.
3. In `forward`, read `self.static_lm(input_ids).last_hidden_state` `(B, T, H)`. The static table is `self.static_lm.static_table`.
4. Register the class with the matching `AutoModelFor...` class in `src/staticlm/__init__.py`.

The attention of `TransformerBackbone` is causal. A model that needs to see later tokens, such as a masked language model, also needs a backbone without that mask.

## Add a learning-rate schedule

Schedules that `transformers` ships are already available through `lr_scheduler_type`. For a new one:

1. In `src/staticlm/train/schedulers.py`, write `get_<name>_schedule(optimizer, num_warmup_steps, num_training_steps) -> LambdaLR`.
2. Add it to `CUSTOM_SCHEDULERS`.
3. Select it with `custom_lr_scheduler: <name>`. Custom schedules take no `lr_scheduler_kwargs`; register a separate name for each variant.

## Not included

The preliminary experiment explored more than this package implements. These pieces were left out on purpose; add them through the registries above when a study needs them.

- Order-weighted sums as a second target for the decoder (`target co` in `sd.py`): a conditioning mode that takes an extra vector. `SpanLM` has them (`target: content_order`); with `plan: oracle` and `max_position_embeddings` equal to `span_length` it is the prototype's sentence-vector run with `--target co`.
- Sequence-to-sequence decoders and other sentence-vector formats (mean, L2-normalized): a conditioning mode or a preprocessing step that changes how `z` is built.
- Training-time noise on the decoder's sentence vector: `forward` already takes `noise_std`; a training option would pass it. `SpanLM` has it for true span vectors (`plan_noise`).
