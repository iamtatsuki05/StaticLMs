# Extending staticlm

Each extension point is a registry: write one class or function, add one dict entry, and the name becomes valid in configs. No other file needs a new branch.

## Add a conditioning mode

1. In `src/staticlm/experimental/rescan/conditioning.py`, add a member to `Conditioning`, for example `GATED = 'gated'`.
2. Write an `nn.Module` with `__init__(self, embedding_size, hidden_size)` and `forward(self, sentence_embedding, target_rows) -> (B, T, H)`. Position `t` may only use `target_rows[:, :t]`.
3. Add it to `CONDITIONINGS`.
4. Add a case to `test_logits_do_not_depend_on_later_tokens` (it is parametrized over `Conditioning`, so it picks up the new member automatically) and a test of the vector your module should produce.

`ReScanConfig` accepts the new name as soon as the enum has it.

## Add a backbone to the research models

1. In `src/staticlm/experimental/backbones.py`, add a member to `Backbone`.
2. Write an `nn.Module` whose constructor takes `(hidden_size, num_hidden_layers, num_attention_heads, max_position_embeddings)` and whose `forward` maps `(B, T, H)` to `(B, T, H)` causally.
3. Add it to `BACKBONES`. Use `functools.partial` if one class serves several names, as `RecurrentBackbone` does for `gru` and `lstm`.
4. If it uses module types other than `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.GRU` and `nn.LSTM`, extend `ExperimentalPreTrainedModel._init_weights` (`src/staticlm/experimental/base.py`) so `from_pretrained` can initialize missing weights.
5. To support `activation_checkpointing`, make each repeated layer a `transformers.modeling_layers.GradientCheckpointingLayer` and pass the hidden states to it positionally, as `TransformerLayer` does. A backbone without such layers rejects `activation_checkpointing`.

## Use another Transformer in the language model

The language model's Transformer is whatever `text_config` describes, so a new one needs no staticlm code: write its config, with its `model_type` and every dropout rate whose default is not 0, as `text_config`. The model must accept `inputs_embeds`, and for `generate` with a cache also `cache` and `use_cache`. Its type decides whether attention is causal. A bidirectional model (for example `bert` without `is_decoder: true`) belongs in `StaticLMForMaskedLM`. Under `StaticLMForCausalLM` it sees the token each position is scored on: the loss falls toward zero, the result is not a language model, and the model logs a warning if the attention modules declare `is_causal = False`. A Transformer whose class takes `add_pooling_layer` is built without its pooler. A model that transformers does not ship is registered the transformers way, with `AutoConfig.register` and `AutoModel.register`, before the config is read.

## Add an input embedding to the language model

1. In `src/staticlm/models/input_embeddings.py`, add a member to `InputEmbedding`.
2. Write an `nn.Module` with `__init__(self, vocab_size, embedding_size, hidden_size)` and `forward(self, input_ids, static_table) -> (B, T, H)`. Its output is the Transformer's `inputs_embeds`.
3. Add it to `INPUT_EMBEDDINGS`. The model tests are parametrized over `InputEmbedding` and pick it up.

A process that loads a saved model with the new name needs the same entry. `to_static_model` exports the module's output for each token alone as that token's row (see [training.md](training.md#export-the-token-rows-to-model2vec)).

## Add an output layer to the language model

1. In `src/staticlm/models/output_embeddings.py`, add a member to `OutputEmbedding`. Add it to `TABLE_OUTPUTS` if it reads the static rows (so a separate output table can serve it), and to `SMALL_OUTPUTS` if it takes `output_small_size`.
2. Write an `nn.Module` with `__init__(self, vocab_size, embedding_size, hidden_size, small_size)`, `forward(self, hidden, static_table) -> (B, T, V)` and `cost() -> OutputCost`. `static_table` is the output table: the separate one when the config names it, else the input's, and `embedding_size` is its width. A parameter that `_init_weights` does not know, such as the learned table or the trained copy of the rows of `ProjectedOutput`, is initialized in `StaticLMHeadModel._init_weights`, which can read the output table as `self.output_table`. A variant of the projected output is usually a `functools.partial` of `ProjectedOutput`.
3. Add it to `OUTPUT_EMBEDDINGS`. The test `test_registries_cover_every_name` fails until it is there.

## Add a head to the language model

`StaticLMModel` is the model without an output layer: the static table, the input embedding and the Transformer. A model for another task reuses it the way `StaticLMForCausalLM` and `StaticLMForMaskedLM` do.

1. In `src/staticlm/models/static_lm/modeling_static_lm.py`, write a `StaticLMPreTrainedModel` subclass named after the task, as transformers does (`StaticLMFor...`).
2. In `__init__`, build `self.model = StaticLMModel(config, static_table)` and the head, then call `self.post_init()`. Keep the attribute name `model`: it is `base_model_prefix`, which lets `from_pretrained` load the body from a checkpoint of another head.
3. In `forward`, read `self.model(input_ids, attention_mask=attention_mask, **kwargs).last_hidden_state` `(B, T, H)`, passing `**kwargs` on so that `StaticLMModel` takes the tokenizer's `token_type_ids`, and compute the loss with transformers' `self.loss_function`. The static table is `self.model.static_table`. A head built on `StaticLMHeadModel` gets `lm_head`, `output_table` and the separate output table from `_add_lm_head(config, output_static_table, hidden_size)`, called before `post_init`. Keep `accepts_loss_kwargs = False` unless the loss uses the Trainer's `num_items_in_batch`.
4. Register the class with the matching `AutoModelFor...` class in `src/staticlm/__init__.py`.

A task that needs to see later tokens, as masked language modeling does, needs a bidirectional `text_config` such as `bert`.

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
