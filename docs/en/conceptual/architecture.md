# Architecture

StaticLMs ships two model classes. The causal language model (`StaticLMForCausalLM`) pairs a learned or frozen static input embedding with a Hugging Face Transformer (GPT-2 unless `text_config` specifies another) and predicts each token in a contiguous block from its preceding context. The masked language model (`StaticLMForMaskedLM`) places the same input embedding in front of a bidirectional Transformer (such as BERT or ModernBERT) to predict masked tokens, producing a body that serves as a sentence encoder after training.

Two experimental architectures (the ReScan decoder and the two-stage language model) live outside the package in the repository's `research/` directory; see [research/README.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README.md#models). The sections below cover tensor shapes, model internals, and registries; see [training.md](../guides/training.md) for training workflows.

## Data shapes

| Name | Shape | Meaning |
|---|---|---|
| static table `E` | `(V, D)` | One row per token, scaled so the median row norm equals 1. Row `t` matches the vector that the model2vec checkpoint assigns to token `t`: `embeddings[mapping[t]] * weights[t]` from `model.safetensors`, applying `mapping` (vocabulary quantization) and `weights` when present; StaticLMs rejects files containing any other tensor. Modes that read the table store it as the non-trainable buffer `static_table` (excluded from `num_parameters()`) and save it with model weights (see [Registries](#registries)). Its dtype matches the model: `float32` on construction, or the `dtype` passed to `from_pretrained`. Under DeepSpeed `bf16` and `fp16`, DeepSpeed casts trainable parameters while leaving buffers in `float32`; embedding modules cast looked-up rows to the compute dtype, and checkpoints saved with a `float32` table alongside `bfloat16` parameters load like any other checkpoint. |
| `input_ids` | `(B, T)` long | Contiguous block of token IDs. |
| `labels` | `(B, T)` long | Equal to `input_ids` for standard language modeling; positions set to `-100` are ignored in the loss. |
| `logits` | `(B, T, V)` | `logits[:, t]` predicts token `t + 1` in `StaticLMForCausalLM`, and token `t` in `StaticLMForMaskedLM`. |

A training batch is `{"input_ids": (B, T), "labels": (B, T)}`. Because the model holds and indexes the static table internally, the data pipeline passes token IDs only.

## Language model

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/overview-dark.svg">
    <img alt="Lookup of the token &quot;cat&quot; as one row in the frozen static table (static_table). That row becomes the input embedding for the trainable Transformer (text_model), and the output layer (lm_head) computes inner products against the table to score the vocabulary and choose the next token, &quot;sat&quot;. Shown with input_embedding and output_embedding set to static." src="../../_static/brand/diagrams/overview-light.svg" width="830">
  </picture>
</p>

`StaticLMForCausalLM` is a standard causal language model that processes `{"input_ids": (B, T), "labels": (B, T)}` over contiguous token blocks (512 tokens in the shipped configs) with no sentence-level conditioning vector. It builds its Transformer backbone from `text_config` and passes embeddings via `inputs_embeds`:

```
inputs_embeds = input_embedding(input_ids, E)            # (B, T, H)
hidden        = AutoModel.from_config(text_config)(inputs_embeds=inputs_embeds, attention_mask=...).last_hidden_state
logits        = lm_head(hidden, E)                       # see output_embedding
loss          = cross_entropy(logits[:, :-1], labels[:, 1:])   # transformers' ForCausalLMLoss shifts the labels
```

Matching standard `transformers` causal language models, `logits[:, t]` predicts token `t + 1`, so position 0 provides context without contributing a target token, and no extra BOS position is prepended. `forward` accepts `input_ids`, `attention_mask`, `cache`, `use_cache`, `labels`, and extra keyword arguments for the Transformer, returning `CausalLMOutputWithPast`. On packed sequences, `document_ids` replaces `attention_mask` and `position_ids` (see [training.md](../guides/training.md#packing)).

`text_config` accepts any `transformers` config whose model supports `inputs_embeds`. Omitting `text_config` uses GPT-2 with `GPT2Config` defaults: 12 pre-LayerNorm layers of width 768 with 12 heads, a width-3,072 `gelu_new` MLP, learned position embeddings up to 1,024 tokens, and dropout 0.1, minus GPT-2's token embedding table and its BOS/EOS ID, 50,256 (`DEFAULT_TEXT_CONFIG` in `configuration_static_lm.py`). The shipped language model configs (`examples/config/model/lm_*.json`) specify a smaller 1-layer Transformer (width 256, 4 heads, width-1,024 exact-GELU MLP, 512 positions, and zero dropout). When you pass `text_config` as a dict, you must include `model_type` and state every dropout field (`*dropout*`, `*_pdrop`) whose upstream default is non-zero so runs cannot inherit unintended library dropout (for example, GPT-2 and BERT default to 0.1, so set `0.0` to disable dropout). `StaticLMModel` removes the Transformer's built-in token embedding table via `set_input_embeddings(None)` and disables the unused pooler on backbones that accept `add_pooling_layer` (such as BERT and RoBERTa), preventing unreferenced parameters that would break DDP gradient synchronization.

The backbone's `model_type` determines attention masking: `gpt2` and `llama` apply causal masks, `bert` attends in both directions, and StaticLMs adds no separate causality switch. Use bidirectional Transformers (such as `bert` without `is_decoder: true`) with [`StaticLMForMaskedLM`](#masked-language-model) rather than `StaticLMForCausalLM`. Inside `StaticLMForCausalLM`, bidirectional attention lets each position read the target token it is scored on, driving training loss toward zero (0.02 after 300 steps on random tokens against a chance level of `ln 50 = 3.9`; measured) without learning a causal language model. `StaticLMForCausalLM` logs a warning if any attention module sets `is_causal = False`, though it does not raise an error because `transformers` has no universal config flag distinguishing causal from bidirectional backbones (`is_decoder` is `False` on causal GPT-NeoX and absent on bidirectional ModernBERT, and custom modules need not set `is_causal`).

Alongside `transformers` backbones, StaticLMs includes its own recurrent backbone, `mixer_body` (`staticlms.models.mixer_body`), built from RWKV-7 layers (arXiv 2503.14456: RMSNorm followed by time mix, then RMSNorm followed by channel mix when `ffn: "rwkv"`). Because its recurrent state has a fixed size, each decode step costs the same at any sequence position. You configure it via `text_config` (for example, `{"model_type": "mixer_body", "mixers": ["rwkv7", "rwkv7"], "ffn": "rwkv", "hidden_size": 128, "intermediate_size": 360, "head_dim": 64, "lora_rank": 32, "max_position_embeddings": 2048}`), and `import staticlms` registers it so saved checkpoints load with StaticLMs alone. Setting `rwkv7_kernel: "fla"` on CUDA runs the block recurrence with `flash-linear-attention` (via the `fla` extra), while non-CUDA devices execute the equivalent PyTorch recurrence so `fla`-trained checkpoints evaluate on CPU without modification.

`mixer_body` does not support padding (a padded `attention_mask` raises `ValueError`) and uses `MixerCache` (storing each layer's previous time-mix input, matrix state, and previous channel-mix input) in place of a key-value cache. `StaticLMGenerator` and `StaticLMTextGenerator` manage `MixerCache` on `backend='torch'`, processing a prompt once before decoding one token per step from the state; checkpoints without `text_start_token_id` in their config (such as those from the research trainer) require an explicit `add_start_token=True` or `False` in `StaticLMTextGenerator`. Calling `model.generate` with `use_cache=True` raises an error pointing to `StaticLMGenerator`, while `model.generate(..., use_cache=False)` recomputes the full sequence at every step. On `backend='onnx'`, `export_onnx_model` exports four ONNX graphs under `onnx/` sharing one external weight file (single-token steps with and without `lm_head`, plus 64- and 16-token chunk prefill graphs); `RecurrentOnnxBackend` processes prompts with the largest matching chunks first and carries state in NumPy arrays (`model_kwargs={'quantize': 'output'}` selects the int8 output-head graphs). Importing the repository's `research` package registers extra mixers (`conv`, `mlstm`, `delta`, `hymba`); configs naming them raise an error unless that package is imported.

Following `transformers` conventions, StaticLMs splits the architecture into two classes. `StaticLMModel` holds the headless body (`static_table`, `input_embedding`, and `text_model`) and returns `BaseModelOutputWithPast` with `last_hidden_state` of shape `(B, T, H)`. `StaticLMForCausalLM` wraps that body under the attribute `model` and attaches `lm_head`, prefixing body parameter names with `model.*` so `StaticLMModel.from_pretrained` can load the body of any causal checkpoint. `StaticLMForMaskedLM` and custom task heads wrap `StaticLMModel` the same way (see [extending.md](../guides/extending.md)).

`StaticLMForCausalLM` inherits `GenerationMixin`, so `model.generate(input_ids, max_new_tokens=..., do_sample=..., temperature=...)` generates continuations using the Transformer's key-value cache and produces identical tokens with or without caching. Prompt length plus generated tokens must stay within the backbone's position limit (`n_positions` on GPT-2). When `do_sample=True`, `transformers` restricts sampling to the top 50 tokens unless you pass `top_k=0`; `staticlms eval` sets `top_k=0` to sample from the full temperature-scaled distribution. Generation stops at `generation_config.eos_token_id`, which `staticlms train` sets to `[SEP]` when `add_special_tokens: true` (the default) and leaves unset when `false` (generating the full `max_new_tokens` tokens, as `staticlms eval` also does by passing `eos_token_id=None`). Tokenize prompts with `add_special_tokens=False` so the tokenizer does not append `[SEP]`, which marks a document boundary in training data.

`input_embedding` controls how each input token ID maps to a Transformer hidden vector:

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/embeddings-dark.svg">
    <img alt="Input and output embedding modes, showing frozen parts in grey and trainable parts in dark ink. Input: learned trains one row per token; static projects the frozen table E through a trainable matrix P; static_small concatenates E with a narrow trainable table S. Output: learned trains a V x H matrix W; small_only forms a low-rank head from a trainable map Q and a narrow trainable table S; static scores states against the frozen table E via Q; static_small pairs E with a narrow trainable table S." src="../../_static/brand/diagrams/embeddings-light.svg" width="830">
  </picture>
</p>

| Name | Input at a position reading token `x` | Trained |
|---|---|---|
| `learned` | `W_e[x]`, a learned row per token (the baseline) | the whole table |
| `learned_proj` | `P W_e[x]`, projecting a learned row on the input side only | `W_e`, `P` |
| `static_direct` | `E[x]`, a frozen row of width `H` | none |
| `static` | `P E[x]` | `P` only |
| `static_unit` | `P (E[x] / norm(E[x]))`, each row scaled to length 1 | `P` only |
| `static_small` | `P [E[x]; S[x]]`, the static row concatenated with a learned width-64 row | `P`, `S` |
| `small_only` | `P S[x]`, the learned width-64 row alone (control) | `P`, `S` |
| `static_init` | `P E'[x]`, where `E'` is a trainable copy of `E` created when building the model | `P`, `E'` |

The projection in `static` and `learned_proj` starts with random weights by default. For equal input and output widths, `input_proj_init: identity` starts it with an identity matrix and zero bias. The projection remains trainable. With the same seed, switching from `static` to `static_direct` preserves the initial backbone and output weights.

Here `P` is `model.input_embedding.proj` (with bias) and `S` is `model.input_embedding.small`. Frozen modes read `static_table` without updating it. The exception is `static_init`, which copies `E` into a trainable parameter `model.input_embedding.rows_table`. Because `static_init` computes the same values as `static` at step 0, comparing the two separates the benefit of static initialization from the effect of freezing the rows; like `learned`, `rows_table` receives weight decay and shrinks toward zero when `weight_decay > 0`.

`output_embedding` configures `lm_head`. Aside from `learned` and `tied`, each mode projects the final hidden state `h` through a trainable linear map `Q` to match the target row width and computes inner products against the corresponding row table:

| Name | Logits from the final state `h` | Trained |
|---|---|---|
| `learned` | `W h + b`, a learned `V x H` matrix | `W`, `b` |
| `static` | `E (Q h) + b`, inner products with the fixed static rows | `Q` (`H` to `D`, with bias), `b` |
| `static_small` | `[E / sqrt(2); S] (Q h) + b`, fixed rows paired with a learned table `S` of width `output_small_size` | `Q` (`H` to `D + s`), `S`, `b` |
| `static_init` | `E' (Q h) + b`, where `E'` is a trainable copy of `E` created when building the model | `Q`, `E'`, `b` |
| `small_only` | `S (Q h) + b`, a learned table of width `output_small_size` alone (rank `r = output_small_size`) | `Q` (`H` to `r`), `S`, `b` |
| `tied` | `W h + b`, sharing the `V x H` matrix `W` of `learned` or `learned_proj` | `b` (`W` counted on the input side) |

Here `Q` is `lm_head.proj`, `S` is `lm_head.small`, `E'` is `lm_head.rows_table`, and `b` is the per-token bias `lm_head.bias`. Because `Q` controls logit magnitude, no separate logit temperature parameter is needed. Rows keep their stored norms unless `output_static_unit: true` normalizes them (described below). `static_small` evaluates `E (Q_E h) + S (Q_S h)` by splitting `Q h`, avoiding materializing a combined `V x (D + s)` matrix. `small_only` mirrors the input control on the output side to separate row rank `r` from freezing: at `r = D` it matches the FLOPs of `static` with trainable rows (`static_init` starts those trainable rows from `E`), and at `r = H` it becomes a full-rank factored output layer.

`tied` scores against the raw table of `learned` or `learned_proj`. Only the bias `b` belongs to `lm_head`. Compared with a `learned` output and the same input mode, tying saves `V x H` trainable parameters.

`output_small_size` must be positive for `static_small` and `small_only` and `0` for all other output modes. Every mode retains both `b` and the bias of `Q` (`D + s` values, contributing a constant offset already expressible in `b`) for consistency with `static`.

**Initialization.** Final Transformer states pass through LayerNorm (GPT-2's `ln_f`, or the masked head's `transform`), giving each coordinate unit scale and `|h|` near `sqrt(H)`. Drawing `W` and `Q` from `normal(0, 0.02)` gives `learned` an initial logit standard deviation of `0.02 sqrt(H)` (`0.32` at `H = 256`). Because static table rows have median norm 1, `static` and `static_init` match that logit scale at step 0. Drawing `S` with standard deviation `1 / sqrt(s)` gives its rows expected norm 1 so `small_only` starts at the same scale; in `static_small`, `forward` multiplies the `D` projected coordinates by `1 / sqrt(2)` (leaving the frozen table untouched at a cost of `D` multiplications per token) and initializes `S` with standard deviation `1 / sqrt(2 s)`, keeping the combined row at expected norm 1. Across measured initializations (4 GPT-2 layers of width 256, `V` = 29,528, `potion-base-8M` rows, `8 x 128` random tokens), logit standard deviation is `0.320` (`learned`), `0.315` (`static` and `static_init`), `0.323 / 0.324 / 0.320` (`small_only` at `r` = 64 / 128 / 256), and `0.321` (`static_small` with `s` = 64, or `0.326` with a 64-wide output table); on `StaticLMForMaskedLM` with 4 BERT layers it spans `0.313` to `0.321`. Every mode is within 3% of `learned`, and the initial loss is `10.32` to `10.37` in every mode, against `ln V = 10.29`.

Initializing `S` from `normal(0, 0.02)` like `nn.Embedding` would shrink `small_only` logits by 3x to 6x, so `StaticLMHeadModel._init_weights` initializes `S` as a dedicated `nn.Parameter` and zeros `b` (ensuring a fresh head attached to a pretrained `StaticLMModel` body starts from the same distribution). For `static_init`, building the model from a static table copies `E` into `E'`; `from_pretrained` rejects checkpoints missing `rows_table` because no source table is available during checkpoint loading (see [Hugging Face integration](#hugging-face-integration)). Unverified: DeepSpeed ZeRO-3 (`zero.Init`), under which `transformers` skips `_init_weights` during model construction; none of the shipped configs use ZeRO-3.

**A separate output table.** Output modes that use static rows (`static`, `static_small`, `static_init`) can score against a narrower or distinct static table by setting `output_embedding_size` in the model config. `static` and `static_small` keep that table in a second persistent buffer, `output_static_table` of shape `(V, output_embedding_size)`, saved and restored like `static_table` and untouched by `_init_weights`, whereas `static_init` copies the rows into `rows_table` at build time without keeping a second buffer. When `output_embedding_size` is unset, the head reuses `model.static_table` and adds no state-dict key. `staticlms train` loads the separate table from `output_static_model_name_or_path` (see [configuration.md](../guides/configuration.md)) and verifies that both models have identical row counts and token-to-ID mappings, aborting with any mismatched tokens. Because `potion-base-8M`, `4M`, and `2M` (widths 256, 128, and 64) share one tokenizer, setting `output_static_model_name_or_path: minishlab/potion-base-2M` pairs 64-wide output rows with 256-wide `potion-base-8M` input rows. `static_table_random_seed` replaces only the input table, and truncated vocabularies (`tokenizer_name_or_path`) cannot use a separate output table.

**Rows of length 1.** Setting `output_static_unit: true` makes `static` and `static_small` normalize the fixed output rows to unit length, matching `input_embedding: static_unit`: `static` evaluates `logits[v] = (Q h) . E[v] / max(|E[v]|, 1e-12) + b[v]`, and `static_small` substitutes the unit-length rows for `E` in `[E / sqrt(2); S]`. Normalization applies to the table rows alone (`Q h` stays unnormalized, with no extra learned scale). Head models precompute the normalized rows once on build, `from_pretrained`, or head-level `load_state_dict` into the non-persistent buffer `output_unit_table` (avoiding a `V x D` pass per generated token while keeping checkpoint keys identical with or without the flag; mutating a table in place or calling `model.model.load_state_dict` alone does not refresh `output_unit_table`). `output_cost()` is unchanged, though sharing the input table adds `V x D` elements in memory for the normalized copy. Modes with trainable rows (`learned`, `static_init`, `small_only`) reject `output_static_unit: true`.

The likely mechanism (inferred, not measured) involves frequent-token norms in potion tables: inner-product logits scale with row norm, and the 100 most frequent tokens in potion have median norm `0.16` to `0.22` compared with `1.0` across the full vocabulary, suppressing logits for common tokens when unnormalized. In controlled runs (4 GPT-2 layers of width 256, `input_embedding: static_small`, `output_embedding: static`, shared potion table, 1 epoch of 512-token blocks from one FineWeb file at 10,752 steps of 128 blocks tokenized by the former `staticlm-prepare`, AdamW at `3e-3`, and WSD with cosine decay rather than the current linear default), `output_static_unit: true` lowered validation cross-entropy from `5.114` to `4.624` to `4.629` on `potion-base-8M` (`D` = 256, 4 runs vs. 1 baseline run), from `5.465` to `4.857` on `potion-base-4M` (width 128, 1 run each), and from `5.805` to `5.128` and `5.142` on `potion-base-2M` (width 64, 2 runs vs. 1), with zero divergences. Initializing `b` from log unigram frequencies (used in the 4M, 2M, and two of the 8M runs) had no measurable effect at 8M (`4.629` and `4.624` with vs. `4.628` and `4.624` without). Full cosine logits (`Q h` also normalized with a learned temperature) matched at 8M and trailed slightly at 2M. `output_embedding: static_small` has not been tested with `output_static_unit: true`. See `examples/config/model/lm_output_static_unit.json` for a sample config.

**Output layer cost.** `model.output_cost()` reports trainable parameters in `lm_head`, frozen static-row elements (shared with the input when no separate output table is used), and per-token multiply-accumulates (`H x w + w x V` for row width `w`, or `H x V` for `learned`, excluding biases); `staticlms train` logs these figures alongside total trainable parameters. Values for `H` = 256, `V` = 29,528, and `s` = 64:

| `output_embedding` | Table width `D` | `s` or `r` | Trained | Frozen | Multiply-accumulates per token | Of `learned` |
|---|---|---|---|---|---|---|
| `learned` | - | - | 7,588,696 | 0 | 7,559,168 | 1.00 |
| `static` | 256 | - | 95,320 | 7,559,168 | 7,624,704 | 1.01 |
| `static_init` | 256 | - | 7,654,488 | 0 | 7,624,704 | 1.01 |
| `static_small` | 256 | 64 | 2,001,560 | 7,559,168 | 9,530,880 | 1.26 |
| `static` | 128 | - | 62,424 | 3,779,584 | 3,812,352 | 0.50 |
| `static_init` | 128 | - | 3,842,008 | 0 | 3,812,352 | 0.50 |
| `static_small` | 128 | 64 | 1,968,664 | 3,779,584 | 5,718,528 | 0.76 |
| `static` | 64 | - | 45,976 | 1,889,792 | 1,906,176 | 0.25 |
| `static_init` | 64 | - | 1,935,768 | 0 | 1,906,176 | 0.25 |
| `static_small` | 64 | 64 | 1,952,216 | 1,889,792 | 3,812,352 | 0.50 |
| `small_only` | - | 256 | 7,654,488 | 0 | 7,624,704 | 1.01 |
| `small_only` | - | 128 | 3,842,008 | 0 | 3,812,352 | 0.50 |
| `small_only` | - | 64 | 1,935,768 | 0 | 1,906,176 | 0.25 |

Widths 128 and 64 correspond either to a separate output table (`potion-base-4M` or `2M`) or to using that static model on both sides. `static_init` counts its copy as trainable parameters and retains no frozen table unless the input embedding reads it.

Measured whole-model parameter counts for the shipped 1-layer Transformer (width 256) with a `29,528 x 256` static table (`num_parameters()` excludes frozen buffers):

| `input_embedding` | `output_embedding` | `num_parameters()` | Frozen table |
|---|---|---|---|
| `learned` | `learned` | 16,069,208 | 0 |
| `static` | `learned` | 8,575,832 | 7,559,168 |
| `static_init` | `learned` | 16,135,000 | 0 |
| `learned` | `static` | 8,575,832 | 7,559,168 |
| `static` | `static` | 1,082,456 | 7,559,168 |
| `static_init` | `static` | 8,641,624 | 7,559,168 |

A `static_init` model keeps its trainable copy `rows_table` and stores a frozen `static_table` only when the opposite layer reads it (as in `static_init` + `static`).

## Masked language model

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/objectives-dark.svg">
    <img alt="Two models sharing the same static input embedding. StaticLMForCausalLM reads &quot;the cat sat on&quot; with causal (lower-triangular) attention and a GPT-2 Transformer by default to predict each next token, &quot;cat sat on mat&quot;. StaticLMForMaskedLM reads &quot;the [MASK] sat on&quot; in both directions to predict the masked token &quot;cat&quot;, and its trained body serves as a sentence encoder." src="../../_static/brand/diagrams/objectives-light.svg" width="830">
  </picture>
</p>

`StaticLMForMaskedLM` pairs the same embedding components with a bidirectional Transformer in `text_config` (`bert`, `modernbert`, and others). Training masks a fraction of each block's tokens and computes cross-entropy at the masked positions against the original tokens (see [training.md](../guides/training.md#masked-language-model)):

```
hidden = StaticLMModel(input_ids, attention_mask).last_hidden_state   # (B, T, H); every position reads every other
logits = lm_head(LayerNorm(GELU(dense(hidden))), E)                  # (B, T, V); see output_embedding
loss   = cross_entropy(logits[labels != -100], labels[labels != -100])   # transformers' ForMaskedLMLoss
```

Here `logits[:, t]` predicts token `t` in place without label shifting. `forward` takes `input_ids`, `attention_mask`, `position_ids`, `labels`, and extra arguments for `StaticLMModel` (accepting `token_type_ids` without using them, plus `document_ids` for packed rows), returning `MaskedLMOutput`. Both `input_embedding` and `output_embedding` share the causal model's options and name the output head `lm_head`, so `use_muon` routes any learned vocabulary matrix to the companion optimizer in both model classes.

Before `lm_head`, the `transform` block applies a dense layer, GELU, and LayerNorm, placed as in `BertPredictionHeadTransform`, `RobertaLMHead`, and `ModernBertPredictionHead` so pooled encoder states in `StaticLMModel` need not serve as raw vocabulary projection inputs. Unlike those heads, it ignores the backbone config and always uses exact GELU and PyTorch's `eps=1e-5`. After training, `AutoModel.from_pretrained` loads the `StaticLMModel` body for sentence-transformers (see [training.md](../guides/training.md#use-as-a-sentence-encoder)).

The input layer looks up `[MASK]` like any other token. Trainable modes (`learned`, `static_small`, `small_only`, `static_init`) give `[MASK]` dedicated trainable parameters (its full row, a 64-wide vector alongside `E`, or a trainable copy of `E`), whereas `static` and `static_unit` pass the frozen vector `P E[mask]` so `P` alone adapts how `[MASK]` enters the Transformer. In `minishlab/potion-base-8M`, the `[MASK]` row has norm `0.14` (median `1.0`), stays distant from ordinary tokens (maximum cosine `0.38`), and almost coincides with `[SEP]` (cosine `0.999`, Euclidean distance `0.019`), yielding initial BERT inputs with cosine `0.9999` under `static` (`0.987` under `static_small`). That overlap matters only when blocks contain `[SEP]` (`add_special_tokens: true`, the default, though disabled in the shipped WikiText-103 configs), making `[MASK]` resemble a document boundary at step 0. In a short single-seed test on `wikitext-2` windows containing `[SEP]` (1% of tokens, 1 BERT layer of width 128, 600 steps; all figures measured), masked-token loss reached `7.27` with the potion `[MASK]` row vs. `7.24` with a random unit vector (`7.32` for both on positions replaced by `[MASK]`). To avoid `[MASK]`/`[SEP]` collision on `[SEP]`-delimited corpora, use `static_small` or `static_init`.

## Registries

StaticLMs resolves embedding modes through two dictionaries in `staticlms.models.static_lm.modeling_static_lm`, avoiding mode-name conditionals elsewhere in the codebase:

- `INPUT_EMBEDDINGS: dict[str, InputSpec]`, holding `InputSpec(table, build)`
- `OUTPUT_EMBEDDINGS: dict[str, OutputSpec]`, holding `OutputSpec(table, small, build, tied=False)`

`build` constructs the `nn.Module` from model dimensions, while `table` declares static-table ownership via `TableUse`:

| `TableUse` | Module behavior | Model storage | Modes |
|---|---|---|---|
| `READ` | reads frozen rows in `forward` | keeps and saves `static_table` | input `static`, `static_small`, `static_unit`; output `static`, `static_small` |
| `INIT` | trains its own copy `rows_table` | copies the table on build without keeping `static_table` | `static_init` |
| `NONE` | ignores static rows | stores no table | `learned`, `small_only`, output `tied` |

Buffer allocation and config validation derive from these specs: the body keeps `static_table` whenever the input uses `READ` (or the output uses `READ` without a separate output table), and head models keep `output_static_table` when a separate output table uses `READ`. `forward` passes the table tensor to `READ` modules and `None` otherwise. Config validation queries the registries to check which output modes accept `output_small_size` (`small`), `output_static_unit` (`READ`), or a separate output table (`READ` or `INIT`), rejecting unknown mode names on construction. During training, `model_type` in the model config JSON (`config_name`) or CLI flags selects `static_lm`. See [extending.md](../guides/extending.md) to register custom modes.

## Hugging Face integration

- `StaticLMConfig` (`model_type = "static_lm"`) subclasses `PreTrainedConfig`. It stores `text_config` (returned by `get_text_config()` for `generate`, as in multimodal `transformers` configs), `vocab_size`, `embedding_size`, `input_embedding`, `output_embedding`, `output_small_size`, `output_embedding_size` (`null` when sharing the input table), `output_static_unit`, and table provenance populated by `from_model2vec` and `staticlms train`. Provenance fields comprise `static_model_id` (Hub repo ID, or `null` for a local directory so saved configs never leak local filesystem paths), `static_model_revision` (resolved commit hash), `static_model_sha256` (SHA-256 of `model.safetensors`, matching Hub digests and identifying local tables), `static_table_random_seed` (random-table control seed), `static_table_rows` (original row count when truncated via `tokenizer_name_or_path`, `null` otherwise), plus the matching `output_static_model_*` fields for a separate output table. `StaticLMConfig` rejects legacy keys (`static_model_name_or_path`, `output_static_model_name_or_path`) and rejects Transformer keys such as `num_hidden_layers` placed at the top level instead of inside `text_config`.
- `import staticlms` registers `StaticLMConfig` and `MixerBodyConfig` with `AutoConfig`, `StaticLMModel` and `MixerBody` with `AutoModel`, `StaticLMForCausalLM` with `AutoModelForCausalLM`, `StaticLMForMaskedLM` with `AutoModelForMaskedLM`, and `StaticLMForSequenceClassification` with `AutoModelForSequenceClassification`. Calling `AutoModel.from_pretrained` on either causal or masked checkpoints returns the headless `StaticLMModel` expected by sentence-transformers, while `staticlms eval` loads causal models via `AutoModelForCausalLM`.
- Models store static tables in persistent buffers ending in `static_table` (`static_table`, plus `output_static_table` for separate output tables), or `None` when no mode reads a table (such as `learned` + `learned`). Because buffers are not `nn.Parameter` instances, optimizers skip them, `num_parameters()` excludes them, and `_ddp_params_and_buffers_to_ignore` prevents DDP and DeepSpeed from broadcasting them; instead, `StaticLMTrainer.train` verifies once at distributed startup that all ranks hold identical tables and raises `ValueError` on mismatch (for instance, stale Hub caches across nodes). `save_pretrained` bundles buffers into `model.safetensors` alongside `config.json` so `from_pretrained` restores exact logits offline without re-downloading model2vec. `from_pretrained` raises an error if a checkpoint omits a required table buffer or omits `rows_table` for `static_init` (such as loading a `static` checkpoint with `input_embedding='static_init'`). To initialize a `static_init` model from a trained `static` checkpoint, construct the model with the static table first and load weights with `strict=False` so `rows_table` keeps its copied rows while skipping the unused `static_table` buffer:

  ```python
  config = StaticLMConfig.from_dict(static.config.to_dict() | {'input_embedding': 'static_init'})
  model = StaticLMForCausalLM(config, static.static_table)
  model.load_state_dict(static.state_dict(), strict=False)
  ```

  To build a fresh `static_init` model from a model2vec checkpoint instead, call `StaticLMForCausalLM.from_model2vec(name, input_embedding='static_init')`.
- `staticlms train` saves the tokenizer into `output_dir`; when building models in Python, call `tokenizer.save_pretrained(path)` so `AutoTokenizer.from_pretrained(path)` restores special-token IDs (`[PAD]` 0, `[CLS]` 2, `[SEP]` 3, and `[MASK]` 4 for `minishlab/potion-base-8M`).
- The Transformer backbone retains its native initialization (for GPT-2, `normal(0, 0.02)` with residual projections scaled by depth), while layers added by StaticLMs use `normal(0, 0.02)` weights and zero biases except for the output `S` table in `static_small` and `small_only`, which uses standard deviation `1 / sqrt(s)` (see [Language model](#language-model)).
- StaticLMs forwards `attn_implementation` (`sdpa` by default, `eager`, or `flash_attention_2` with `flash-attn`) to the Transformer backbone (see [Attention kernel](../guides/training.md#attention-kernel)), rejects `flex_attention` and Hub kernels, and delegates activation checkpointing to `transformers`.

## Package layout

```
src/staticlms/
  models/
    static_lm/  configuration_static_lm.py, modeling_static_lm.py (TableUse, registries and modules,
                StaticLMPreTrainedModel, StaticLMModel, StaticLMForCausalLM, StaticLMForMaskedLM,
                StaticLMForSequenceClassification)
    mixer_body/ modeling_mixer_body.py (MixerBodyConfig, MixerBody, MixerStep, MixerCache)
  static_table.py
  data.py       datasets.load_dataset, tokenize, group_texts into blocks, token block directories
  data_collator.py, parquet.py, sources.py, special_tokens.py, tensor_parallel.py, truecasing.py
  trainer.py, training_args.py, optimization.py, evaluation.py
  model_card.py, model_card_template.md   the Hub model card that save_pretrained writes
  generator.py  StaticLMGenerator, StaticLMTextGenerator, and GENERATION_BACKENDS
  backend/      onnx.py, recurrent_onnx.py, quantize.py (ONNX export, dynamic quantization, and backends)
  cli/          __init__.py (staticlms command and schema), arguments.py, tokenize.py, train.py,
                evaluate.py, serve.py
```
