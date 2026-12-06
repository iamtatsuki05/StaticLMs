# Architecture

StaticLM has two models. The language model (`StaticLMForCausalLM`) is a Hugging Face Transformer (GPT-2 unless its config names another) fed with a learned or a fixed static input embedding, and predicts each token of a long block of text from the tokens before it. The masked language model (`StaticLMForMaskedLM`) puts the same input embedding in front of a bidirectional Transformer (BERT, ModernBERT) and predicts masked tokens; its trained body is a sentence encoder. The research models (the ReScan decoder and the two-stage language model) are not part of the package; they live in the repository's `research/` directory and are described in [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#models). This page describes the data shapes and the models. For how to train them, see [training.md](../guides/training.md).

## Data shapes

| Name | Shape | Meaning |
|---|---|---|
| static table `E` | `(V, D)` | One row per token, scaled so the median row norm is 1. Row `t` is the vector the model2vec model gives token `t`: `embeddings[mapping[t]] * weights[t]` of its `model.safetensors`, with `mapping` (vocabulary quantization) and `weights` when the file has them; a file with any other tensor is refused. Stored in the model as the buffer `static_table` (never trained, not counted by `num_parameters()`) and saved with the weights when a mode reads it (see [Registries](#registries)). In the dtype of the rest of the model: float32 as built, or the `dtype` given to `from_pretrained`. DeepSpeed's bf16 and fp16 cast the parameters alone and leave the table in float32: the modules cast the rows they read to the dtype they compute in, and a checkpoint saved from such training holds a float32 table beside bfloat16 parameters, which loads like any other. |
| `input_ids` | `(B, T)` long | A block of tokens. |
| `labels` | `(B, T)` long | Usually equal to `input_ids`. `-100` is ignored by the loss. |
| `logits` | `(B, T, V)` | `logits[:, t]` predicts token `t + 1` (the masked language model: token `t`). |

A training batch is `{"input_ids": (B, T), "labels": (B, T)}`. The model reads the table itself, so the data pipeline does not need to know about it.

## Language model

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/overview-dark.svg">
    <img alt="A token, &quot;cat&quot;, is looked up as one row of the frozen static table (static_table). The row becomes the input embedding, passes through the trained Transformer (text_model), and the output layer (lm_head) scores every token against the table to choose the next token, &quot;sat&quot;. Shown with input_embedding and output_embedding set to static." src="../../_static/brand/diagrams/overview-light.svg" width="830">
  </picture>
</p>

`StaticLMForCausalLM` is an ordinary causal language model. It reads `{"input_ids": (B, T), "labels": (B, T)}` over long blocks (512 tokens in the shipped configs) with no sentence vector. Its Transformer is a transformers model built from the config's `text_config` and fed through `inputs_embeds`:

```
inputs_embeds = input_embedding(input_ids, E)            # (B, T, H)
hidden        = AutoModel.from_config(text_config)(inputs_embeds=inputs_embeds, attention_mask=...).last_hidden_state
logits        = lm_head(hidden, E)                       # see output_embedding
loss          = cross_entropy(logits[:, :-1], labels[:, 1:])   # transformers' ForCausalLMLoss shifts the labels
```

`logits[:, t]` predicts token `t + 1`, as in every transformers causal language model, so the first token of a block is read but not scored. There is no BOS position. `forward` takes `input_ids`, `attention_mask`, `cache`, `use_cache`, `labels` and further keyword arguments for the Transformer, and returns a `CausalLMOutputWithPast`. For packed rows, `document_ids` replace `attention_mask` and `position_ids` (see [training.md](../guides/training.md#packing)).

`text_config` is any transformers config whose model accepts `inputs_embeds`. The default is GPT-2 with `GPT2Config`'s own defaults: 12 pre-LayerNorm layers of width 768 with 12 heads, a `gelu_new` MLP of width 3,072, learned position embeddings for 1,024 positions and dropout 0.1, less GPT-2's token table and its BOS and EOS id, 50,256 (`DEFAULT_TEXT_CONFIG` in `configuration_static_lm.py`). The shipped language model configs (`examples/config/model/lm_*.json`) state a smaller one, the shape of the preliminary experiment's model: one layer of width 256 with 4 heads, an exact-GELU MLP of width 1,024, 512 positions and no dropout. A `text_config` dict must name its `model_type`, and must state every dropout field (`*dropout*`, `*_pdrop`) whose default for that type is not 0, so that a dict never trains with a library's dropout by accident: GPT-2 and BERT default to 0.1, so their dicts state each rate (0.0 for none). Whether attention is causal follows from the model type: `gpt2` or `llama` is causal, `bert` attends both ways, and StaticLM has no switch for it. A bidirectional Transformer (for example `bert` without `is_decoder: true`) belongs in [`StaticLMForMaskedLM`](#masked-language-model). Under `StaticLMForCausalLM` it sees the token each position is scored on, so its loss drops toward zero (0.02 after 300 steps on random tokens, where chance is ln 50 = 3.9; measured) and the model is not a language model. `StaticLMForCausalLM` logs a warning when an attention module of its Transformer declares `is_causal = False`, but does not refuse the model: transformers has no config field that tells the two apart (`is_decoder` is `False` for the causal GPT-NeoX and absent from the bidirectional ModernBERT), and a Transformer need not define `is_causal`. `StaticLMModel` removes the Transformer's own token table (`set_input_embeddings(None)`), because the input embedding replaces it. It also builds the Transformer without its pooling layer when the class takes `add_pooling_layer` (BERT, RoBERTa): nothing reads the pooler's output, so it would be a trained parameter without a gradient, which DDP rejects.

Besides the transformers models, staticlm holds one body of its own, `mixer_body` (`staticlm.models.mixer_body`): RWKV-7 layers (arXiv 2503.14456; the time mix, then the channel mix with `ffn: "rwkv"`, each after an RMSNorm) whose state has a fixed size, so that a decode step costs the same at every position. A `text_config` such as `{"model_type": "mixer_body", "mixers": ["rwkv7", "rwkv7"], "ffn": "rwkv", "hidden_size": 128, "intermediate_size": 360, "head_dim": 64, "lora_rank": 32, "max_position_embeddings": 2048}` builds it, and `import staticlm` registers it, so a saved model with this body loads with staticlm alone. On CUDA, `rwkv7_kernel: "fla"` computes the recurrence over a block with flash-linear-attention's kernel (the extra `fla`); off CUDA the plain PyTorch form computes the same recurrence, so a model trained with `fla` scores on a CPU. The body reads no padding and keeps no key and value cache; it carries its state instead, in a `MixerCache` (per layer the last input and the matrix state of the time mix and the last input of the channel mix). `StaticLMGenerator` and `StaticLMTextGenerator` with the `torch` backend build one, so they read a prompt once and then one token per step from the state; a prompt of a model trained by the research trainer, which records no `text_start_token_id`, needs `add_start_token=True` (or `False`) in the text generator. `model.generate` does not build that cache: it refuses `use_cache` with an error that names `StaticLMGenerator`, and `model.generate(..., use_cache=False)` reads the whole sequence again at every token. With the `onnx` backend, `export_onnx_model` writes the body as four graphs under `onnx/` that share one weight file: one token with and without the output layer, and chunks of 64 and 16 tokens; `StaticLMGenerator` runs them on `RecurrentOnnxBackend`, which reads a prompt by the longest chunks first and carries the state as numpy arrays (`model_kwargs={'quantize': 'output'}` runs them with the output layer in int8). The repository's research package adds more mixers (`conv`, `mlstm`, `delta`, `hymba`) when it is imported; a config that names one is refused without it.

The model is two classes, named as in transformers. `StaticLMModel` is the model without the output layer: the static table, `input_embedding` and the Transformer `text_model`. It returns a `BaseModelOutputWithPast` with `last_hidden_state` `(B, T, H)`. `StaticLMForCausalLM` holds it as `model` and adds `lm_head`, so the parameters of the first are named `model.*` in the second, and `StaticLMModel.from_pretrained` loads the body of a language model checkpoint. `StaticLMForMaskedLM` is built on `StaticLMModel` in the same way, and so can another head (see [extending.md](../guides/extending.md)).

`StaticLMForCausalLM` inherits transformers' `GenerationMixin`, so `model.generate(input_ids, max_new_tokens=..., do_sample=..., temperature=...)` continues a prompt and reuses the Transformer's key and value cache between steps. The tokens with and without the cache are the same. A prompt plus the new tokens must fit in the Transformer's positions (`n_positions` for GPT-2). With `do_sample=True`, transformers keeps only the 50 most likely tokens unless `top_k=0` is passed; `staticlm eval` passes `top_k=0`, so each token is drawn from the full softmax at the temperature. A row ends at the generation config's `eos_token_id`, which `staticlm train` sets to `[SEP]` with `add_special_tokens: true` (the default) and leaves unset with `false`; without one, `generate` always adds `max_new_tokens` tokens. `staticlm eval` passes `eos_token_id=None`, so its samples always have `max_new_tokens` tokens. Build a prompt with `add_special_tokens=False`: with the default, the tokenizer ends it with `[SEP]`, which in the training data starts a new document.

`input_embedding` decides what a token read at a position becomes.

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/embeddings-dark.svg">
    <img alt="The modes of input_embedding and output_embedding, with frozen parts in grey and trained parts in dark. Input: learned trains a row per token; static reads the frozen table E through a learned projection P; static_small puts a small learned table S next to E. Output: learned trains a V x H matrix W; small_only is low rank, a learned map Q followed by a narrow learned table S; static scores against the frozen table E through Q; static_small adds a small learned correction S to E." src="../../_static/brand/diagrams/embeddings-light.svg" width="830">
  </picture>
</p>

| Name | Input at a position reading token `x` | Trained |
|---|---|---|
| `learned` | `W_e[x]`, a learned row per token (the baseline) | the whole table |
| `static` | `P E[x]` | `P` only |
| `static_unit` | `P (E[x] / norm(E[x]))`, each row scaled to length 1 | `P` only |
| `static_small` | `P [E[x]; S[x]]`, the static row next to a learned row of width 64 | `P`, `S` |
| `small_only` | `P S[x]`, the learned width-64 row alone (control) | `P`, `S` |
| `static_init` | `P E'[x]`, where `E'` is a copy of `E` made when the model is built | `P`, `E'` |

`P` is `model.input_embedding.proj` (with bias) and `S` is `model.input_embedding.small`. The static rows come from the model's frozen `static_table`, so they never change in training. `static_init` is the exception: it reads `model.input_embedding.rows_table`, its own copy, which is trained. At the first step it computes exactly what `static` computes, so comparing the two separates the value of the table as an initial value from the cost of keeping it fixed. The copy gets weight decay like the `learned` table does, so with `weight_decay > 0` it also shrinks slowly toward zero.

`output_embedding` decides the output layer. Except for `learned`, each name scores against the rows that the `input_embedding` of the same name reads, through a learned map `Q` of the final state to the width of those rows.

| Name | Logits from the final state `h` | Trained |
|---|---|---|
| `learned` | `W h + b`, a learned `V x H` matrix | `W`, `b` |
| `static` | `E (Q h) + b`, inner products with the fixed static rows | `Q` (`H` to `D`, with bias), `b` |
| `static_small` | `[E / sqrt(2); S] (Q h) + b`, the fixed rows next to a learned table `S` of width `output_small_size` | `Q` (`H` to `D + s`), `S`, `b` |
| `static_init` | `E' (Q h) + b`, where `E'` is a copy of `E` made when the model is built | `Q`, `E'`, `b` |
| `small_only` | `S (Q h) + b`, a learned table of width `output_small_size` alone: a learned output of rank `r = output_small_size` | `Q` (`H` to `r`), `S`, `b` |
| `tied` | `W h + b`, where `W` is the `V x H` table of the `learned` input: tied weights, one table for both layers | `b` (and `W`, counted as the input's) |

`Q` is `lm_head.proj`, `S` is `lm_head.small`, `E'` is `lm_head.rows_table` and `b` is `lm_head.bias`, one value per token. `Q` also sets the scale of the logits, so there is no separate temperature. The rows are used as stored, with their norms, unless `output_static_unit` scales them to length 1 (below). `static_small` computes `E (Q_E h) + S (Q_S h)`, the two parts of `Q h`, so it never builds the `V x (D + s)` table. `small_only` is the input's `small_only` on the output side. It separates the width `r` of the rows from whether they are fixed: `small_only` with `r = D` costs what `static` costs but learns its rows, and `static_init` learns them starting from the static rows. At `r = H`, `small_only` is no longer low-rank: it is the learned output written as the product of two matrices.

`tied` needs `input_embedding: learned`; the config refuses it with any other input. Its layer, `lm_head`, holds only the bias `b`: `output_table` returns the input's table `model.input_embedding.embedding.weight`, so the model saves one `V x H` table, an optimizer step moves both layers at once, and the model trains `V x H` parameters fewer than `learned` with `learned`. `output_cost()` counts `b` as its trained parameters.

`output_small_size` is required by `static_small` and `small_only` and must be 0 for the others. The bias `b` and the bias of `Q` are kept in every mode, as in `static`: the bias of `Q` only adds a per-token constant that `b` could also hold, and costs `D + s` values.

Initialization. Hidden states leave the Transformer through a LayerNorm (GPT-2's `ln_f`, the masked language model's `transform`), so each component has scale about 1 and `|h|` is about `sqrt(H)`. `W` and `Q` are drawn from normal(0, 0.02), so `learned` starts with logits of standard deviation `0.02 sqrt(H)`, 0.32 at `H = 256`. The static rows have median length 1, so `static` and `static_init` start at the same scale. `S` is drawn from a normal distribution with standard deviation `1 / sqrt(s)`, rows of expected length 1 like the static rows, so `small_only` starts there too. In `static_small` each half of a row carries half of that length: `forward` scales the static half by `1 / sqrt(2)` (it multiplies the `D` projected values, so the frozen table stays as it is and the cost is `D` multiplications per token), and `S` is drawn with standard deviation `1 / sqrt(2 s)`, so the whole row has expected length 1 like a static row. Measured at initialization (4 GPT-2 layers of width 256, `V` = 29,528, potion-base-8M rows, 8 x 128 random tokens), the logit standard deviation is 0.320 for `learned`, 0.315 for `static` and `static_init`, 0.323 / 0.324 / 0.320 for `small_only` at `r` = 64 / 128 / 256, and 0.321 for `static_small` with `s` = 64 (0.326 with a 64-wide output table); under `StaticLMForMaskedLM` with 4 BERT layers it is 0.313 to 0.321. Every mode is within 3% of `learned`. The loss at initialization is 10.32 to 10.37 in every mode, against ln V = 10.29. A table drawn from normal(0, 0.02) like an `nn.Embedding` would start `small_only` 3 to 6 times lower, so `S` is a plain parameter that `StaticLMHeadModel._init_weights` draws with its own scale. The same `_init_weights` zeroes `b`, so an output layer missing from a checkpoint, as when a saved body is loaded into a head model, starts as a new model's does. The trained rows `E'` of `static_init`, input or output, are copied from the table when the model is built with it. `from_pretrained` refuses a checkpoint that lacks them, because the model then has no table to copy them from (see [Hugging Face integration](#hugging-face-integration)). Not checked: DeepSpeed ZeRO-3, under which transformers skips `_init_weights` when it builds a model (`zero.Init`), so a model built from scratch there would not get these values; no shipped config uses ZeRO-3.

**A separate output table.** The output layers that read static rows (`static`, `static_small`, `static_init`) can score against a table other than the input's: `output_embedding_size` set in the config gives the output a table of that width. `static` and `static_small` read it, so the head models hold it as a second buffer, `output_static_table` `(V, output_embedding_size)`, saved and loaded like `static_table`, and never drawn by `_init_weights`. `static_init` copies its rows when the model is built and holds no second table. Without it, the output reads the input's `model.static_table`, and the state dict has no extra key. `staticlm train` reads the table from `output_static_model_name_or_path` (see [configuration.md](../guides/configuration.md)). The two static models must share one vocabulary: the tables must have the same number of rows, and the two tokenizers must give every token the same id, or `staticlm train` stops with the tokens that differ. The potion models (potion-base-8M, 4M and 2M: widths 256, 128 and 64) share one tokenizer, so `output_static_model_name_or_path: minishlab/potion-base-2M` gives the output 64-wide rows while the input keeps the 256-wide ones of potion-base-8M. `static_table_random_seed` replaces only the input table. An input table cut to a tokenizer (`tokenizer_name_or_path`) takes no separate output table.

**Rows of length 1.** With `output_static_unit: true`, `static` and `static_small` score against the fixed rows scaled to length 1, the rows the input `static_unit` reads: `static` computes `logits[v] = (Q h) . E[v] / max(|E[v]|, 1e-12) + b[v]`, and `static_small` puts these rows in place of `E` in `[E / sqrt(2); S]`. Only the rows are scaled: `Q h` is not, and no scale is learned besides `Q`. The head models scale the output table (the separate one when there is one) once, when the model is built or loaded, into the buffer `output_unit_table`, which `output_table` returns. Scaling in every forward pass would give the same logits but add a pass over the `V x D` table to each generated token. The buffer is not saved, so a checkpoint has the same keys with and without the option and loads either way. `load_state_dict` on the head model also scales the rows it loads, but changing a table in place, or loading weights into the body `model.model` alone, leaves the scaled rows as they were. `output_cost()` does not change; when the output shares the input's table, the scaled copy adds `V x D` values of memory. The config, and the head models when they are built, reject the option for `learned`, `static_init` and `small_only`, which learn their rows. Why it helps, as far as it is understood: a logit grows with the length of its row, and in the potion tables the rows of frequent tokens are short (median length 0.16 to 0.22 over the 100 most frequent tokens, against 1.0 over the whole table), so the fixed rows hold back the tokens a language model predicts most often. This is an inference, not a measurement. Measured with 4 GPT-2 layers of width 256, `input_embedding: static_small`, `output_embedding: static`, one potion table for both sides, one epoch over the 512-token blocks of one FineWeb file (10,752 steps of 128 blocks, tokenized by the former `staticlm-prepare`), AdamW at 3e-3 and the WSD schedule with a cosine decay (the shipped configs now decay linearly): the dev cross-entropy went from 5.114 to 4.624 to 4.629 with potion-base-8M (`D` = 256, 4 runs), from 5.465 to 4.857 with potion-base-4M (128, 1 run) and from 5.805 to 5.128 and 5.142 with potion-base-2M (64, 2 runs), against one run each without the option. No run diverged. The 4M and 2M runs and two of the 8M runs also started `b` from the log unigram frequencies, which made no difference at 8M (4.629 and 4.624 with it, 4.628 and 4.624 without). Cosine logits (`Q h` scaled to length 1 too, times a learned scale) did as well at 8M and slightly worse at 2M. `static_small` has not been trained with the option. `examples/config/model/lm_output_static_unit.json` is an example.

Cost of the output layer. `model.output_cost()` returns the trained parameters of `lm_head`, the frozen values of the static rows it scores against (shared with the input when there is no separate table) and the multiply-accumulates per position, `H x w + w x V` for an output layer whose rows have width `w` (`H x V` for `learned`); biases are not counted. `staticlm train` logs it next to the trainable parameter count. For `H` = 256 and `V` = 29,528, with `s` = 64:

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

A table width of 128 or 64 is a separate output table (potion-base-4M or 2M) or a static model of that width for both sides. The `static_init` table is the trained copy; the frozen table it started from is stored only when the input reads it, which with no separate output table is the input's own table.

Parameter counts for the Transformer of those configs (width 256, one layer) and the 29,528 x 256 table, measured from the built models. `num_parameters()` counts the trained parameters alone, because the static tables are buffers; the last column gives the values of the frozen table the model holds:

| `input_embedding` | `output_embedding` | `num_parameters()` | Frozen table |
|---|---|---|---|
| `learned` | `learned` | 16,069,208 | 0 |
| `static` | `learned` | 8,575,832 | 7,559,168 |
| `static_init` | `learned` | 16,135,000 | 0 |
| `learned` | `static` | 8,575,832 | 7,559,168 |
| `static` | `static` | 1,082,456 | 7,559,168 |
| `static_init` | `static` | 8,641,624 | 7,559,168 |

A `static_init` model stores the trained copy of the table, and the frozen table too only when the other side reads it (`static_init` with `static`).

## Masked language model

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/objectives-dark.svg">
    <img alt="Two models on the same static input embedding. StaticLMForCausalLM reads &quot;the cat sat on&quot; and predicts each next token, &quot;cat sat on mat&quot;; its attention is causal (lower triangular), and its Transformer is GPT-2 by default. StaticLMForMaskedLM reads &quot;the [MASK] sat on&quot; in both directions and predicts the masked token, &quot;cat&quot;; its trained body is a sentence encoder." src="../../_static/brand/diagrams/objectives-light.svg" width="830">
  </picture>
</p>

`StaticLMForMaskedLM` is the encoder made of the same parts as the language model, for a bidirectional Transformer in `text_config` (`bert`, `modernbert`, ...). Training masks a share of each block's tokens and scores each chosen position on its original token (see [training.md](../guides/training.md#masked-language-model)):

```
hidden = StaticLMModel(input_ids, attention_mask).last_hidden_state   # (B, T, H); every position reads every other
logits = lm_head(LayerNorm(GELU(dense(hidden))), E)                  # (B, T, V); see output_embedding
loss   = cross_entropy(logits[labels != -100], labels[labels != -100])   # transformers' ForMaskedLMLoss
```

`logits[:, t]` predicts token `t` itself, and the labels are not shifted. `forward` takes `input_ids`, `attention_mask`, `position_ids`, `labels` and further keyword arguments for `StaticLMModel` (which accepts the tokenizer's `token_type_ids` without reading them, and `document_ids` for packed rows), and returns a `MaskedLMOutput`. `input_embedding` and `output_embedding` are the choices of the language model, and the output layer is `lm_head` here too, so `use_muon` leaves a learned vocabulary matrix to the other optimizer in both models.

The dense layer, GELU and LayerNorm before `lm_head` (`transform`) follow the masked language model heads of transformers: BERT's `BertPredictionHeadTransform`, RoBERTa's `RobertaLMHead` and ModernBERT's `ModernBertPredictionHead` all put them there. With them, the hidden states that a sentence encoder pools need not be the input of the vocabulary scores themselves. Unlike those heads, the activation and the LayerNorm do not follow the Transformer's config: exact GELU and PyTorch's `eps=1e-5` for every `text_config`.

The trained body is the sentence encoder. `AutoModel.from_pretrained` on a masked language model checkpoint gives `StaticLMModel`, which sentence-transformers loads; see [training.md](../guides/training.md#use-as-a-sentence-encoder).

The input embedding treats `[MASK]` like any other token. `learned`, `static_small`, `small_only` and `static_init` give it a trained row (its own row, a learned 64-wide row next to the fixed one, or a trained copy of the static row). `static` and `static_unit` read its fixed static row, so a masked position enters the Transformer as `P E[mask]`, and only `P` learns to read it. In `minishlab/potion-base-8M` that row is short (norm 0.14, against a median of 1) and far from every ordinary token (largest cosine 0.38), but almost equal to the `[SEP]` row (cosine 0.999, distance 0.019). At initialization with `static`, the BERT layers receive `[MASK]` and `[SEP]` at the same position as vectors with cosine 0.9999 (0.987 with `static_small`). This matters only when the blocks contain `[SEP]`, which they do with `add_special_tokens: true` (the default; the shipped WikiText-103 configs set it to `false`): then a masked position looks almost like a document boundary. A short run did not separate the two: on wikitext-2 windows with `[SEP]` (1% of the tokens), one BERT layer of width 128 after 600 steps had a masked-token loss of 7.27 with the potion row and 7.24 with a random row of length 1 in its place, and 7.32 for both at the positions shown as `[MASK]` (one seed, early in training). All values in this paragraph are measured. For an encoder trained on `[SEP]`-separated documents, `static_small` and `static_init` avoid the question, because their mask row is trained.

## Registries

Each choice is a name looked up in a dict, so no other code branches on it. Both dicts are in `staticlm.models.static_lm.modeling_static_lm`:

- `INPUT_EMBEDDINGS: dict[str, InputSpec]`, with `InputSpec(table, build)`
- `OUTPUT_EMBEDDINGS: dict[str, OutputSpec]`, with `OutputSpec(table, small, build)`

`build` makes the module from the sizes, and `table` says how the mode uses its static table, as a `TableUse`:

| `TableUse` | The mode | The model | Modes |
|---|---|---|---|
| `READ` | reads the table's rows in `forward` | holds the table frozen and saves it | input `static`, `static_small`, `static_unit`; output `static`, `static_small` |
| `INIT` | trains its own copy of the rows, `rows_table` | copies the table into it when built, and does not hold the table | `static_init` |
| `NONE` | reads no static rows | does not hold the table | `learned`, `small_only` |

Everything else follows from the declaration. The body holds `static_table` when its input reads it, or when the output reads it and there is no separate output table; a head holds `output_static_table` when the output reads a separate table. A module gets the table in `forward` under `READ` and `None` otherwise. The config check takes from the registry which output modes take `output_small_size` (`small`), which can scale their rows with `output_static_unit` (`READ`) and which can have a separate output table (`READ` or `INIT`). The configs store the names as strings and reject a name that is not in the registry when the config is created. In training, the `model_type` of the model config JSON (`config_name`), or the `model_type` argument without one, picks the model (`static_lm`). To add an entry, see [extending.md](../guides/extending.md).

## Hugging Face integration

- `StaticLMConfig` (`model_type = "static_lm"`) is a `PreTrainedConfig`. `StaticLMConfig` holds `text_config` (a sub-config, as in transformers' multimodal models; `get_text_config()` returns it, and `generate` reads the Transformer's settings through it), `vocab_size` and `embedding_size` (the static table), `input_embedding`, `output_embedding`, `output_small_size`, `output_embedding_size` (the width of a separate output table, `null` for none), `output_static_unit` (the fixed output rows scaled to length 1), and a record of where the tables came from that `from_model2vec` (and so `staticlm train`) fills in: `static_model_id`, the Hub repository, or `null` for a local directory (its path is not recorded, so that a saved or pushed config shows no path of the machine that built the model); `static_model_revision`, the commit the requested revision resolved to; `static_model_sha256`, the SHA-256 of the `model.safetensors` read, which is the digest the Hub shows and identifies a local table; `static_table_random_seed`, the seed of the random-table control; `static_table_rows`, the table's full row count when the model holds only its first `vocab_size` rows (trained with `tokenizer_name_or_path`, a tokenizer whose tokens are the first of the table's own), `null` otherwise; and the same three `output_static_model_*` fields for a separate output table. A config with the keys of earlier versions, `static_model_name_or_path` or `output_static_model_name_or_path`, is refused. Transformer fields such as `num_hidden_layers` belong in `text_config`; given at the top level, the config is rejected.
- `import staticlm` registers the config with `AutoConfig`. `StaticLMModel` is registered with `AutoModel`, `StaticLMForCausalLM` with `AutoModelForCausalLM` and `StaticLMForMaskedLM` with `AutoModelForMaskedLM`, so `AutoModel.from_pretrained` on a checkpoint of either gives the headless model, as sentence-transformers expects. `staticlm eval` loads every model through `AutoModelForCausalLM`.
- A model keeps the static table that its modes read as the persistent buffer `static_table`, and a language model head that reads a separate output table also `output_static_table`; every buffer whose name ends in `static_table` is such a table. A buffer is saved with the weights but is not a parameter, so no optimizer trains it, `num_parameters()` does not count it, and neither DDP nor DeepSpeed broadcasts it, at every step or when wrapping the model (`_ddp_params_and_buffers_to_ignore`). `StaticLMTrainer.train` instead checks once, at the start of a distributed run, that every process holds the same tables, and stops with a `ValueError` if one differs, as when a node has another revision of the static model in its cache. A model whose modes read no table (`learned` with `learned`, say) holds none: its `static_table` is `None`, as is the `output_static_table` of a head without a separate output table. `save_pretrained` writes `config.json` and `model.safetensors`, the tables included, so loading never downloads a table again. `from_pretrained` restores the exact logits. It refuses a checkpoint that lacks a table the model holds, which would otherwise stay all zero, and one that lacks the trained rows `rows_table` of a `static_init` mode, such as a `static` checkpoint loaded with `input_embedding='static_init'`: the model fills those rows from the table only when it is built with one. To start a `static_init` model from a trained `static` one, build it from the table and load the other's weights; `strict=False` skips the frozen table the `static_init` model does not hold, and leaves the rows as they were built:

  ```python
  config = StaticLMConfig.from_dict(static.config.to_dict() | {'input_embedding': 'static_init'})
  model = StaticLMForCausalLM(config, static.static_table)
  model.load_state_dict(static.state_dict(), strict=False)
  ```

  A new `static_init` model that starts from a model2vec model rather than a trained one is `StaticLMForCausalLM.from_model2vec(name, input_embedding='static_init')`.
- `staticlm train` saves the static model's tokenizer next to the model; when you build a model yourself, save it with `tokenizer.save_pretrained(path)`. `AutoTokenizer.from_pretrained(path)` reads it back with its special-token ids, `[PAD]` 0, `[CLS]` 2, `[SEP]` 3 and `[MASK]` 4 for `minishlab/potion-base-8M`.
- The language model's Transformer keeps its own initialization (GPT-2: normal(0, 0.02), with the output projections of each layer scaled down by the depth). The layers StaticLM adds get the transformers default: normal(0, 0.02) for matrices and tables, zero biases. The learned table `S` of the `static_small` and `small_only` output layers is the exception, drawn with standard deviation `1 / sqrt(s)` (see [Language model](#language-model)).
- `attn_implementation` (`sdpa`, the default, `eager`, or `flash_attention_2` with the `flash-attn` package) reaches the Transformer; see [Attention kernel](../guides/training.md#attention-kernel). Flex attention and Hub kernels are refused. Activation checkpointing is transformers' own.

## Package layout

```
src/staticlm/
  models/
    static_lm/  configuration_static_lm.py, modeling_static_lm.py (TableUse, the registries and their modules,
                StaticLMPreTrainedModel, StaticLMModel, StaticLMForCausalLM, StaticLMForMaskedLM)
  static_table.py
  data.py       datasets.load_dataset, tokenize, group_texts into blocks
  data_collator.py, parquet.py, trainer.py, training_args.py, optimization.py, evaluation.py
  model_card.py, model_card_template.md   the Hub model card that save_pretrained writes
  generator.py  StaticLMGenerator and the backend registry GENERATION_BACKENDS
  backend/      onnx.py (export_onnx_model and the onnx backend)
  cli/          __init__.py (the staticlm command, staticlm schema), arguments.py, train.py (staticlm train),
                evaluate.py (staticlm eval)
```
