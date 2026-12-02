# Architecture

staticlm has one main model and two research models. The language model (`StaticLMForCausalLM`) is a Hugging Face Transformer (GPT-2 unless its config names another) fed with a learned or a fixed static input embedding, and predicts each token of a long block of text from the tokens before it. The masked language model (`StaticLMForMaskedLM`) puts the same input embedding in front of a bidirectional Transformer (BERT, ModernBERT) and predicts masked tokens; its trained body is a sentence encoder. The research models are in `staticlm.experimental`. The ReScan decoder (`ReScanDecoder`) decodes a sentence from its *sentence vector*, the sum of the static (model2vec) embeddings of its tokens. The two-stage language model (`SpanLM`) first predicts a vector for each span of the next few tokens, then emits the span's tokens from it. This page describes the data shapes and the models. For how to train them, see [training.md](training.md).

## Data shapes

| Name | Shape | Meaning |
|---|---|---|
| static table `E` | `(V, D)` | One row per token, scaled so the median row norm is 1. Stored in the model as the frozen parameter `static_table` (`requires_grad=False`, never trained) and saved with the weights. In the dtype of the rest of the model: float32 as built, or the `dtype` given to `from_pretrained`. |
| `input_ids` | `(B, T)` long | The sentence to reconstruct (the targets). |
| `labels` | `(B, T)` long | Usually equal to `input_ids`. `-100` is ignored by the loss. |
| sentence vector `z` | `(B, D)` float32 | `E[input_ids].sum(1)` by default. You can pass your own as `sentence_embedding`. |
| `logits` | `(B, T, V)` | `logits[:, t]` predicts token `t` (the research models; the language model predicts token `t + 1`). |

A training batch is `{"input_ids": (B, T), "labels": (B, T)}`. The model builds `z` itself, so the data pipeline does not need to know about the table.

## Forward pass

```
shifted   = [BOS, x_0, ..., x_{T-2}]                     # BOS is id V, an extra embedding row
hidden_t  = token_embedding(shifted_t)
          + conditioning(z, E[x])_t                      # (B, T, H), uses only x_{<t}
          + offset_embedding_t                           # learned per-position vector
logits    = lm_head(backbone(hidden))
loss      = cross_entropy(logits.float(), labels)
```

Position `t` sees `z`, the tokens before `t`, and nothing after. `tests/staticlm/experimental/rescan/test_modeling_rescan.py` checks this for every backbone and conditioning.

`generate(sentence_embedding, num_tokens)` decodes greedily. It runs one full forward pass per token, which is cheap at the sentence lengths used here (32 tokens). It is not `transformers`' `GenerationMixin.generate`: `forward` scores token `t` at position `t` with an implicit BOS, while `GenerationMixin` reads the next token from the last position, needs a prompt, and gets its speed from a KV cache this model does not have.

## Conditioning

The conditioning module decides how `z` enters the decoder. It receives `z` and the static rows of the targets `E[x]` and returns one vector per position.

| Name | Vector at position `t` | Role |
|---|---|---|
| `raw` | `W_c z` | Same vector everywhere. Baseline. |
| `show_rows` | `W_c z + W_r E[x_{t-1}]` | The decoder sees which rows were emitted but must subtract them itself. Control. |
| `residual` | `W_c (z - sum_{i<t} E[x_i])` | The part of `z` that the emitted tokens do not explain yet. Proposed method. |

`W_c` is `conditioning.sentence_proj` and `W_r` is `conditioning.row_proj`, both without bias. For `show_rows` the row at position 0 is zero.

## Backbones of the research models

| Name | Module | Notes |
|---|---|---|
| `transformer` | `TransformerBackbone` | Pre-LayerNorm blocks (4 heads, 4x GELU MLP), learned position embedding, final LayerNorm. With `num_hidden_layers: 0` it is only the final LayerNorm and has no position embedding. |
| `gru`, `lstm` | `RecurrentBackbone` | Unidirectional, `num_hidden_layers >= 1`, final LayerNorm. Runs in float32 even under bf16 autocast, because cuDNN has no bf16 RNN kernels. |

### Why the blocks are written here

The Transformer block (`CausalSelfAttention`, `TransformerLayer`) is about 40 lines of staticlm code instead of `nn.TransformerEncoderLayer` or a transformers model. Its parameters map one to one onto the prototype's (`att.qkv` to `attn.qkv`, `n1` to `norm1`, and so on; see [reproduce.md](reproduce.md)), which is what lets `check_prelim_parity.py` load prototype weights and match its logits within 1e-5. `nn.TransformerEncoderLayer` names and splits the projections differently and switches to a fused kernel in eval mode, which would change both the state dict keys and the numerics. The attention itself is PyTorch's `F.scaled_dot_product_attention`, and the recurrent backbones are `nn.GRU` / `nn.LSTM`. The language model has no stored prototype reference and uses a transformers model instead (next section).

## Language model

`StaticLMForCausalLM` is an ordinary causal language model, the preliminary experiment's direct model. It reads `{"input_ids": (B, T), "labels": (B, T)}` over long blocks (512 tokens in the shipped configs) with no sentence vector. Its Transformer is a transformers model built from the config's `text_config` and fed through `inputs_embeds`:

```{image} /_static/brand/diagrams/overview-light.svg
:alt: A token, "cat", is looked up as one row of the frozen static table (static_table). The row becomes the input embedding, passes through the trained Transformer (text_model), and the output layer (lm_head) scores every token against the table to choose the next token, "sat". Shown with input_embedding and output_embedding set to static.
:class: only-light
```

```{image} /_static/brand/diagrams/overview-dark.svg
:alt: A token, "cat", is looked up as one row of the frozen static table (static_table). The row becomes the input embedding, passes through the trained Transformer (text_model), and the output layer (lm_head) scores every token against the table to choose the next token, "sat". Shown with input_embedding and output_embedding set to static.
:class: only-dark
```

```
inputs_embeds = input_embedding(input_ids, E)            # (B, T, H)
hidden        = AutoModel.from_config(text_config)(inputs_embeds=inputs_embeds, attention_mask=...).last_hidden_state
logits        = lm_head(hidden, E)                       # see output_embedding
loss          = cross_entropy(logits[:, :-1], labels[:, 1:])   # transformers' ForCausalLMLoss shifts the labels
```

`logits[:, t]` predicts token `t + 1`, as in every transformers causal language model, so the first token of a block is read but not scored. There is no BOS position. `forward` takes `input_ids`, `attention_mask`, `cache`, `use_cache`, `labels` and further keyword arguments for the Transformer, and returns a `CausalLMOutputWithPast`. For packed rows, `document_ids` replace `attention_mask` and `position_ids` (see [training.md](training.md#packing)).

`text_config` is any transformers config whose model accepts `inputs_embeds`. The default is a GPT-2 with the shape of the preliminary experiment's model: one pre-LayerNorm layer of width 256 with 4 heads, an exact-GELU MLP of width 1,024, learned position embeddings for 512 positions, and no dropout (`DEFAULT_TEXT_CONFIG` in `configuration_static_lm.py`). A `text_config` dict must name its `model_type`, and must state every dropout field (`*dropout*`, `*_pdrop`) whose default for that type is not 0, so that a dict never trains with a library's dropout by accident: GPT-2 and BERT default to 0.1, so their dicts state each rate (0.0 for none). Whether attention is causal follows from the model type: `gpt2` or `llama` is causal, `bert` attends both ways, and staticlm has no switch for it. A bidirectional Transformer (for example `bert` without `is_decoder: true`) belongs in [`StaticLMForMaskedLM`](#masked-language-model). Under `StaticLMForCausalLM` it sees the token each position is scored on, so its loss drops toward zero (0.02 after 300 steps on random tokens, where chance is ln 50 = 3.9; measured) and the model is not a language model. `StaticLMForCausalLM` logs a warning when an attention module of its Transformer declares `is_causal = False`, but does not refuse the model: transformers has no config field that tells the two apart (`is_decoder` is `False` for the causal GPT-NeoX and absent from the bidirectional ModernBERT), and a Transformer need not define `is_causal`. `StaticLMModel` removes the Transformer's own token table (`set_input_embeddings(None)`), because the input embedding replaces it. It also builds the Transformer without its pooling layer when the class takes `add_pooling_layer` (BERT, RoBERTa): nothing reads the pooler's output, so it would be a trained parameter without a gradient, which DDP rejects.

The model is two classes, named as in transformers. `StaticLMModel` is the model without the output layer: the static table, `input_embedding` and the Transformer `text_model`. It returns a `BaseModelOutputWithPast` with `last_hidden_state` `(B, T, H)`. `StaticLMForCausalLM` holds it as `model` and adds `lm_head`, so the parameters of the first are named `model.*` in the second, and `StaticLMModel.from_pretrained` loads the body of a language model checkpoint. `StaticLMForMaskedLM` is built on `StaticLMModel` in the same way, and so can another head (see [extending.md](extending.md)).

`StaticLMForCausalLM` inherits transformers' `GenerationMixin`, so `model.generate(input_ids, max_new_tokens=..., do_sample=..., temperature=...)` continues a prompt and reuses the Transformer's key and value cache between steps. The tokens with and without the cache are the same. A prompt plus the new tokens must fit in the Transformer's positions (`n_positions` for GPT-2). With `do_sample=True`, transformers keeps only the 50 most likely tokens unless `top_k=0` is passed; `staticlm-eval` passes `top_k=0`, so each token is drawn from the full softmax at the temperature, as in the prototype's `flow.py`. The generation config has no end-of-sequence token, so `generate` always adds `max_new_tokens` tokens. Build a prompt with `add_special_tokens=False`: with the default, the tokenizer ends it with `[SEP]`, which in the training data starts a new document.

`input_embedding` decides what a token read at a position becomes. This is the axis of experiment C.

```{image} /_static/brand/diagrams/embeddings-light.svg
:alt: The modes of input_embedding and output_embedding, with frozen parts in grey and trained parts in dark. Input: learned trains a row per token; static reads the frozen table E through a learned projection P; static_small puts a small learned table S next to E. Output: learned trains a V x H matrix W; small_only is low rank, a learned map Q followed by a narrow learned table S; static scores against the frozen table E through Q; static_small adds a small learned correction S to E.
:class: only-light
```

```{image} /_static/brand/diagrams/embeddings-dark.svg
:alt: The modes of input_embedding and output_embedding, with frozen parts in grey and trained parts in dark. Input: learned trains a row per token; static reads the frozen table E through a learned projection P; static_small puts a small learned table S next to E. Output: learned trains a V x H matrix W; small_only is low rank, a learned map Q followed by a narrow learned table S; static scores against the frozen table E through Q; static_small adds a small learned correction S to E.
:class: only-dark
```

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

`Q` is `lm_head.proj`, `S` is `lm_head.small`, `E'` is `lm_head.rows_table` and `b` is `lm_head.bias`, one value per token. `Q` also sets the scale of the logits, so there is no separate temperature. The rows are used as stored, with their norms, unless `output_static_unit` scales them to length 1 (below). `static_small` computes `E (Q_E h) + S (Q_S h)`, the two parts of `Q h`, so it never builds the `V x (D + s)` table. `small_only` is the input's `small_only` on the output side. It separates the width `r` of the rows from whether they are fixed: `small_only` with `r = D` costs what `static` costs but learns its rows, and `static_init` learns them starting from the static rows. At `r = H`, `small_only` is no longer low-rank: it is the learned output written as the product of two matrices.

`output_small_size` is required by `static_small` and `small_only` and must be 0 for the others. The bias `b` and the bias of `Q` are kept in every mode, as in `static`: the bias of `Q` only adds a per-token constant that `b` could also hold, and costs `D + s` values.

Initialization. Hidden states leave the Transformer through a LayerNorm (GPT-2's `ln_f`, the masked language model's `transform`), so each component has scale about 1 and `|h|` is about `sqrt(H)`. `W` and `Q` are drawn from normal(0, 0.02), so `learned` starts with logits of standard deviation `0.02 sqrt(H)`, 0.32 at `H = 256`. The static rows have median length 1, so `static` and `static_init` start at the same scale. `S` is drawn from a normal distribution with standard deviation `1 / sqrt(s)`, rows of expected length 1 like the static rows, so `small_only` starts there too. In `static_small` each half of a row carries half of that length: `forward` scales the static half by `1 / sqrt(2)` (it multiplies the `D` projected values, so the frozen table stays as it is and the cost is `D` multiplications per token), and `S` is drawn with standard deviation `1 / sqrt(2 s)`, so the whole row has expected length 1 like a static row. Measured at initialization (4 GPT-2 layers of width 256, `V` = 29,528, potion-base-8M rows, 8 x 128 random tokens), the logit standard deviation is 0.320 for `learned`, 0.315 for `static` and `static_init`, 0.323 / 0.324 / 0.320 for `small_only` at `r` = 64 / 128 / 256, and 0.321 for `static_small` with `s` = 64 (0.326 with a 64-wide output table); under `StaticLMForMaskedLM` with 4 BERT layers it is 0.313 to 0.321. Every mode is within 3% of `learned`. The loss at initialization is 10.32 to 10.37 in every mode, against ln V = 10.29. A table drawn from normal(0, 0.02) like an `nn.Embedding` would start `small_only` 3 to 6 times lower, so `S` is a plain parameter that `StaticLMHeadModel._init_weights` draws with its own scale. The same `_init_weights` copies the static rows into `E'` and zeroes `b`, so an output layer missing from a checkpoint, as when a saved body is loaded into a head model, starts as a new model's does. `StaticLMModel._init_weights` likewise copies the static rows into the trained rows of the `static_init` input. Not checked: DeepSpeed ZeRO-3, under which transformers skips `_init_weights` when it builds a model (`zero.Init`), so a model built from scratch there would not get these values; no shipped config uses ZeRO-3.

**A separate output table.** The output layers that read static rows (`static`, `static_small`, `static_init`) can score against a table other than the input's: `output_embedding_size` set in the config makes the head models hold a second frozen parameter, `output_static_table` `(V, output_embedding_size)`, saved, loaded and frozen again after loading like `static_table`, and never drawn by `_init_weights`. Without it, the output reads the input's `model.static_table`, and the state dict has no extra key. `staticlm-train` reads the table from `output_static_model_name_or_path` (see [configuration.md](configuration.md)). The two static models must share one vocabulary: the tables must have the same number of rows, and the two tokenizers must give every token the same id, or `staticlm-train` stops with the tokens that differ. The potion models (potion-base-8M, 4M and 2M: widths 256, 128 and 64) share one tokenizer, so `output_static_model_name_or_path: minishlab/potion-base-2M` gives the output 64-wide rows while the input keeps the 256-wide ones of potion-base-8M. `static_table_random_seed` replaces only the input table.

**Rows of length 1.** With `output_static_unit: true`, `static` and `static_small` score against the fixed rows scaled to length 1, the rows the input `static_unit` reads: `static` computes `logits[v] = (Q h) . E[v] / max(|E[v]|, 1e-12) + b[v]`, and `static_small` puts these rows in place of `E` in `[E / sqrt(2); S]`. Only the rows are scaled: `Q h` is not, and no scale is learned besides `Q`. The head models scale the output table (the separate one when there is one) once, when the model is built or loaded, into the buffer `output_unit_table`, which `output_table` returns. Scaling in every forward pass would give the same logits but add a pass over the `V x D` table to each generated token. The buffer is not saved, so a checkpoint has the same keys with and without the option and loads either way. `load_state_dict` on the head model also scales the rows it loads, but changing a table in place, or loading weights into the body `model.model` alone, leaves the scaled rows as they were. `output_cost()` does not change; when the output shares the input's table, the scaled copy adds `V x D` values of memory. The config, and the head models when they are built, reject the option for `learned`, `static_init` and `small_only`, which learn their rows. Why it helps, as far as it is understood: a logit grows with the length of its row, and in the potion tables the rows of frequent tokens are short (median length 0.16 to 0.22 over the 100 most frequent tokens, against 1.0 over the whole table), so the fixed rows hold back the tokens a language model predicts most often. This is an inference, not a measurement. Measured with 4 GPT-2 layers of width 256, `input_embedding: static_small`, `output_embedding: static`, one potion table for both sides, one epoch over the 512-token blocks of one FineWeb file (10,752 steps of 128 blocks, tokenized by the former `staticlm-prepare`), AdamW at 3e-3 and the WSD schedule with a cosine decay (the shipped configs now decay linearly): the dev cross-entropy went from 5.114 to 4.624 to 4.629 with potion-base-8M (`D` = 256, 4 runs), from 5.465 to 4.857 with potion-base-4M (128, 1 run) and from 5.805 to 5.128 and 5.142 with potion-base-2M (64, 2 runs), against one run each without the option. No run diverged. The 4M and 2M runs and two of the 8M runs also started `b` from the log unigram frequencies, which made no difference at 8M (4.629 and 4.624 with it, 4.628 and 4.624 without). Cosine logits (`Q h` scaled to length 1 too, times a learned scale) did as well at 8M and slightly worse at 2M. `static_small` has not been trained with the option. `config/model/lm_output_static_unit.json` is an example.

Cost of the output layer. `model.output_cost()` returns the trained parameters of `lm_head`, the frozen values of the static rows it scores against (shared with the input when there is no separate table) and the multiply-accumulates per position, `H x w + w x V` for an output layer whose rows have width `w` (`H x V` for `learned`); biases are not counted. `staticlm-train` logs it next to the trainable parameter count. For `H` = 256 and `V` = 29,528, with `s` = 64:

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

A table width of 128 or 64 is a separate output table (potion-base-4M or 2M) or a static model of that width for both sides. The `static_init` table is the trained copy; the frozen table it started from is stored as well.

Trained and total parameter counts for the default Transformer (width 256, one layer) and the 29,528 x 256 table (measured from the built models; the total includes the frozen table, 7,559,168 values):

| `input_embedding` | `output_embedding` | Trained | Total |
|---|---|---|---|
| `learned` | `learned` | 16,069,208 | 23,628,376 |
| `static` | `learned` | 8,575,832 | 16,135,000 |
| `static_init` | `learned` | 16,135,000 | 23,694,168 |
| `learned` | `static` | 8,575,832 | 16,135,000 |
| `static` | `static` | 1,082,456 | 8,641,624 |
| `static_init` | `static` | 8,641,624 | 16,200,792 |

The GPT-2 layer has the same parameters as the prototype's block. Each count is 256 lower than before the Transformer was taken from transformers: there is no BOS row or vector any more (`static_small` and `small_only` also lose the 64-wide BOS row of the small table).

A `static_init` model stores the table twice, the frozen one and the trained copy.

## Masked language model

`StaticLMForMaskedLM` is the encoder made of the same parts as the language model, for a bidirectional Transformer in `text_config` (`bert`, `modernbert`, ...). Training masks a share of each block's tokens and scores each chosen position on its original token (see [training.md](training.md#masked-language-model)):

```{image} /_static/brand/diagrams/objectives-light.svg
:alt: Two models on the same static input embedding. StaticLMForCausalLM reads "the cat sat on" and predicts each next token, "cat sat on mat"; its attention is causal (lower triangular), and its Transformer is GPT-2 by default. StaticLMForMaskedLM reads "the [MASK] sat on" in both directions and predicts the masked token, "cat"; its trained body is a sentence encoder.
:class: only-light
```

```{image} /_static/brand/diagrams/objectives-dark.svg
:alt: Two models on the same static input embedding. StaticLMForCausalLM reads "the cat sat on" and predicts each next token, "cat sat on mat"; its attention is causal (lower triangular), and its Transformer is GPT-2 by default. StaticLMForMaskedLM reads "the [MASK] sat on" in both directions and predicts the masked token, "cat"; its trained body is a sentence encoder.
:class: only-dark
```

```
hidden = StaticLMModel(input_ids, attention_mask).last_hidden_state   # (B, T, H); every position reads every other
logits = lm_head(LayerNorm(GELU(dense(hidden))), E)                  # (B, T, V); see output_embedding
loss   = cross_entropy(logits[labels != -100], labels[labels != -100])   # transformers' ForMaskedLMLoss
```

`logits[:, t]` predicts token `t` itself, and the labels are not shifted. `forward` takes `input_ids`, `attention_mask`, `position_ids`, `labels` and further keyword arguments for `StaticLMModel` (which accepts the tokenizer's `token_type_ids` without reading them, and `document_ids` for packed rows), and returns a `MaskedLMOutput`. `input_embedding` and `output_embedding` are the choices of the language model, and the output layer is `lm_head` here too, so `use_muon` leaves a learned vocabulary matrix to the other optimizer in both models.

The dense layer, GELU and LayerNorm before `lm_head` (`transform`) follow the masked language model heads of transformers: BERT's `BertPredictionHeadTransform`, RoBERTa's `RobertaLMHead` and ModernBERT's `ModernBertPredictionHead` all put them there. With them, the hidden states that a sentence encoder pools need not be the input of the vocabulary scores themselves. Unlike those heads, the activation and the LayerNorm do not follow the Transformer's config: exact GELU and PyTorch's `eps=1e-5` for every `text_config`.

The trained body is the sentence encoder. `AutoModel.from_pretrained` on a masked language model checkpoint gives `StaticLMModel`, which sentence-transformers loads; see [training.md](training.md#use-as-a-sentence-encoder).

The input embedding treats `[MASK]` like any other token. `learned`, `static_small`, `small_only` and `static_init` give it a trained row (its own row, a learned 64-wide row next to the fixed one, or a trained copy of the static row). `static` and `static_unit` read its fixed static row, so a masked position enters the Transformer as `P E[mask]`, and only `P` learns to read it. In `minishlab/potion-base-8M` that row is short (norm 0.14, against a median of 1) and far from every ordinary token (largest cosine 0.38), but almost equal to the `[SEP]` row (cosine 0.999, distance 0.019). At initialization with `static`, the BERT layers receive `[MASK]` and `[SEP]` at the same position as vectors with cosine 0.9999 (0.987 with `static_small`). This matters only when the blocks contain `[SEP]`, which they do with `add_special_tokens: true` (the default; the shipped WikiText-103 configs set it to `false`): then a masked position looks almost like a document boundary. A short run did not separate the two: on wikitext-2 windows with `[SEP]` (1% of the tokens), one BERT layer of width 128 after 600 steps had a masked-token loss of 7.27 with the potion row and 7.24 with a random row of length 1 in its place, and 7.32 for both at the positions shown as `[MASK]` (one seed, early in training). All values in this paragraph are measured. For an encoder trained on `[SEP]`-separated documents, `static_small` and `static_init` avoid the question, because their mask row is trained.

## Two-stage language model

`SpanLM` is experiment A of the preliminary study (`sd.py --mode span` and `--mode planner`). The block is cut into spans of `K = span_length` tokens (8 in the shipped config). A planner predicts a vector for each span from the spans before it, and a realizer emits the span's tokens given that vector.

| Name | Shape | Meaning |
|---|---|---|
| content vector `c_s` | `(B, S, D)` | `sum_k E[x_{s,k}]`, the sum of the span's static rows |
| order vector `o_s` | `(B, S, D)` | `sum_k gamma^k E[x_{s,k}] / norm(E[x_{s,k}])`, which also carries the order |
| span vector `z_s` | `(B, S, D)` or `(B, S, 2D)` | `c_s` (`target: content`) or `[c_s; o_s]` (`target: content_order`) |

The planner (`SpanPlanner`) summarizes every span (its content and order vectors, the reversed order vector, and the small learned embeddings of its tokens, summed and of its last 4 tokens), shifts the summaries right behind a learned BOS vector, runs a `TransformerBackbone` over spans, and `plan_head` turns each output into a predicted span vector. Span `s` sees spans `0 .. s-1` only.

The realizer is a causal Transformer over the whole block whose input at each position adds the span vector of its span, projected as in the decoder: `content_conditioning` is the decoder's `raw` or `residual` module applied within the span, the order part has its own projection (with `residual`, scaled per offset by a learned `exp(log_scale[k])`, initialized to `gamma^-k`), and `offset_embedding` marks the position inside the span.

`plan` decides which span vector the realizer gets and how the planner learns:

| `plan` | Realizer reads | Loss |
|---|---|---|
| `joint` | the prediction | cross-entropy + `plan_loss_weight` x regression, both reaching the planner |
| `detach` | the prediction, detached | the same, but only the regression reaches the planner |
| `free` | the prediction, a free latent | cross-entropy |
| `oracle` | the true span vector (no planner), with `plan_noise` during training | cross-entropy |
| `flow` | the true span vector, with `plan_noise` during training | cross-entropy + `plan_loss_weight` x flow-matching loss of the flow head |

The regression loss is the squared error summed over each half of the vector and averaged over spans. `planner_only: true` drops the realizer and trains the planner on the regression loss alone (`sd.py --mode planner`). With `plan: flow` (experiment B, the prototype's `flow.py`), `FlowHead` learns to sample the span vector instead of predicting it. The vector is standardized with `flow.code_mean` and `flow.code_std`, which `fit_to_data` sets from 256 training blocks before training (drawn with `seed`) and which are saved with the weights. A path `z_t = (1 - t) noise + t z` runs from Gaussian noise to the standardized vector, and a residual MLP (4 blocks of width 1,024) predicts its velocity `z - noise` from `z_t`, the planner context and sinusoidal features of `t`. `generate(prompt, num_spans, flow_steps)` samples each next span vector with Euler steps and decodes the span greedily; `decode_spans` decodes given vectors. `flow_unconditional: true` gives the head no context (no planner), the baseline for its loss.

With `plan: oracle` or `flow`, a position sees the span vector of its own span, which holds the span's later tokens: that is the point of the oracle runs, so only predicted plans keep the model causal. Generation with `flow` reads only sampled vectors and earlier tokens.

## Registries

Each choice is a name looked up in a dict, so no other code branches on it.

- `staticlm.models.input_embeddings.INPUT_EMBEDDINGS: dict[InputEmbedding, factory]`
- `staticlm.models.output_embeddings.OUTPUT_EMBEDDINGS: dict[OutputEmbedding, factory]`
- `staticlm.experimental.rescan.conditioning.CONDITIONINGS: dict[Conditioning, type[nn.Module]]`
- `staticlm.experimental.backbones.BACKBONES: dict[Backbone, factory]`

`InputEmbedding`, `OutputEmbedding`, `Conditioning` and `Backbone` are `StrEnum`s. The configs store their string values and reject unknown ones when the config is created. In training, the `model_type` of the model config JSON (`config_name`), or the `model_type` argument without one, picks the model (`rescan`, `static_lm` or `span_lm`), and each one has its own config fields. To add an entry, see [extending.md](extending.md).

## Hugging Face integration

- `StaticLMConfig` (`model_type = "static_lm"`), `ReScanConfig` (`"rescan"`) and `SpanLMConfig` (`"span_lm"`) are `PreTrainedConfig`s. `StaticLMConfig` holds `text_config` (a sub-config, as in transformers' multimodal models; `get_text_config()` returns it, and `generate` reads the Transformer's settings through it), `vocab_size` and `embedding_size` (the static table), `input_embedding`, `output_embedding`, `output_small_size`, `output_embedding_size` (the width of a separate output table, `null` for none), `output_static_unit` (the fixed output rows scaled to length 1), and `static_model_name_or_path`, `static_model_revision`, `output_static_model_name_or_path` and `output_static_model_revision`, a record of where the tables came from that `staticlm-train` fills in. Transformer fields such as `num_hidden_layers` belong in `text_config`; given at the top level, the config is rejected.
- `import staticlm` registers the configs with `AutoConfig`. `StaticLMModel` is registered with `AutoModel`, `StaticLMForCausalLM` with `AutoModelForCausalLM` and `StaticLMForMaskedLM` with `AutoModelForMaskedLM`, so `AutoModel.from_pretrained` on a checkpoint of either gives the headless model, as sentence-transformers expects. `ReScanDecoder` and `SpanLM` are registered with both `AutoModel` and `AutoModelForCausalLM`. `staticlm-eval` loads every model through `AutoModelForCausalLM`.
- Every model keeps the static table as the frozen parameter `static_table` (`StaticTablePreTrainedModel` in `models/modeling_utils.py`), and a language model head with a separate output table also `output_static_table`; every parameter whose name ends in `static_table` is such a table. `save_pretrained` writes `config.json` and `model.safetensors`, the table included, so loading never downloads the table again. `from_pretrained` restores the exact logits and keeps the table frozen: transformers' loader rebuilds every loaded parameter as trainable, so `from_pretrained` sets `requires_grad=False` on the tables again. The table stays a parameter rather than a buffer because DeepSpeed AutoTP's consolidated save (0.20.x) gathers parameters only.
- `staticlm-train` saves the static model's tokenizer next to the model; when you build a model yourself, save it with `tokenizer.save_pretrained(path)`. `AutoTokenizer.from_pretrained(path)` reads it back with its special-token ids, `[PAD]` 0, `[CLS]` 2, `[SEP]` 3 and `[MASK]` 4 for `minishlab/potion-base-8M`.
- The language model's Transformer keeps its own initialization (GPT-2: normal(0, 0.02), with the output projections of each layer scaled down by the depth). The layers staticlm adds get the transformers default: normal(0, 0.02) for matrices and tables, zero biases. The learned table `S` of the `static_small` and `small_only` output layers is the exception, drawn with standard deviation `1 / sqrt(s)` (see [Language model](#language-model)). The research models keep PyTorch's default initialization (`reset_parameters`), which their reference experiments were trained with.
- `attn_implementation` (`sdpa`, the default, or `eager`) reaches the Transformer. Flash and flex attention are refused until they have been checked with a Transformer that supports them. Activation checkpointing is transformers' own.

## Package layout

```
src/staticlm/
  models/       input_embeddings.py, output_embeddings.py, static_table.py, modeling_utils.py (shared parts)
    static_lm/  configuration_static_lm.py, modeling_static_lm.py (StaticLMPreTrainedModel, StaticLMModel,
                StaticLMForCausalLM, StaticLMForMaskedLM)
  experimental/ research models, registered on `import staticlm` but not exported from `staticlm`
    base.py     their base class (initialization, activation checkpointing check)
    backbones.py their own Transformer and recurrent blocks
    rescan/     configuration_rescan.py, modeling_rescan.py, conditioning.py
    span_lm/    configuration_span_lm.py, modeling_span_lm.py
    evaluation.py their staticlm-eval metrics
  data/         language_modeling.py (datasets.load_dataset, tokenize, group_texts into blocks), packing.py
  train/        arguments.py, distributed.py, optimizers.py, schedulers.py, trainer.py, run.py
  eval/         arguments.py, metrics.py, run.py
```
