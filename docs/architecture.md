# Architecture

staticlm has two kinds of model. The ReScan decoder (`ReScanDecoder`) decodes a sentence from its *sentence vector*, the sum of the static (model2vec) embeddings of its tokens. The language model (`StaticLM`) predicts each token of a long window from the tokens before it, with a learned or a fixed static input embedding. This page describes the data shapes and the models. For how to train them, see [training.md](training.md).

## Data shapes

| Name | Shape | Meaning |
|---|---|---|
| static table `E` | `(V, D)` float32 | One row per token, scaled so the median row norm is 1. Stored in the model as the frozen parameter `static_table` (`requires_grad=False`, never trained) and saved with the weights. |
| `input_ids` | `(B, T)` long | The sentence to reconstruct (the targets). |
| `labels` | `(B, T)` long | Usually equal to `input_ids`. `-100` is ignored by the loss. |
| sentence vector `z` | `(B, D)` float32 | `E[input_ids].sum(1)` by default. You can pass your own as `sentence_embedding`. |
| `logits` | `(B, T, V)` | `logits[:, t]` predicts token `t`. |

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

Position `t` sees `z`, the tokens before `t`, and nothing after. `tests/staticlm/model/test_modeling_rescan.py` checks this for every backbone and conditioning.

`generate(sentence_embedding, num_tokens)` decodes greedily. It runs one full forward pass per token, which is cheap at the sentence lengths used here (32 tokens). It is not `transformers`' `GenerationMixin.generate`: `forward` scores token `t` at position `t` with an implicit BOS, while `GenerationMixin` reads the next token from the last position, needs a prompt, and gets its speed from a KV cache this model does not have.

## Conditioning

The conditioning module decides how `z` enters the decoder. It receives `z` and the static rows of the targets `E[x]` and returns one vector per position.

| Name | Vector at position `t` | Role |
|---|---|---|
| `raw` | `W_c z` | Same vector everywhere. Baseline. |
| `show_rows` | `W_c z + W_r E[x_{t-1}]` | The decoder sees which rows were emitted but must subtract them itself. Control. |
| `residual` | `W_c (z - sum_{i<t} E[x_i])` | The part of `z` that the emitted tokens do not explain yet. Proposed method. |

`W_c` is `conditioning.sentence_proj` and `W_r` is `conditioning.row_proj`, both without bias. For `show_rows` the row at position 0 is zero.

## Backbones

| Name | Module | Notes |
|---|---|---|
| `transformer` | `TransformerBackbone` | Pre-LayerNorm blocks (4 heads, 4x GELU MLP), learned position embedding, final LayerNorm. With `num_layers: 0` it is only the final LayerNorm and has no position embedding. |
| `gru`, `lstm` | `RecurrentBackbone` | Unidirectional, `num_layers >= 1`, final LayerNorm. Runs in float32 even under bf16 autocast, because cuDNN has no bf16 RNN kernels. |

### Why the blocks are written here

The Transformer block (`CausalSelfAttention`, `TransformerLayer`) is about 40 lines of staticlm code instead of `nn.TransformerEncoderLayer` or a transformers model. Its parameters map one to one onto the prototype's (`att.qkv` to `attn.qkv`, `n1` to `norm1`, and so on; see [reproduce.md](reproduce.md)), which is what lets `check_prelim_parity.py` load prototype weights and match its logits within 1e-5. `nn.TransformerEncoderLayer` names and splits the projections differently and switches to a fused kernel in eval mode, which would change both the state dict keys and the numerics. The attention itself is PyTorch's `F.scaled_dot_product_attention`, and the recurrent backbones are `nn.GRU` / `nn.LSTM`.

## Language model

`StaticLM` is an ordinary causal language model, the preliminary experiment's direct model. It reads the same batches as the decoder, `{"input_ids": (B, T), "labels": (B, T)}`, but over long windows (512 tokens in the shipped configs) and with no sentence vector:

```
shifted   = [BOS, x_0, ..., x_{T-2}]                     # BOS is id V
hidden    = input_embedding(shifted, E)                  # (B, T, H)
logits    = lm_head(backbone(hidden))                    # backbone: TransformerBackbone, as above
loss      = cross_entropy(logits.float(), labels)
```

`logits[:, t]` predicts token `t` from the tokens before it, the same convention as the decoder, so the window files and datasets are shared. The backbone is the decoder's `TransformerBackbone`. With `num_layers: 0` the model sees only the previous token.

`input_embedding` decides what a token read at a position becomes. This is the axis of experiment C.

| Name | Input at a position reading token `x` | Trained |
|---|---|---|
| `learned` | `W_e[x]`, a learned row per token (the baseline) | the whole table |
| `static` | `P E[x]` | `P` only |
| `static_unit` | `P (E[x] / norm(E[x]))`, each row scaled to length 1 | `P` only |
| `static_small` | `P [E[x]; S[x]]`, the static row next to a learned row of width 64 | `P`, `S` |
| `small_only` | `P S[x]`, the learned width-64 row alone (control) | `P`, `S` |

`P` is `input_embedding.proj` (with bias) and `S` is `input_embedding.small`. For every variant except `learned`, BOS has a zero static row and a learned vector `input_embedding.bos` is added at position 0. The static rows come from the model's frozen `static_table`, so they never change in training.

## Registries

Each choice is a name looked up in a dict, so no other code branches on it.

- `staticlm.model.conditioning.CONDITIONINGS: dict[Conditioning, type[nn.Module]]`
- `staticlm.model.backbones.BACKBONES: dict[Backbone, factory]`
- `staticlm.model.input_embeddings.INPUT_EMBEDDINGS: dict[InputEmbedding, factory]`

`Conditioning`, `Backbone` and `InputEmbedding` are `StrEnum`s. The configs store their string values and reject unknown ones when the config is created. In training configs, `model.architecture` picks the model (`rescan` or `static_lm`), and each one has its own fields. To add an entry, see [extending.md](extending.md).

## Hugging Face integration

- `ReScanConfig` (`model_type = "rescan"`) and `StaticLMConfig` (`model_type = "static_lm"`) are `PretrainedConfig`s.
- `ReScanDecoder` and `StaticLM` are `PreTrainedModel`s with a common base, `StaticTableModel`, which holds the frozen static table and the weight initialization. `save_pretrained` writes `config.json` and `model.safetensors` (the static table included). `from_pretrained` restores the exact logits.
- `import staticlm` registers both pairs with `AutoConfig` and `AutoModel`, so `AutoModel.from_pretrained(path)` works after the import and returns the right class.
- Weights use PyTorch's default initialization (`reset_parameters`), not the transformers default of normal(0, 0.02). The reference experiments were trained with PyTorch defaults; with the transformers default, every embedding would start 50 times smaller.

## Package layout

```
src/staticlm/
  model/        base.py, configuration_rescan.py, modeling_rescan.py, configuration_static_lm.py,
                modeling_static_lm.py, backbones.py, conditioning.py, input_embeddings.py, static_table.py
  data/         prepare.py (tokenize, write table.npy and .bin), window_dataset.py
  train/        arguments.py, schedulers.py, trainer.py, records.py, tracking.py, run.py
  eval/         metrics.py, run.py
  common/utils/ config loading and command-line overrides
```
