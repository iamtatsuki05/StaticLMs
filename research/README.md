# Research code

This directory holds the research models and experiment tools behind StaticLMs. The wheel and sdist exclude `research/`, and `import staticlms` loads nothing from here.

- `staticlms_research/`: the `staticlms_research` package. Includes the ReScan decoder (`ReScanDecoder`, `model_type: rescan`) and the two-stage language model (`SpanLM`, `model_type: span_lm`) with their backbones and conditioning modes; the `prelim_cosine` schedule (`schedulers.py`); `ResearchTrainingArguments` (`custom_lr_scheduler`, `decay_all_parameters`, DeepSpeed AutoTP) and `ResearchTrainer`; `ResearchEvalArguments` (`noise_ratios`, `greedy`, `flow_steps`) and research evaluation metrics (`eval_metrics.py`); and the CLI entry points `staticlms_research.train` and `staticlms_research.evaluate`. `import staticlms_research` registers `rescan` and `span_lm` with the Hugging Face Auto classes.
- `config/`: model JSON configs, training and evaluation YAML configs for these models, and the AutoTP DeepSpeed config `train/ds_config/ds_zero0_tp.json`.
- `tools/check_prelim_parity.py`: numerical parity check against the preliminary prototype (section 1 below). The prototype is no longer on `main`; it is archived under `research/prelim/` at tag [`archive/prelim-2026-12-04`](https://github.com/iamtatsuki05/StaticLMs/tree/archive/prelim-2026-12-04/research/prelim).
- `staticlms_research/sweep.py` and `config/sweep/`: Slurm sweep grid definitions and launcher ([Sweeps](#sweeps)). `staticlms_research/export.py` aggregates finished runs into a CSV summary table. `staticlms_research/analyses.py` runs post-training analyses on saved checkpoints without retraining (CPU latency, prefill, throughput, memory, int8 quantization, static-table storage precision, and per-token loss breakdowns). `staticlms_research/scaling.py` generates the causal-LM scaling grids and fits their learning-rate scaling laws. The ablations and controls of those grids use `staticlms_research/position_bodies.py` (positional-encoding variants), `staticlms_research/recurrent_body.py` (pre-norm residual LSTM backbones), and `staticlms_research/stratified_table.py` (norm-stratified permuted tables) ([Sweeps](#sweeps)).
- `staticlms_research/downstream.py` and `tools/check_blimp_by_hand.py`: downstream benchmark evaluation through lm-evaluation-harness ([Downstream evaluation](#downstream-evaluation)).
- `tests/`: test suite covering all modules above.

## Running

`staticlms_research` is not installed as a package. After `uv sync`, run it from the repository root with `research` on `PYTHONPATH`:

```bash
PYTHONPATH=research uv run python -m staticlms_research.train research/config/train/default.yaml
PYTHONPATH=research uv run python -m staticlms_research.evaluate research/config/eval/default.yaml
uv run pytest research/tests
```

Both entry points read config files and CLI flags in the same way as `staticlms train` and `staticlms eval` (see [docs/en/guides/configuration.md](../docs/en/guides/configuration.md)), accept the additional options in [Configuration](#configuration), and can also train and evaluate `static_lm` models. Launch multi-GPU training with one process per GPU:

```bash
PYTHONPATH=research torchrun --standalone --nproc_per_node=<GPUs> -m staticlms_research.train \
    research/config/train/distributed.yaml
```

`pyproject.toml` adds `research` to pytest's `pythonpath`, so `uv run pytest` and `uv run tox` run `research/tests` alongside StaticLMs' main tests.

### Shuffle ordinary token rows

To test whether the mapping from tokens to rows matters, use `--derange_non_special` instead of `--bins`. Each ordinary token gets a different row index. Tokens marked special in `tokenizer.json` keep their original rows. For a fixed tokenizer and seed, tables of different widths get the same permutation. See `stratified_table.json` for the mapping and the tokenizer digest. Choose a new or empty output directory.

```bash
PYTHONPATH=research uv run python -m staticlms_research.stratified_table --static_model input_table --derange_non_special --seed 42 shuffled_table
```

## Reproducing the preliminary experiment

StaticLMs grew out of a single-file prototype, `sd.py`, archived together with `flow.py`, helper scripts, and the seq2seq experiment `s2s/` under `research/prelim/` at tag `archive/prelim-2026-12-04`. Three checks verify parity with the prototype: identical weights produce identical logits, identical corpora produce identical token sequences, and identical training settings match validation cross-entropy.

### 1. Same weights, same logits

`research/tools/check_prelim_parity.py` imports `sd.py`, builds its models, randomizes every weight, copies the weights into the matching StaticLM model, and compares logits and loss on one batch in float32:

- the decoder: `Span` (`--mode span --plan true --target c`) against `ReScanDecoder`, across five backbones (Transformer with 0, 1, and 4 layers, 1-layer GRU, and 1-layer LSTM) and all three conditioning modes;
- the two-stage language model: `Span` (`--mode span` and `--mode planner`) against `SpanLM`, and `flow.py` against `SpanLM` with `plan: flow` (see below).

Extract the archived prototype into a directory outside the working tree:

```bash
mkdir -p /tmp/prelim
git fetch origin tag archive/prelim-2026-12-04  # only in a clone without tags, such as a shallow one
git archive archive/prelim-2026-12-04 research/prelim | tar -x -C /tmp/prelim
PYTHONPATH=research uv run python research/tools/check_prelim_parity.py --sd_path /tmp/prelim/research/prelim/sd.py \
    --output research/tests/data/prelim_rescan_parity.npz \
    --span_output research/tests/data/prelim_span_parity.npz
```

All 15 decoder cases agree within 4.8e-7, all 22 two-stage cases agree within 3.6e-7, and the 4 flow cases agree with zero difference (tolerance 1e-5). The `.npz` files store the inputs, weights, and `sd.py` outputs so `research/tests/test_prelim_parity.py` can repeat the comparison in CI without `sd.py`.

The causal language model (`StaticLMForCausalLM`) is no longer compared weight-for-weight against `sd.py`'s `Direct` mode: its backbone now uses `transformers` (`gpt2` by default), adopting `transformers` weight initialization, label shifting, and no dedicated BOS position, so identical weights do not produce `Direct`'s logits. Training-level reproduction for language models remains open (see section 3).

#### Option mapping

| `sd.py` | StaticLMs |
|---|---|
| `--cond z` | `conditioning: raw` |
| `--cond z --tok_static` | `conditioning: show_rows` |
| `--cond res` | `conditioning: residual` |
| `--arch tf/gru/lstm --layers N` | `backbone: transformer/gru/lstm`, `num_hidden_layers: N` |
| `--T 32 --K 32` | `max_position_embeddings: 32` |
| `--width 256` | `hidden_size: 256` |
| `--bs 1024` | `per_device_train_batch_size: 1024` |

#### State dict keys

| `sd.py` `Span` | `ReScanDecoder` |
|---|---|
| `Ec` | `static_table` |
| `tok.weight` | `token_embedding.weight` |
| `offs.weight` | `offset_embedding.weight` |
| `Wc.weight` | `conditioning.sentence_proj.weight` |
| `tok_s.weight` | `conditioning.row_proj.weight` |
| `real.pos.weight` | `backbone.position_embedding.weight` (only when `num_hidden_layers > 0`) |
| `real.blocks.{i}.n1.*` / `n2.*` | `backbone.layers.{i}.norm1.*` / `norm2.*` |
| `real.blocks.{i}.att.qkv.*` / `att.o.*` | `backbone.layers.{i}.attn.qkv.*` / `attn.out.*` |
| `real.blocks.{i}.ff.0.*` / `ff.2.*` | `backbone.layers.{i}.mlp.0.*` / `mlp.2.*` |
| `real.norm.*` | `backbone.norm.*` |
| `real.rnn.*` | `backbone.rnn.*` |
| `out.*` | `lm_head.*` |
| `Eu`, `gk`, `Ecz`, `Wo.weight`, `log_s` | not used on this path; dropped |

#### Language model settings

The training settings of `sd.py --mode direct` map as follows. The model is not the same (see above).

| `sd.py --mode direct` | StaticLMs (`model_type: static_lm`) |
|---|---|
| `--in_table learned/static/static_small/static_unit/small_only` | `input_embedding: learned/static/static_small/static_unit/small_only` |
| `--layers N` | `text_config.n_layer: N` (`--text_config_overrides n_layer=N`) |
| `--T 512` | `text_config.n_positions: 512` |
| `--bs 64` | `per_device_train_batch_size: 64` |
| `--max_eval_windows 480 --eval_bs 16` | `max_eval_samples: 480`, `per_device_eval_batch_size: 16` in `examples/config/eval/lm.yaml` |

The GPT-2 layer of the default `text_config` has the same parameters as the prototype's block. The parameter counts in [docs/en/conceptual/architecture.md](../docs/en/conceptual/architecture.md#language-model) are each 256 lower than they were before StaticLMs took its Transformer from transformers: there is no BOS row or vector any more (`static_small` and `small_only` also lose the 64-wide BOS row of the small table).

#### Two-stage language model

The check builds `Span` with `--K 4 --T 16 --plan_layers 1` (four spans) for every `--plan` (`joint`, `detach`, `free`, `true`), `--cond` and `--target` with one realizer layer, plus `--plan true --noise 0.3` (both targets), `--mode planner` (both targets), a realizer with 0 layers, and `--lam 0.5 --gamma 0.85`: 22 cases, all within 3.6e-7 (most exactly 0.0). The noise cases run both models in training mode right after the same `torch.manual_seed`, so they draw the same noise.

| `sd.py --mode span` / `--mode planner` | StaticLMs (`model_type: span_lm`) |
|---|---|
| `--plan joint/detach/free/true` | `plan: joint/detach/free/oracle` |
| `--mode planner` | `planner_only: true` (with `plan: joint`) |
| `--cond res/z` | `conditioning: residual/raw` |
| `--target co/c` | `target: content_order/content` |
| `--K`, `--gamma`, `--lam`, `--noise` | `span_length`, `gamma`, `plan_loss_weight`, `plan_noise` |
| `--plan_layers`, `--layers` | `planner_layers`, `num_hidden_layers` |
| `--table random` | `static_table_random_seed` |

| `sd.py` `Span` | `SpanLM` |
|---|---|
| `Ec` | `static_table` |
| `small.weight`, `sum_in.*`, `bos_span` | `planner.small.weight`, `planner.sum_in.*`, `planner.bos` |
| `planner.*` (a `Stack`) | `planner.backbone.*` |
| `plan_out.*` | `plan_head.*` (first `D` rows only with `--target c`) |
| `tok.weight`, `offs.weight` | `token_embedding.weight`, `offset_embedding.weight` |
| `Wc.weight` | `content_conditioning.sentence_proj.weight` |
| `Wo.weight`, `log_s` | `order_conditioning.proj.weight`, `order_conditioning.log_scale` |
| `real.*`, `out.*` | `backbone.*`, `lm_head.*` |
| `Eu`, `gk` | not stored; computed from `static_table` and `gamma` |

Differences that do not change the outputs: `sd.py` always predicts both halves of the span vector, while `SpanLM` with `target: content` predicts only the content half (the order half is never read or regressed in `sd.py`), and `SpanLM` creates `order_conditioning` only for `content_order` and `log_scale` only with `residual`, where `sd.py` keeps unused `Wo` and `log_s`. `--plan true_unit`, `--tok_static` and `--arch gru/lstm` belong to the sentence-vector runs and are not part of `SpanLM`.

#### Flow matching

`flow.py` trains a `Span` realizer with `--plan true` (noise 0.3) and a separate `PlanFlow` (its own planner and the velocity MLP); `SpanLM` with `plan: flow` is both in one model. The check builds them with `--K 4 --T 16 --plan_layers 1 --layers 1` for `--code co` and `c`, each with and without `--uncond`, sets `PlanFlow`'s standardization from the batch, and compares: the training loss (realizer cross-entropy on the noisy true plan plus the flow loss, in training mode after the same seed, so the plan noise, the times and the path noise are the same draws), the standardization computed by `fit_to_data`, the planner context of every span, and one 4-step sample from the same context and seed. All four cases agree exactly (0.0 on every quantity). The flow head's MLP is randomized with standard deviation 0.3 / sqrt(fan-in) so its outputs stay of order one, and the context columns of its input layer are then scaled up 30 times: at the plain scale the context moves the flow loss by only about 1e-3, so the loss comparison alone would not catch a miswired context. With the scaling, the conditional and unconditional cases differ in loss by 0.17 to 0.53, and every planner weight changes the loss by more than 1e-4.

These cases are not stored in `prelim_span_parity.npz`: the 1,024-wide MLP would add about 30 MB per case. CI covers the flow model with behavior tests only; run the script against `flow.py` after changing `FlowHead`.

| `flow.py` | StaticLMs (`plan: flow`) |
|---|---|
| `--code co/c` | `target: content_order/content` |
| `--uncond` | `flow_unconditional: true` |
| `--noise 0.3` | `plan_noise: 0.3` |
| `--plan_layers`, `--layers`, `--K`, `--gamma` | `planner_layers`, `num_hidden_layers`, `span_length`, `gamma` |
| loss `ce + fl` | `plan_loss_weight: 1.0` |
| `--flow_steps 32` and the fixed 8 | `flow_steps: [32, 8]` in `research/config/eval/lm_generation.yaml` |
| `--prefix 256 --gen_spans 8 --eval_windows 256` | `prefix_length: 256`, `max_new_tokens: 64`, `max_eval_samples: 256` |
| evaluator `sv_d_L8.pt` and the direct samples `sv_d_L1/L2/L8` | `evaluator_name_or_path` (an 8-layer `static_lm`); run `staticlms eval` with each direct model as `model_name_or_path` for the `sample_t<T>` rows |

| `flow.py` `PlanFlow` | `SpanLM` |
|---|---|
| `small.weight`, `sum_in.*`, `bos`, `planner.*` | `planner.small.weight`, `planner.sum_in.*`, `planner.bos`, `planner.backbone.*` |
| `mu`, `sd` | `flow.code_mean`, `flow.code_std` |
| `inp.*`, `blocks.*`, `out.*` | `flow.inp.*`, `flow.blocks.*`, `flow.out.*` |

The realizer's keys map as in the table above. With `flow_unconditional`, `SpanLM` has no planner, where `PlanFlow` keeps an unused one. `fit_to_data` takes 256 training blocks drawn with `seed` (with `streaming`, through a shuffle buffer of 1,000 blocks from the start); `flow.py` drew 256 random windows with its own generator.

The dev cross-entropy and the generation numbers of the language model configs (section 3) have not been reproduced yet.

### 2. Same corpus, same token files

The `staticlm-prepare` command of earlier versions wrote `valid.bin`, `test.bin` and `table.npy` that were byte-identical (same MD5) to the files the prototype's `prep_data.py` produced. `train.bin` was not compared. The cluster runs in section 3 did not use a `train.bin` written by `staticlm-prepare` either: their jobs set `train_file` to `train.bin` in the prototype's data directory (`sd-prelim/data/`), so they trained on the prototype's own `train.bin`.

`staticlm-prepare` is gone; the shipped WikiText-103 configs read the corpus with `datasets` (see [training.md](../docs/en/guides/training.md#data)) with `add_special_tokens: false`. The tokens are the same: on wikitext-2's train split, the concatenated tokens are identical to `staticlm-prepare`'s `.bin` (2,303,695 tokens). The blocks differ from the windows after the first 1,000 lines, because each batch of 1,000 lines drops its last partial block: of the first 4,000 blocks of 32 tokens of the validation split, the first 2,813 are the windows of `valid.bin` and the rest are shifted by the dropped tokens; of the 465 blocks of 512 (466 windows before), the first 175 (measured on wikitext-2's validation split, which is WikiText-103's).

### 3. Same settings, same dev cross-entropy

`research/config/train/prelim_repro.yaml` uses the prototype's settings: `prelim_cosine` (warmup 300), learning rate 1e-3, AdamW betas (0.9, 0.95), weight decay 0.01 on every parameter, gradient clipping 1.0, 10,000 steps of 32,768 tokens (1,024 blocks of 32 on one GPU), one Transformer layer, bf16 autocast, seed 0. The dev score is the mean cross-entropy over the first 4,000 blocks of the validation split (`research/config/eval/default.yaml`). The results below were scored on the first 4,000 windows of `valid.bin`, before the `datasets` pipeline; a rescore of the same models with the current code shares the first 2,813 of those blocks (section 2), so its numbers differ slightly.

Trainer draws its batches from a different random stream than the prototype, so the runs are not bit-identical. The target is the prototype's value within 0.03 nats.

From the repository root, with the `datasets` cache on a node-local or scratch disk (see [training.md](../docs/en/guides/training.md#cache-and-offline-nodes)), each run on one GPU:

```bash
export HF_DATASETS_CACHE=/path/to/scratch/hf_datasets
export PYTHONPATH=research
for c in residual raw; do
  uv run python -m staticlms_research.train research/config/train/prelim_repro.yaml --config_overrides conditioning=$c \
      --output_dir outputs/prelim_$c
  uv run python -m staticlms_research.train research/config/train/default.yaml --config_overrides conditioning=$c \
      --output_dir outputs/wsd_$c
done
for name in prelim_residual prelim_raw wsd_residual wsd_raw; do
  uv run python -m staticlms_research.evaluate research/config/eval/default.yaml \
      --model_name_or_path outputs/$name --output_file outputs/$name/eval.json
done
```

#### Results

Run on one RTX 3090 per run (four runs, about 16 minutes each). These runs used the first version of StaticLMs, before the repository was rebuilt as a stack of pull requests, at a commit that predates the change to dataloader worker seeding. The model, data and training code are the same as here, but with `dataloader_num_workers: 4` the current code draws a different batch sequence, so a rerun will not repeat these numbers exactly. Dev cross-entropy is the mean over 4,000 windows of 32 tokens; the bracket is the 95% bootstrap interval over windows.

| Config | Conditioning | Dev CE | Prototype | Difference |
|---|---|---|---|---|
| `prelim_repro.yaml` | `residual` | 2.3338 [2.3172, 2.3510] | 2.3332 | +0.0006 |
| `prelim_repro.yaml` | `raw` | 3.0203 [3.0002, 3.0416] | 3.0339 | -0.0136 |
| `default.yaml` (WSD) | `residual` | 2.1868 [2.1710, 2.2033] | | |
| `default.yaml` (WSD) | `raw` | 2.7771 [2.7576, 2.7979] | | |

Both `prelim_repro` runs are within 0.03 nats of the prototype. The `residual` value 2.3338 also equals, to four decimals, a rerun of the prototype on an A100 (2.3338), but the two are separate runs: the unrounded means are 2.33381 (StaticLMs) and 2.33379 (prototype rerun), and the intervals are [2.3172, 2.3510] and [2.3176, 2.3508]. The greedy overlaps also match the prototype closely: bag 0.578 / bigram 0.198 for `residual` (prototype 0.575 / 0.194) and 0.445 / 0.165 for `raw` (0.438 / 0.164). Each number comes from one seed, so the differences include seed-to-seed variation, which these runs do not measure. The WSD rows only record the default recipe as it was then, with a cosine decay, and were not tuned. `default.yaml` now decays linearly (see [training.md](../docs/en/guides/training.md#learning-rate-schedules)), so a rerun of it trains with a different schedule.

## Models

The ReScan decoder (`ReScanDecoder`) decodes a sentence from its *sentence vector*, the sum of the static (model2vec) embeddings of its tokens. The two-stage language model (`SpanLM`) first predicts a vector for each span of the next few tokens, then emits the span's tokens from it. Both read the static table as StaticLM's language model does (see [docs/en/conceptual/architecture.md](../docs/en/conceptual/architecture.md)).

### Data shapes

| Name | Shape | Meaning |
|---|---|---|
| `input_ids` | `(B, T)` long | The sentence to reconstruct (the targets). |
| `labels` | `(B, T)` long | Usually equal to `input_ids`. `-100` is ignored by the loss. |
| sentence vector `z` | `(B, D)` float32 | `E[input_ids].sum(1)` by default. You can pass your own as `sentence_embedding`. |
| `logits` | `(B, T, V)` | `logits[:, t]` predicts token `t` (the language model predicts token `t + 1`). |

A training batch is `{"input_ids": (B, T), "labels": (B, T)}`. The model builds `z` itself, so the data pipeline does not need to know about the table.

### Forward pass

```
shifted   = [BOS, x_0, ..., x_{T-2}]                     # BOS is id V, an extra embedding row
hidden_t  = token_embedding(shifted_t)
          + conditioning(z, E[x])_t                      # (B, T, H), uses only x_{<t}
          + offset_embedding_t                           # learned per-position vector
logits    = lm_head(backbone(hidden))
loss      = cross_entropy(logits.float(), labels)
```

Position `t` sees `z`, the tokens before `t`, and nothing after. `research/tests/test_modeling_rescan.py` checks this for every backbone and conditioning.

`generate(sentence_embedding, num_tokens)` runs greedy decoding with one full forward pass per token, which stays fast at 32-token sentence lengths. Unlike `transformers`' `GenerationMixin.generate` (which predicts the next token from the final prompt position using a KV cache), `forward` scores token `t` at position `t` from an implicit BOS without a prompt or KV cache.

```python
from transformers import AutoModel, AutoTokenizer

import staticlms_research  # registers rescan and span_lm with the Auto classes

tokenizer = AutoTokenizer.from_pretrained('minishlab/potion-base-8M')
model = AutoModel.from_pretrained('outputs/default').eval()  # a ReScanDecoder
ids = tokenizer('the cat sat on the mat', add_special_tokens=False, return_tensors='pt').input_ids

z = model.sentence_embedding(ids)  # (1, 256): sum of the static rows
decoded = model.generate(z, num_tokens=ids.shape[1])  # greedy decoding from the vector alone
print(tokenizer.decode(decoded[0]))
```

### Conditioning

The conditioning module decides how `z` enters the decoder. It receives `z` and the static rows of the targets `E[x]` and returns one vector per position.

| Name | Vector at position `t` | Role |
|---|---|---|
| `raw` | `W_c z` | Same vector everywhere. Baseline. |
| `show_rows` | `W_c z + W_r E[x_{t-1}]` | The decoder sees which rows were emitted but must subtract them itself. Control. |
| `residual` | `W_c (z - sum_{i<t} E[x_i])` | The part of `z` that the emitted tokens do not explain yet. Proposed method. |

`W_c` is `conditioning.sentence_proj` and `W_r` is `conditioning.row_proj`, both without bias. For `show_rows` the row at position 0 is zero.

### Backbones

| Name | Module | Notes |
|---|---|---|
| `transformer` | `TransformerBackbone` | Pre-LayerNorm blocks (4 heads, 4x GELU MLP), learned position embedding, final LayerNorm. With `num_hidden_layers: 0` it is only the final LayerNorm and has no position embedding. |
| `gru`, `lstm` | `RecurrentBackbone` | Unidirectional, `num_hidden_layers >= 1`, final LayerNorm. Runs in float32 even under bf16 autocast, because cuDNN has no bf16 RNN kernels. |

Activation checkpointing needs at least one Transformer layer: the `gru` and `lstm` backbones and `num_hidden_layers: 0` raise an error.

#### Why the blocks are written here

The Transformer block (`CausalSelfAttention`, `TransformerLayer`) is about 40 lines of code instead of `nn.TransformerEncoderLayer` or a transformers model. Its parameters map one to one onto the prototype's (`att.qkv` to `attn.qkv`, `n1` to `norm1`, and so on; see [State dict keys](#state-dict-keys)), which is what lets `check_prelim_parity.py` load prototype weights and match its logits within 1e-5. `nn.TransformerEncoderLayer` names and splits the projections differently and switches to a fused kernel in eval mode, which would change both the state dict keys and the numerics. The attention itself is PyTorch's `F.scaled_dot_product_attention`, and the recurrent backbones are `nn.GRU` / `nn.LSTM`. StaticLMs' language model has no stored prototype reference and uses a transformers model instead.

### Two-stage language model

`SpanLM` implements the two-stage language model from the preliminary prototype (`sd.py --mode span` and `--mode planner`). Each block is split into spans of `K = span_length` tokens (8 in the shipped config): a planner predicts a vector for each span from preceding spans, and a realizer decodes the span's tokens from that vector.

| Name | Shape | Meaning |
|---|---|---|
| content vector `c_s` | `(B, S, D)` | `sum_k E[x_{s,k}]`, the sum of the span's static rows |
| order vector `o_s` | `(B, S, D)` | `sum_k gamma^k E[x_{s,k}] / norm(E[x_{s,k}])`, encoding token order via exponential decay |
| span vector `z_s` | `(B, S, D)` or `(B, S, 2D)` | `c_s` (`target: content`) or `[c_s; o_s]` (`target: content_order`) |

The planner (`SpanPlanner`) summarizes each span (its content vector, order vector, reversed order vector, and small learned token embeddings summed across the span and taken from its last 4 tokens), shifts the summaries one position right after a learned BOS vector, runs a `TransformerBackbone` over spans, and projects each output through `plan_head` into a predicted span vector. Span `s` attends only to spans `0 .. s-1`.

The realizer is a causal Transformer over the full block that adds the projected span vector at each token position: `content_conditioning` applies the decoder's `raw` or `residual` module within each span, `order_conditioning` applies a separate projection (with `residual`, scaled per offset by a learned `exp(log_scale[k])` initialized to `gamma^-k`), and `offset_embedding` marks the token's offset within the span.

`plan` selects which span vector the realizer receives and how the planner is trained:

| `plan` | Realizer reads | Loss |
|---|---|---|
| `joint` | the prediction | cross-entropy + `plan_loss_weight` x regression, both reaching the planner |
| `detach` | the prediction, detached | the same, but only the regression reaches the planner |
| `free` | the prediction, a free latent | cross-entropy |
| `oracle` | the true span vector (no planner), with `plan_noise` during training | cross-entropy |
| `flow` | the true span vector, with `plan_noise` during training | cross-entropy + `plan_loss_weight` x flow-matching loss of the flow head |

The regression loss sums squared error over each half of the vector and averages across spans. `planner_only: true` omits the realizer and trains the planner on regression loss alone (`sd.py --mode planner`). With `plan: flow` (corresponding to `flow.py` in the preliminary prototype), `FlowHead` learns to sample span vectors via flow matching instead of predicting them by regression. Before training, `fit_to_data` computes standardization statistics `flow.code_mean` and `flow.code_std` from 256 training blocks drawn with `seed` and saves them with the model weights. Along the linear interpolation path `z_t = (1 - t) noise + t z` from Gaussian noise to the standardized vector, a 4-block, 1,024-wide residual MLP predicts the velocity `z - noise` from `z_t`, the planner context, and sinusoidal features of `t`. `generate(prompt, num_spans, flow_steps)` samples each next span vector with Euler steps and decodes the span greedily, while `decode_spans` decodes supplied vectors. `flow_unconditional: true` omits the planner context as an unconditional baseline for the flow loss.

With `plan: oracle` or `flow`, each training position receives the true span vector of its own span, which depends on later tokens in that span; only predicted plans keep training causal. At inference time, `flow` generation reads only sampled span vectors and earlier tokens.

For `span_lm` with `plan: joint` or `detach`, the training `loss` (and the logged `perplexity`, which is `exp(loss)`) includes the weighted regression loss, so it is not a cross-entropy; use `staticlms_research.evaluate` for `ce`. With `plan: flow` it is the cross-entropy plus the weighted flow-matching loss, and the evaluated `ce` is the cross-entropy given the true span vectors.

### Registries and Hugging Face integration

- `staticlms_research.rescan.conditioning.CONDITIONINGS: dict[Conditioning, type[nn.Module]]`
- `staticlms_research.backbones.BACKBONES: dict[Backbone, factory]`

`Conditioning` and `Backbone` are `StrEnum`s. `ReScanConfig` (`model_type = "rescan"`) and `SpanLMConfig` (`"span_lm"`) are `PreTrainedConfig`s. `import staticlms_research` registers them with `AutoConfig`, and `ReScanDecoder` and `SpanLM` with both `AutoModel` and `AutoModelForCausalLM`. Both keep the static table as the frozen parameter `static_table`, which DeepSpeed AutoTP saves; StaticLMs' own models hold theirs as a buffer. They keep PyTorch's default initialization (`reset_parameters`), which their reference experiments were trained with.

### Package layout

```
research/staticlms_research/
  base.py           the models' base class (initialization, activation checkpointing check)
  backbones.py      their own Transformer and recurrent blocks
  rescan/           configuration_rescan.py, modeling_rescan.py, conditioning.py
  span_lm/          configuration_span_lm.py, modeling_span_lm.py
  schedulers.py     prelim_cosine
  training_args.py  ResearchTrainingArguments, the AutoTP checks
  trainer.py        ResearchTrainer
  eval_metrics.py   ResearchEvalArguments and the metrics of the research models
  train.py, evaluate.py   the entry points
```

## Configuration

The entry points take every argument of `staticlms train` and `staticlms eval` (see [docs/en/guides/configuration.md](../docs/en/guides/configuration.md)) and the ones below. `model_type` (without `config_name`) also takes `rescan` and `span_lm`. A config value the model rejects (an unknown `conditioning`, or a `span_lm` option that would have no effect with the chosen `plan`) is an error before training starts. `mlm: true` and `packing: true` are errors for `rescan` and `span_lm`, and `text_config_overrides` is an error for them too.

`model_type: rescan` (ReScan decoder)

| Field | Default | Meaning |
|---|---|---|
| `backbone` | `transformer` | `transformer`, `gru` or `lstm` |
| `conditioning` | `residual` | `raw`, `show_rows` or `residual` (see [Conditioning](#conditioning)) |
| `hidden_size` | 256 | Decoder width |
| `num_hidden_layers` | 1 | Backbone depth. `0` is allowed for `transformer` |
| `num_attention_heads` | 4 | Attention heads |
| `max_position_embeddings` | 32 | Longest sentence in tokens |

`model_type: span_lm` (two-stage language model, see [Two-stage language model](#two-stage-language-model))

| Field | Default | Meaning |
|---|---|---|
| `hidden_size` | 256 | Width of the planner and the realizer |
| `num_hidden_layers` | 1 | Realizer layers. `0` is allowed |
| `planner_layers` | 4 | Planner layers. `0` is allowed |
| `num_attention_heads` | 4 | Attention heads |
| `max_position_embeddings` | 512 | Longest input and the default `block_size`; both must be multiples of `span_length` |
| `span_length` | 8 | Tokens per span, at least 4 |
| `conditioning` | `residual` | `raw` or `residual`, applied within each span |
| `plan` | `joint` | `joint`, `detach`, `free`, `oracle` or `flow` |
| `target` | `content_order` | `content` or `content_order` |
| `gamma` | 0.7 | Decay of the order weights |
| `plan_loss_weight` | 1.0 | Weight of the regression loss (`joint`, `detach`) or of the flow-matching loss (`flow`) |
| `plan_noise` | 0.0 | Relative noise on the true span vector the realizer reads during training (`plan=oracle` or `flow`) |
| `planner_only` | `false` | Train the planner alone on the regression loss (`plan=joint` only) |
| `flow_unconditional` | `false` | Give the flow head no planner context, the baseline for its loss (`plan=flow` only) |

The shipped training configs are in `research/config/train/`: `default.yaml` and `prelim_repro.yaml` for the decoder, `lm_span.yaml` and `lm_flow.yaml` for the two-stage language model, and `distributed.yaml` (the default recipe with `global_batch_size: 1024`) for multi-GPU runs. The evaluation configs are `research/config/eval/default.yaml` for the decoder and `research/config/eval/lm_generation.yaml` for generation from `lm_flow.yaml`.

Every run generated by the grid modules (`staticlms_research.scaling`, `.encoder_grid`, `.block_grid`) starts from `research/config/grid/base.yaml`. That file pins settings that would otherwise come from library examples or upstream defaults (`optim`, `adam_epsilon`, `logging_nan_inf_filter`, and others), and the generated flags pin the static table's commit (`scaling.STATIC_REVISION`) unless the run reads a local table. Running a generated grid requires a checkout at or after the commit that added `base.yaml`. `research/tests/test_grid_arguments.py` snapshots the resolved arguments of every grid run so accidental default changes fail CI; after an intentional change, regenerate the snapshot with `WRITE_GRID_ARGUMENTS=1 pytest research/tests/test_grid_arguments.py`.

### Training arguments (`ResearchTrainingArguments`)

| Argument | Default | Meaning |
|---|---|---|
| `custom_lr_scheduler` | `null` | A schedule transformers does not ship (`prelim_cosine`). Used in place of `lr_scheduler_type`; a non-default `lr_scheduler_type` or a non-empty `lr_scheduler_kwargs` alongside it is an error |
| `decay_all_parameters` | `false` | Apply weight decay to biases and LayerNorm weights as well |
| `max_train_hours` | `null` | For wall-time-limited jobs: stop after this many hours on a logging step, writing a checkpoint and `incomplete` into `output_dir` instead of saving a final model (under DDP, all ranks stop when any rank reaches the limit). Re-running with the same arguments and commit resumes from the newest complete checkpoint in `output_dir`, keeping the newest two complete checkpoints (a checkpoint is marked complete only after `fsync` and writing `checkpoint_complete`, so interrupted writes are ignored; changes against `output_dir/run_identity.json` are rejected unless `resume_despite_changes` is set). On CPU, resumed runs match unbroken runs bit-for-bit even with masked LM, `input_mask_rate`, block diffusion, dropout, data-loader workers, and `train_sources` (`research/tests/test_resume_randomness.py`); checkpoints from masked runs written before step-based mask seeding are rejected. Completed runs delete their intermediate checkpoints |
| `checkpoint_hours` | `null` | With `max_train_hours`, also save a checkpoint after every this many hours, so that a job killed without warning loses at most that much |
| `weight_snapshot_fractions` | `null` | Save the weights at these fractions of the run (rounded down to a logging step) in `output_dir/snapshot-<step>`, which no rotation deletes |
| `kept_checkpoint_fractions` | `null` | Save a checkpoint at these fractions of the run (rounded down to a logging step) and keep a copy in `output_dir/kept-checkpoint-<step>`: a later run restarts from it with `--resume_from_checkpoint` (a new `output_dir`) and continues as the run did |
| `ddp_bf16_gradients` | `false` | Under DDP, all-reduce the gradients in bf16 |
| `downstream_eval_suite` | `null` | A suite of `staticlms_research.downstream.SUITES` (`training`, `training_wide`) scored after the dev-loss evaluation and logged beside it as `eval_<task>_<shots>shot/<metric>`, the share of contexts cut to the model's length as `eval_<task>_<shots>shot/truncated_share` (`eval/...` in W&B), with `eval_downstream_seconds`. Needs the `downstream` extra |
| `downstream_eval_batch_size` | `null` | Examples per batch for the downstream suite (default 64). Reduce this if the suite runs out of memory. It does not change the training batch size or the dev-loss batch size. |
| `downstream_eval_steps` | `null` | Score the suite only at the evaluations whose step is a multiple of this; at every evaluation when unset |
| `downstream_eval_first_step` | `null` | In place of `downstream_eval_steps`: score at this step, at each step about 1.41 times the one before (evaluating the dev loss there too) and at the last step, so that the points are evenly spaced in log tokens and fall on the same steps in every run that starts from the same step |
| `input_lr_multiplier` | `null` | Scale the learning rate of input-layer parameters (`model.input_embedding.*`) by this multiplier in dedicated parameter groups that follow the main LR schedule. Applies to the learned token embedding table of a baseline model (the `twin` family in scaling sweeps), to the projection and narrow learned table of `static_small`, and to both input and output when `tied` shares one table. Incompatible with `use_muon` and FSDP (which renames parameters). Sets StaticLMs' `learning_rate_multipliers: {input: m}` with identical parameter groups, requiring `optim` to be `adamw_torch`, `adamw_torch_fused`, `adafactor`, or `sgd`; new runs can pass `learning_rate_multipliers` |

`custom_lr_scheduler: prelim_cosine` reproduces the preliminary experiment: the factor at step `s` is `min(1, (s+1)/warmup) * 0.5 * (1 + cos(pi * s / max_steps))`. Unlike transformers' `cosine`, the cosine starts at step 0 instead of after warmup. `custom_lr_scheduler` replaces `lr_scheduler_type`, so leave `lr_scheduler_type` and `lr_scheduler_kwargs` unset; a non-default `lr_scheduler_type` or a non-empty `lr_scheduler_kwargs` raises an error. To go back to a transformers schedule from `prelim_repro.yaml`, remove its `custom_lr_scheduler` line. A flag cannot set it back to `null`: `--custom_lr_scheduler None` passes the string `None`, which is an error.

The default optimizer is the Trainer's AdamW, which skips weight decay on biases and LayerNorm weights. `research/config/train/prelim_repro.yaml` matches the preliminary experiment instead: `optim: adamw_torch`, betas (0.9, 0.95), `weight_decay: 0.01` on every parameter (`decay_all_parameters: true`), gradient clipping at 1.0. `--decay_all_parameters true` gives a StaticLM language model config (`examples/config/train/lm_baseline.yaml`, `lm_static.yaml`) the prototype's decay as well.

A DeepSpeed config with `tensor_parallel.autotp_size` above 1 turns on AutoTP (see [DeepSpeed AutoTP](#deepspeed-autotp)).

### Evaluation arguments (`ResearchEvalArguments`)

| Field | Default | Meaning |
|---|---|---|
| `noise_ratios` | `[]` | Extra cross-entropy with noise of this relative length on the sentence vector. Decoder only: an error for a language model |
| `greedy` | `false` | Also decode greedily and score word overlap. Decoder only: an error for a language model |
| `flow_steps` | `[32, 8]` | Euler steps of the flow sampler for a `span_lm` model with `plan: flow`. Distinct, positive values |

An empty list can only be written in the file (`noise_ratios: []`). For a `span_lm` model, `prefix_length` and `max_new_tokens` must be multiples of `span_length`, and `block_size` too.

The decoder gets these metrics:

| Metric | Meaning |
|---|---|
| `ce` | Mean token cross-entropy (nats) |
| `ce_q0` ... `ce_q3` | Cross-entropy of the first to last quarter of the positions |
| `ce_noise0.2`, `ce_noise0.5` | Cross-entropy when a random direction of 20% / 50% of the sentence vector's length is added to it |
| `gen_bag_overlap` | Greedy decoding from the true sentence vector: fraction of reference tokens produced, counting repeats |
| `gen_bigram_overlap` | Same for adjacent token pairs |

A two-stage model (`span_lm`) gets `ce` and, when its planner is regressed (`plan: joint` or `detach`, and `planner_only`), the preliminary experiment's plan metrics: `cos_c` and `cos_o`, the cosine between the predicted and the true content and order vectors (mean over spans), and `first_tok_acc`, how often the token whose unit row is closest to the predicted order vector is the span's first token. With `planner_only` there is no `ce`.

With `evaluator_name_or_path`, a `span_lm` with `plan: flow` also generates (see [docs/en/guides/training.md](../docs/en/guides/training.md#generation-quality) for the shared metrics). Its labels are `flow<N>` (span vectors sampled with `N` Euler steps for each of `flow_steps`, each span decoded greedily) and `oracle` (the true span vectors of the reference decoded the same way). While a span is decoded, earlier spans keep the vectors of their own tokens, as in the prototype. Two more metrics:

| Metric | Meaning |
|---|---|
| `flow<N>/cos_to_gold_code` | Cosine between each sampled span vector and the true vector of the reference span |
| `flow<N>/recode_cos_c`, `recode_cos_o` | Cosine between each sampled vector and the vectors of the span decoded from it (content and order parts) |

Differences from the prototype: the prototype's labels `flow` and `flow8` are `flow32` and `flow8` here; `cos_to_gold_code` is averaged over spans per block before the bootstrap (the prototype resampled (window, span) pairs; the mean is the same, the interval differs); with `target: content` there is no `recode_cos_o` (the prototype still reported one, computed from the reference's order vector).

## Downstream evaluation

`staticlms_research.downstream` scores a causal model on a fixed suite of lm-evaluation-harness (`lm_eval`) tasks. Install the extra first (`uv sync --extra downstream`).

```bash
PYTHONPATH=research uv run --extra downstream python -m staticlms_research.downstream outputs/<run> \
  --suite p1 --output_file outputs/<run>/downstream.json
```

| Suite | Tasks |
|---|---|
| `p1` | Causal-LM scaling zero-shot suite: LAMBADA-OpenAI (acc, perplexity), SciQ, ARC-Easy, PIQA, HellaSwag (acc, acc_norm), BLiMP (acc), WikiText-2 (word perplexity, bits per byte) |
| `p1_fewshot` | LAMBADA-OpenAI and SciQ at 1 shot, ARC-Easy and PIQA at 1 and 5 shots (a K is dropped when more than 5% of its prompts exceed 512 tokens: SciQ at 1 shot is at 5.000% on the full set and stays; LAMBADA at 5 (28%) and SciQ at 5 (70%) are left out); LAMBADA's shots come from the original LAMBADA development set (`lambada_openai_devshots`, `staticlms_research/lm_eval_tasks/`), since `lambada_openai` has only its test set |
| `training` | LAMBADA-OpenAI (500 items), SciQ and ARC-Easy (300 each), zero-shot; for `downstream_eval_suite` |
| `training_wide` | `training` with PIQA and HellaSwag (first 500 items each) and WikiText, zero-shot; for long runs |

The output file holds each task's metrics, their standard errors, the seconds it took and `truncated_share`, the share of contexts the harness cut from the left to the model's 512 positions. lm_eval's `hf` model does not score a StaticLM correctly as it is: the BERT tokenizer of the static models has no BOS or EOS token, so the harness's default encoding wraps text in `[CLS]` ... `[SEP]` and cuts the continuation at the wrong token, and it has no token to put before a sentence scored alone. `StaticLMHarnessModel` encodes without special tokens and opens every context with `[CLS]`, as every training document opens. `research/tests/test_downstream.py` checks scores through the harness against the same scores computed from the model's logits; `tools/check_blimp_by_hand.py MODEL` does the same for one BLiMP paradigm of a trained model.

## GLUE

`python -m staticlms_research.glue finetune|cbow|table` fine-tunes or evaluates an encoder on GLUE dev and writes one JSON file per `(task, rate, seed)` combination; see the module docstring for the evaluation protocol. `python -m staticlms_research.glue_wandb DIR... --group p2-glue` uploads those result directories to W&B (under the chosen `--group` name, here `p2-glue`) as summary scalars, creating one run per `(model, protocol, rate)`. Each upload mirrors the supplied directories: a W&B run retains only the scores present in that invocation, so passing a subset of a pretraining run's result directories removes other tasks' and seeds' scores from its summary. Pass all result directories for a pretraining run on every upload. The upload sends no machine host name (a fixed one instead), git remote or commit, system metrics, or local path; a model path that is absolute or leaves the run root is refused.

## Sweeps

`staticlms_research.sweep` expands a YAML grid file into concrete runs and submits them to Slurm. Each grid defines named axes mapping labels to CLI flags; runs are the Cartesian product of the axes, named `<name>_<label>_<label>...`, so adding labels to an axis preserves existing run names. `rules` attach extra `flags` or `sbatch` options to matching `when` clauses, `skip` combinations, or defer them to a later `tier`. See the `sweep.py` docstring for the schema and `config/sweep/p1_p0_throughput.yaml` for an example.

```bash
PYTHONPATH=research python -m staticlms_research.sweep expand research/config/sweep/p1_p0_throughput.yaml
python -m staticlms_research.sweep launch GRID --root RUN_ROOT --job_prefix slm-x --max_jobs 4 \
  --script RUN_ROOT/runner.sbatch --sbatch_args '-p PARTITION --time=1:00:00 ...'
```

`launch` writes one line per run (`name|wandb group|entry|eval block sizes|train config file|flags`) to `RUN_ROOT/runs/<grid name>/<run>.txt` and submits `--script` with `W` and `RUNS` in its environment as Slurm job `<job_prefix>-<run>`. It skips runs that already have `outputs/<run>/eval.json` or an active queue entry, submits remaining runs in tier and grid order up to `--max_jobs` queued jobs under the prefix (or, with `--share N --others PREFIX ...`, up to the share left unused by other workers' queued jobs, floored at `--min_jobs`), and stops retrying a run after `--max_attempts` consecutive stalled attempts. Each submission logs prior progress in `outputs/<run>.launches`. Any job that neither finishes training nor reaches a later `max_train_hours` checkpoint step than before counts as stalled (`outputs/<run>.stalled-<submission>`), whether it crashed, was killed, or failed final evaluation; advancing resets the counter. Canceling a queued job by hand also writes a stalled marker (`outputs/<run>.stalled-<n>`, where `n` is the line count of `outputs/<run>.launches`), which you can delete to avoid counting the cancellation. Runs in higher tiers are submitted only when no lower-tier run is still waiting to be submitted (each one is done, queued, or given up), so they take only the slots the lower tiers leave free. `launch` is idempotent and can be called at the end of every job to keep the queue full. When `max_train_hours` stops a run on its own after writing a new checkpoint (exit code 75), the next `launch` resubmits it to resume from that checkpoint. Because `ResearchTrainer` restores model weights, optimizer state, LR schedule, RNG states, and dataset position, CPU resumes match unbroken runs bit-for-bit (`research/tests/test_time_limit.py` and `research/tests/test_resume_randomness.py`); on GPU, `torch.compile` and bf16 kernels introduce minor floating-point divergence.

`python -m staticlms_research.export RUN_ROOT PAPER_DIR --name p1_grid [--runs 'p1_*']` writes `PAPER_DIR/data/p1_grid.csv` with one row per completed run (`outputs/<run>/eval.json`): data source (`token_blocks` or `text`), architecture and recipe flags, per-component parameter counts read from saved weights (`params_input`, `params_position`, `params_body`, `params_output`, `params_trainable`, `params_frozen`, or from `outputs/<run>/params_by_part.json` when weights were not kept), tokens seen, total wall time and steady-state `tokens/s` across all job chunks (excluding each job's first logging interval to omit `torch.compile` warm-up), peak GPU memory, GPU model, validation cross-entropy with bootstrap interval, downstream task scores (`outputs/<run>/downstream*.json`), W&B run ID, and Slurm job IDs and git commits.

`python -m staticlms_research.analyses ANALYSIS RUN_DIR --validation_file DEV.parquet --train_blocks data/token_blocks/fineweb_000` runs post-training inference, quantization, table-precision, and token-frequency analyses on a saved checkpoint and writes `RUN_DIR/analysis_<name>.json`, which `export` merges as `<name>/<metric>` columns. ONNX decode-step analyses evaluate four graphs: `fp32`, dynamic int8 quantization on the output layer alone or on all linear layers, and static int8 quantization (QDQ) on all linear layers with input scales calibrated via MinMax on the first 32 training blocks and float outputs. Timed ONNX analyses run a warm-up round followed by four timed rounds (reversing graph order every round) at 1 and 4 threads and report medians:

- `latency`: decode time per token and per byte of validation text (one 512-token text decoded from an empty cache across three context ranges).
- `prefill`: time to first token for single-call prompts of 16, 64, 256, and 511 tokens (mean of 10 calls), paired against token-by-token prefill in the same round.
- `throughput`: decode step time and tokens/s at batch sizes 1, 8, and 32.
- `memory`: peak resident memory of a standalone `onnxruntime` + `numpy` subprocess (`staticlms_research/ort_probe.py`) after imports, after session load, and after decoding 512 positions at batch sizes 1 and 32, alongside cache (KV, conv, or recurrent state) and weight byte counts.
- `profile`: ONNX Runtime kernel time per step, share by operator type, and output-layer share.
- `int8`: validation cross-entropy on the first 512 dev blocks decoded one token at a time at batch size 1 (dynamic quantization shares input scales across batch rows), its delta from `fp32` with bootstrap interval, and PyTorch cross-entropy.
- `int8_suite`: the `training` downstream suite evaluated through each ONNX graph at batch size 1 and through PyTorch (requires the `downstream` extra).
- `table` and `tokens` (PyTorch): `table` measures file size and validation CE delta when storing the frozen static table in fp16 or per-row int8; `tokens` reports `[UNK]` target share, CE excluding `[UNK]`, CE across training-frequency buckets (`1-10`, `11-100`, `101-1,000`, `1,001-10,000`, and rarer tokens), and the static-row share of input-embedding norm.

Analyses that do not apply to a checkpoint (such as `table` on a model without a static table) record no metrics. Run these analyses as CPU jobs; see the `analyses.py` docstring for exact definitions. `python research/tools/ladder_models.py OUT --tokenizer RUN_DIR` writes checkpoints with random weights across all ladder sizes, backbones, and families for timing and memory benchmarks, which do not depend on trained weight values.

`staticlms_research.scaling` generates the causal-LM scaling grids and fits their learning-rate scaling laws across eight model sizes (`S0` to `S7`, head dimension 64, `d_model / n_layer = 64`). The default `lfm2` body alternates LFM2 short convolutions and full attention starting with a convolution, matching FFN width to the Llama body's parameter count at each size (`config/model/lfm2/`, generated via `python -m staticlms_research.scaling configs research/config/model/lfm2`). `--body llama` selects the Llama body (`config/model/lm_llama.json` with `text_config_overrides`, FFN width `round(8d/3)`). `--body rwkv7` selects the RWKV-7 body (`config/model/arch2/lm_rwkv7_<size>.json`, matching channel-mix width to the Llama body's parameter count) trained with flash-linear-attention (`text_config_overrides` `rwkv7_kernel=fla`, recorded in the recipe tag so run names stay distinct from the `arch2` pilot family `rwkv7`). RWKV-7 FLOP counts use the step-form recurrence (four `head_dim^2` products per head and token). Above context length 512, RWKV-7 runs across all sizes and both default families use micro-batches of 32 sequences with 4 gradient-accumulation steps on 1 GPU (or 32 sequences per GPU and `128 / (32 x processes)` accumulation steps across `processes` GPUs), because `S7` peaks at 50.6 GiB at micro-batch 32 on an A100 80GB and runs out of memory at 64. First downstream evaluation steps for RWKV-7 come from measured A100 throughput (`scaling.A100_SPEED`: `128 x 2,048` step times at `S0, S2, S4, S5, S7`, `training_wide` eval times at `S0, S2, S4, S7`, power-law width interpolation between neighbors, and 80 s setup), applied at every context length.

Seven data budgets span `1/8` to `8` FineWeb shards, reading prefixes of `data/token_blocks/fineweb_<file>` (`staticlms tokenize` output under the run root, training shards `000-006` and `008` in order so smaller budgets are exact prefixes of larger ones, with the first blocks of `007` as the validation set). Runs use batch `128 x 512` (`S4` to `S7` as micro-batch 64 x 2 accumulation), `warmup_stable_decay` with a linear decay to 0 over the final 30% of steps, warmup `min(N_trainable tokens, 20% of budget)`, `max_train_hours 3.25`, 20 validation CE evaluations, and about 4 `training` downstream evaluations per run.

`table [--body]` prints parameter and FLOP counts for a ladder. `grid lr_sweep` generates 5 learning rates per size and family centered on `--lr_centre x (N_trainable / 12.85M)^--lr_exponent` (defaults `3e-3` and `-0.36`, both recorded in the recipe tag; `--extend <family>:<size>:<high|low>` adds `sqrt(2)` steps past an edge where the optimal rate hit a boundary while keeping existing run names). Every grid name embeds a recipe tag (backbone, run-root-relative model config, schedule, optimizer batch/betas/weight decay/clipping, sweep center, context length, and StaticLM input mode where changed from the initial sweep), and grids using fitted rates (`column`, `ablation`) also embed `fit_tag` so refits never reuse runs from older fits. The model config must be a path inside the run root. `fit TABLE.csv` reads a single-recipe sweep export (rejecting missing recipe columns or mixed tags, configs, schedules, optimizer settings, batches, budgets, or data paths), estimates each size's optimal rate from the vertex of a parabola in log LR, and fits a linear law for `log LR*` vs. `log N_trainable` per family; hand-written fit JSONs without a recipe tag skip recipe validation. A grid at fitted rates refuses a fit from a sweep of another recipe tag, which includes `--warmup`, `--static_input`, and `--table`. `grid column --budget B --lr_fit FIT.json` emits one data budget at the fitted rates. Both `lr_sweep` and `column` accept `--model_config` with `--size_overrides` (`{d}`, `{layers}`, `{heads}`, `{ffn}`) and `--schedule cosine:<floor>` or `wsd:<decay share>` (defaults: Llama body, `wsd:0.3`).

`--warmup` (default `tokens`) switches warmup either to a fixed optimizer-step count or, with `tokens:K` (`K` a positive integer; `tokens` corresponds to `K = 1`), to `min(K x StaticLM's trained tokens, 20% of run tokens)` across every family, entering the recipe tag when given and rejecting warmups that equal or exceed total steps or overlap the `wsd:<share>` decay phase (`warmup + round(share x steps) > steps`). `--static_input_lr m` (default `1`, omitted from flags and tag when `1`) passes `--input_lr_multiplier m` only to the `static` family (not to the learned-embedding `twin` baseline; with `--static_input static` it scales the projection alone because the table rows are frozen). Grids that disallow alternate inputs, omit `static`, sweep `--input_lr_multipliers` on `static`, or include `init-*` / `transplant-*` / `foreign-*` families reject `--static_input_lr`.

`--static_input` (default `static_small`; also `static` or `static_norm`) switches the `static` family's input layer across any compatible grid (`lr_sweep`, `column`, `flagship`, `canary`, `rates`), keeping the family name `static` under a new recipe tag (`static` uses frozen 256-dim rows plus a projection with no learned 64-dim table; warmup and sweep center for all families, including `twin`, follow that StaticLM's trainable parameter count: with the Llama body, `4,235,608` at `S0` and `107,858,264` at `S7`, giving warmups at context 2,048 of `16` and `411` steps vs. `23` and `418` under `static_small`). Single-factor comparison grids (`ablation`, `objective`, `arch2`, `arch3`, and the block-diffusion grids in `block_grid`) reject alternate `--static_input` and `--table` settings so `static` stays anchored to `static_small` on `potion-base-8M` (otherwise `static` in `ablation` would duplicate `static-norm`). `--table` (default `8m`; also `2m`, `32m-cut`, `32m`) selects another pinned static table (`scaling.TABLES`), counted by `table --static_input --table`: `potion-base-2M` (width 64, same 29,528-token vocabulary); `potion-base-32M` truncated to its first 29,528 rows (matching `potion-base-8M` token IDs one-for-one and reading `potion-base-8M`'s tokenizer via `--tokenizer_name_or_path` and token blocks); or full `potion-base-32M` (`63,091` tokens with its own tokenizer on `data/token_blocks_potion32m/fineweb_<file>` from `config/grid/token_blocks_potion32m.json`, shards `000-002` so far, where each token covers ~4% more text than `potion-base-8M` and validation uses the same 3,000 documents of `007`: `966` sequences of 2,048 tokens vs. `1,008` under `potion-base-8M`). Table width and vocabulary size determine projection and output parameter counts, warmup, learning rate, and recipe tag; families bound to `potion-base-8M`-derived tables (`normperm` and `*_2m` outputs) reject `--table`. `grid rates --budget B --rates S0=<lr> S4=<lr> ... [--lr_multipliers ...]` runs explicit per-size learning rates (hashed into the grid name) instead of a fitted law, such as evaluating a new table at `potion-base-8M`'s optimal rates. To compare models across tokenizers, `python -m staticlms_research.characters` counts evaluated characters (verifying block alignment against StaticLM) and `staticlms_research.export --characters COUNTS...` adds `bits_per_character` (`CE x (block size - 1) x blocks / (ln 2 x scored characters)`) and `vocab_sha256` from the unique matching character count, while exported `tokenizer_name_or_path` flags distinguish `32m-cut` from `32m`.

In every grid, the largest model size is placed in tier 1. `grid flagship --lr_fit FIT.json --families F --sizes S [--gpus 1|2]` emits the 0.5T-token run (`1,907,349` steps of `128 x 2,048`) over `config/grid/token_blocks_flagship.json` (`data/token_blocks/fineweb_flagship_<n>`, FineWeb crawls excluding validation documents) on 1 or 2 GPUs of a single node under DDP (default 2, launched with `NPROC` processes), split into 195-hour Slurm chunks with hourly checkpoints, six permanent weight snapshots between fractions `0.0226` and `0.723`, and a full resumable checkpoint at `90%`.

**Families.** Grid runs are organized by model family (`FAMILIES` in `scaling.py`), each specifying input and output layers (`INPUTS`, `OUTPUTS`), any custom backbone/config, and which family's fitted learning-rate law to evaluate at its own trainable parameter count. `static` (StaticLM with `static_small`) and `twin` (the matched baseline with a standard learned token embedding table) are the default families in every grid. Control families isolate specific design factors: `trained` (`static_small_trained`, unfreezing the static rows initialized from the table under `twin`'s LR law); `factored` (`small_only_norm`, a learned 64-dim table plus projection followed by LayerNorm initialized at gain 0.02 under StaticLM's LR law, training `254 d` fewer parameters than StaticLM: `0.51%` at `S2` and `0.18%` at `S7`, recorded in `FAMILIES['factored'].note` and exported `family_note`); `tied` (`learned` input with `tied` output, swept on its own via `grid lr_sweep --families tied`); `normperm` (StaticLM reading `data/static_tables/potion-base-8M-normperm20-s0`, generated by `python -m staticlms_research.stratified_table` by permuting `potion-base-8M` rows within 20 equal-count L2-norm strata using seed 0, under StaticLM's LR law); and `static-normperm` (the same permuted table paired with `--static_input static`, rejected under other input modes).

`grid ablation --lr_fit FIT.json` (`S2`, `0.706B` tokens, seeds `0-2`) sweeps input variants (`static-init`, `small-only`, `static-frozen`, `static-unit`, `static-norm`, `factored`), output variants (`out-small64`, `out-init2m`, `out-small2m`, `out-unit2m` using `potion-base-2M` rows), positional variants (`lfm2-nope` without RoPE and `lfm2-sinus` with fixed sinusoidal embeddings in `staticlms_research.position_bodies` under `config/model/lfm2/`, plus `llama` and `llama-nope`), and the recurrent `lstm` body (`staticlms_research.recurrent_body`: pre-norm residual LSTM layers matched to the Llama body's parameter count, 6 layers at `S2` via `config/model/lm_lstm6.json` and `text_config_overrides`, timed on ONNX decode by `tools/recurrent_step_onnx.py`). `gpt2_nopos` and `gpt2_sinusoidal` (`config/model/lm_gpt2_nopos.json`, `lm_gpt2_sinusoidal.json`) belong to preliminary GPT-2 experiments rather than sweep families.

Architecture-exploration pilots live outside the default grids. `grid arch2 --families ...` (`S2`, `0.353B` tokens, sweeping StaticLM at `x1, x2, x4` of sweep center and `twin` at `x0.71, x1.41, x2.83` via `--static_rates` / `--twin_rates`, with optional `llama`, `llama-twin`, `static`, `twin` references) tests constant-state `mixer_body` stacks (`rwkv7` from `staticlms.models.mixer_body` plus research mixers `conv`, `delta`, `mlstm`, and hybrid attention-delta `hymba` registered by `staticlms_research/mixer_body.py`; families `cd`, `rwkv7`, `mlstm`, `hymba` and their `-twin` counterparts in `config/model/arch2/` from `python -m staticlms_research.scaling arch2-configs`) and input-convolved Llama (`staticlms_research/front_conv.py`, `llama_frontconv`; families `llama-conv4`, `llama-conv1`, and `-twin`), benchmarked by `tools/mixer_step_onnx.py` (`--length`, interleaved with GPT-2, Llama, and LFM2 ONNX exports) and `tools/train_step_time.py`. `grid arch3 --families ...` (`S2`, `0.353B` tokens, StaticLM at `x0.5, x0.71` and `twin` at `x0.71` alongside `static` and `twin` references) tests hashed bigram/trigram input extensions (`input_variants.NgramInput`, `static_small_ngram` and `_frozen` with two `262,139 x 32` tables, trained or frozen at their random initialization; families `ngram-learned`, `ngram-frozen`) and weight-shared looped Llama (`loop_body.py`, `llama_loop` running layers twice in `llama-loop2` and `llama-loop2-twin` vs. unshared 8-layer `llama-deep2`), benchmarked by `tools/arch3_step_onnx.py`.

`grid column` accepts `--families`, `--sizes`, and optional sensitivity axes omitted from run names unless given: `--lr_multipliers` (`lr`: `x0.5` to `x2` of fitted rate), `--input_lr_multipliers` (`inlr`: `input_lr_multiplier`), and `--data_seeds` (`data`: `data_seed` varying batch order apart from weight initialization `seed`; when omitted, `--seed n --data_seed n` shares `seed`). `grid canary --families ...` runs a 300-step (`--steps`) smoke check at `S2` (`0.706B` recipe shortened to 300 steps at the sweep center rate). Exported columns (`family`, `family_note`, `config_overrides`, `config_name`, `static_model_name_or_path`, `output_static_model_name_or_path`, `input_lr_multiplier`) and `_d<n>_` in run names distinguish all families and sensitivity axes. Runs that pass `--static_model_name_or_path` require a runner script that does not append the default `potion-base-8M` path on its own.

**Starts of StaticLM.** Initialization and layer-transplant families vary only how StaticLM (`--static_input static`) is initialized, keeping StaticLM's flags and learning-rate law (`rate_at='static'`, evaluated at StaticLM's trainable parameter count rather than each family's own): `init-table` (`static_init`, copying the static table into a trainable table with identical projection and body initialization at the same seed, adding `29,528 x 256` trainable parameters) and `init-random` (identical except initializing the table from Gaussian rows of median L2 norm 1 drawn via `--static_table_random_seed 0` on a dedicated RNG). `transplant-frozen` and `transplant-trained` load the input projection and first backbone layer from a donor checkpoint (`grid column --donor DIR --sizes S`, run-root-relative, single size, donor families only, tagged `_from<6 hex>`; backed by `--transplant_from DIR` in `staticlms_research/transplant.py`, which rejects mismatched tensor shapes, input modes, non-kernel body configs, or static tables) while initializing upper layers from scratch. `foreign-frozen` and `foreign-trained` copy only the first backbone layer (`--transplant_layer_only true`) from a learned-embedding baseline (`twin`) donor trained on the same vocabulary, forcing a fresh random projection to map static rows into that layer's input space (donor body config and tensors must match; donor input and table are ignored). `--freeze_transplant true` excludes transplanted layers from the optimizer, though `params_trainable` in `export` (counted from saved tensors) still includes them. Grids with these families require `--static_input static` and follow `--table` (copying or truncating the selected table and requiring `transplant-*` donors to match it).

## RWKV-7 with FLA's kernel

The `rwkv7` mixer in `staticlms.models.mixer_body` computes block recurrence by default with `dplr_chunked` in plain float32 PyTorch, which requires no custom kernel but runs several times slower than the Llama body at 2,048 tokens. Setting `rwkv7_kernel: fla` in `text_config` (or `--text_config_overrides rwkv7_kernel=fla`) switches CUDA training to flash-linear-attention's chunked Triton kernel `chunk_rwkv7` (bf16 inputs under autocast, float32 decay, and FLA's default chunk size of 16; chunk size 64 from FLA's own RWKV-7 layer was 5.8x slower on an A100). Install it via the `fla` extra (`fla-core>=0.6.0,<0.7`); without it, CUDA forward passes raise an `ImportError` naming the package. `config.json` records `rwkv7_kernel`, while CPU execution, single-step decoding, and ONNX export always use the plain PyTorch recurrence, so checkpoints trained with `fla` load, evaluate, and export on CPU without FLA installed. `dplr_chunked` remains the default so existing configs do not change. On one A100 80GB, a compiled `128 x 2,048` step at `S2` takes 385.6 ms with `fla` vs. 232.6 ms for the Llama body (`dplr_chunked`: 1,688 ms). Tests at 10 and 133 positions check float32 recurrence parity (relative error `< 2e-3`, catching sign or chunk-boundary bugs) and 3-layer bf16 autocast logits and gradients in eager and compiled modes (verifying FLA stays within 2x of the bf16 input-rounding perturbation in the logits and the median gradient); these tests skip when CUDA or FLA is unavailable. `tools/train_step_time.py` benchmarks full training steps with `--batch`, `--block`, and `--no_compile`.

## Block generation

Research modules for generating multiple tokens per forward pass via block diffusion. `staticlms_research/block_diffusion.py` trains `StaticLMForCausalLM` as a block-diffusion denoiser (BD3-LM): `--block_diffusion_size L` replaces next-token prediction, `--block_diffusion_rates LOW HIGH` sets the mask-rate range (defaulting to BD3-LM's schedule for `L = 4` and `16`, and `0 1` otherwise), validation loss reports the variational bound in nats per token, and `config.json` records `L` and the mask token. `--init_from DIR` initializes training from an existing checkpoint. `block_sampler.py` implements exact float64 sampling, the commit rule, and block decoding on both PyTorch and ONNX (`export_onnx_model(..., scores='chosen')`). `block_grid.py` generates pilot and full sweep grids on the causal-LM scaling recipe (`grid --help`, `list`); `gen_eval.py` extracts prompts, samples continuations, and scores generations; `block_likelihood.py` computes the test bound and provides an lm-evaluation-harness adapter; and `tools/p3_cpu_bench.py` (the block-diffusion CPU benchmark script) measures call and generation latency on exported graphs.

`gen_eval score --postprocess module:function` passes text through `f(prompt, continuation) -> str` (a custom callable or `staticlms.truecasing:restore_case`, loaded the same way as `staticlms serve --postprocess`) before external-judge NLL and MAUVE scoring. In an initial check on 100 validation reference texts (64-token prompts, 256-token continuations, single CPU run), applying the rule-based sentence-case function from the generation guide worsened GPT-2 Large judge NLL on human references compared with raw lower-cased text: mean continuation NLL per judge token rose from 3.2375 (unprocessed lower-case) to 3.2903 with only the continuation processed (`+0.053`, 95% interval `+0.040` to `+0.065`) and 3.2804 with both prompt and continuation processed (`+0.043`, `+0.031` to `+0.055`), corresponding to `+0.0114` and `+0.0090` nats per continuation character (measured with a one-off script calling `gen_eval.texts` and `judge_nll`). Benchmark runs therefore omit `--postprocess` unless a measurement shows a function that helps; `staticlms.truecasing:restore_case` can be passed the same way and has not yet been benchmarked with GPT-2 Large. When `--postprocess` is set, the judge scores `f('', prompt)` followed by `f(prompt, continuation)` (the better of the two variants above; their `0.010` gap was not tested on its own), MAUVE reads processed continuations for both model samples and references, and token-ID metrics (in-family judge NLL, entropy, `seq-rep-4`, `distinct-n`) remain unchanged. Output JSON records `"postprocess": {"function": "module:function", "judge_prompt": "postprocess('', prompt)"}`; when omitted, the key is absent and output matches earlier runs byte-for-byte. Unlike `staticlms serve` (which receives client prompts with original casing), `gen_eval` passes `prompt` decoded from lower-cased token blocks, because no cased original exists. Scores with and without `--postprocess`, or with different functions, are not comparable.

## DeepSpeed AutoTP

The training entry point also runs DeepSpeed AutoTP tensor parallelism, which splits each layer's weights over the GPUs of a group that reads the same batch. It has only been checked with `model_type: rescan` and is an error for the other models; DDP and ZeRO (see [docs/en/guides/distributed.md](../docs/en/guides/distributed.md)) are not restricted by model. Under AutoTP the ranks of one tensor-parallel group read the same batch, and the Trainer makes one group of all processes, so the data-parallel count by which `global_batch_size` is divided is 1 (`autotp_size` must equal `WORLD_SIZE`).

| | What is split | Use when |
|---|---|---|
| DDP | The batch. Every GPU holds the whole model and optimizer state | The model fits on one GPU. The default choice |
| DeepSpeed ZeRO-1 / 2 | The batch, plus the optimizer state (1) and the gradients (2) | The optimizer state does not fit |
| DeepSpeed AutoTP | Each layer's weights. Every GPU of a group reads the same batch | One step is too slow even at a small per-GPU batch and the model is wide enough to split |

For the decoders, splitting the batch was faster than splitting the layers in every comparison measured (see [Measurements](#measurements)). The one comparison with the same engine and precision settings is on 2 GPUs under DeepSpeed: ZeRO-1 took 0.0297 s/step and AutoTP with the vocabulary split 0.0400. The other AutoTP comparisons are against the Trainer's DDP, so they also compare DeepSpeed with the Trainer. The fastest configuration measured was DDP with `torch_compile` (3.0 times one GPU on 4 GPUs). AutoTP pays off only with the vocabulary split, because the output layer is most of the step, and it is the choice only when the model no longer fits on one GPU.

```bash
PYTHONPATH=research torchrun --standalone --nproc_per_node=2 -m staticlms_research.train \
    research/config/train/distributed.yaml --deepspeed research/config/train/ds_config/ds_zero0_tp.json
```

`research/config/train/ds_config/ds_zero0_tp.json` splits each Transformer block over `tensor_parallel.autotp_size` GPUs with `partition_config`:

| Parameter | Split | Effect |
|---|---|---|
| `backbone.layers.*.attn.qkv.weight` | column, `shape: [3, -1]` | Each rank gets the q, k and v rows of whole heads |
| `backbone.layers.*.attn.out.weight` | row | Partial outputs are summed over the group |
| `backbone.layers.*.mlp.0.weight` | column | Each rank gets a slice of the 4H hidden units |
| `backbone.layers.*.mlp.2.weight` | row | Partial outputs are summed over the group |

`vocab_parallel_lm_head: true` splits the output layer over the vocabulary, and the loss is computed from the vocabulary shards (DeepSpeed's distributed cross-entropy) without gathering full logits. `vocab_parallel_embedding: true` does the same for the input token embedding. Without these two flags the output layer and the embeddings stay whole on every rank. Everything else (conditioning, position embeddings, LayerNorms) stays whole.

For this, the decoder follows AutoTP's rules. The output layer is an `nn.Linear` named `lm_head`, and the loss goes through the model's `loss_function` hook, which AutoTP replaces with the vocabulary-parallel loss. The attention takes the head count from the qkv output instead of the input width. The static table is a frozen parameter rather than a buffer, because AutoTP's save (DeepSpeed 0.20.2, `_replace_module_consolidated_state_dict`) gathers parameters only and would leave the table out of the saved model. None of this changes the state dict keys or the numbers: saved models from earlier versions load as before, and `research/tools/check_prelim_parity.py` still matches the prototype within 1e-5.

### Constraints

- AutoTP gives each rank whole attention heads: `num_attention_heads` must be divisible by `autotp_size` (an error otherwise), so 4 heads allow at most 4 ranks.
- AutoTP needs Transformer layers. The `gru` and `lstm` backbones and `num_hidden_layers: 0` are errors.
- AutoTP needs `zero_optimization.stage3_gather_16bit_weights_on_model_save: true`, without which the Trainer saves no model weights (an error otherwise). The model saved at the root of `output_dir` is whole and loads on one GPU.
- The Trainer's AutoTP makes one tensor-parallel group of all processes and hands every process the same batch, so AutoTP cannot be combined with data parallelism here. `autotp_size` must equal the number of processes (an error otherwise; `research/config/train/ds_config/ds_zero0_tp.json` is for 2 GPUs). DeepSpeed advises against resuming a DeepSpeed checkpoint with a different `autotp_size` or number of GPUs; resume with the same layout.
- StaticLMs' `num_input_tokens_seen`, `tokens_per_second` and `samples_per_second` count the shared batch of the AutoTP ranks once. With `include_num_input_tokens_seen` on, the Trainer's `num_input_tokens_seen` and `train_tokens_per_second` count each rank's copy of the batch, so they are `autotp_size` times too large (see [training.md](../docs/en/guides/training.md#token-counts)). The `optimizer/*` statistics cover only the part of the parameters each process holds.

### Measurements

All runs: NVIDIA A100-SXM4-40GB on one node, the default recipe (`research/config/train/distributed.yaml`: one Transformer layer, hidden 256, residual conditioning, 32-token windows, `global_batch_size: 1024`, WSD with the cosine decay the config had then (it now decays linearly, see [training.md](../docs/en/guides/training.md#learning-rate-schedules)), 10,000 steps, but with accelerate's default `dispatch_batches: true`; precision in [Precision of these runs](#precision-of-these-runs)), DeepSpeed 0.20.2, torch 2.15.0, transformers 5.24.1. dev CE is `staticlms eval` on the first 4,000 windows of `valid.bin` (the token file of the pipeline before `datasets`; the same blocks as the first 4,000 of WikiText-103's validation split with `add_special_tokens: false`, up to the remainders described in [training.md](../docs/en/guides/training.md#data)). Step time is the mean `seconds_per_step` of the logging intervals after the first; tokens/s is `tokens_per_second` over the same intervals. Peak memory is `max_memory_allocated` on rank 0. Training time is the Trainer's `train_runtime`. Each configuration ran once, and other jobs shared the node, so differences of a few percent are within noise.

| Configuration | GPUs | Mixed precision | dev CE | tokens/s | s/step | Speed-up | Peak memory (GiB) | Training time (s) |
|---|---|---|---|---|---|---|---|---|
| One GPU | 1 | Trainer `bf16` | 2.1891 | 621,000 | 0.0527 | 1.00 | 11.39 | 528 |
| DDP | 2 | Trainer `bf16` | 2.1884 | 997,000 | 0.0329 | 1.60 | 5.86 | 330 |
| DDP | 4 | Trainer `bf16` | 2.1878 | 1,486,000 | 0.0222 | 2.38 | 3.07 | 223 |
| AutoTP, vocabulary split | 2 | DeepSpeed `torch_autocast` | 2.1888 | 820,000 | 0.0400 | 1.32 | 5.88 | 401 |
| AutoTP, vocabulary split | 4 | DeepSpeed `torch_autocast` | 2.1880 | 1,283,000 | 0.0255 | 2.06 | 3.07 | 258 |
| AutoTP, no vocabulary split | 2 | DeepSpeed `torch_autocast` | 2.1900 | 651,000 | 0.0503 | 1.05 | 11.32 | 510 |
| AutoTP, no vocabulary split | 4 | DeepSpeed `torch_autocast` | 2.1898 | 652,000 | 0.0503 | 1.05 | 11.26 | 506 |
| ZeRO-1 | 2 | DeepSpeed `torch_autocast` | 2.1889 | 1,104,000 | 0.0297 | 1.78 | 5.78 | 298 |
| One GPU, `torch_compile` | 1 | Trainer `bf16` | 2.1898 | 1,076,000 | 0.0305 | 1.73 | 5.98 | 313 |
| DDP, `torch_compile` | 2 | Trainer `bf16` | 2.1894 | 1,491,000 | 0.0220 | 2.40 | 4.96 | 239 |
| DDP, `torch_compile` | 4 | Trainer `bf16` | 2.1877 | 1,888,000 | 0.0175 | 3.02 | 2.62 | 195 |

Every dev CE is within 0.002 of the one-GPU run (and within 0.004 of 2.1868, the same recipe trained with the first version of StaticLMs), so splitting the batch or the layers did not change the result.

#### Precision of these runs

Every run kept the weights, the static table and the optimizer state in float32 and ran the matrix products in bfloat16 under `torch.autocast`. None used DeepSpeed's own `bf16` mode. The runs reached autocast by two switches:

- **Trainer `bf16`** (one GPU and DDP rows): `bf16: true` from `research/config/train/distributed.yaml`. DDP all-reduces float32 gradients.
- **DeepSpeed `torch_autocast`** (AutoTP and ZeRO-1 rows): `--bf16 False` with `"bf16": {"enabled": false}` and `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}` in the DeepSpeed config, which the example configs used when these runs were made (see [docs/en/guides/distributed.md](../docs/en/guides/distributed.md#deepspeed)). Under ZeRO, DeepSpeed 0.20.2 then reduces the gradients of `nn.Linear` weights in bfloat16. AutoTP as run here exchanges no gradients, because every rank reads the same batch.

So both groups run the forward and backward passes under the same autocast setting, but a row of one group differs from a row of the other in two more ways than the split: the engine that runs the step (DeepSpeed or the Trainer's DDP) and, for ZeRO-1 against DDP, the precision of the gradient exchange. Compare within a group to see the effect of the split alone; a gap between groups may come from any of the three.

#### Where one step goes

One GPU, the same model and batch under bfloat16 autocast, timed with CUDA events over 200 steps after 50 warm-up steps, without overlap (milliseconds per step):

| Part | 1 layer, hidden 256 | 8 layers, hidden 256 | 8 layers, hidden 1024 |
|---|---|---|---|
| Data (waiting for the next batch) | 0.5 | 0.5 | 0.5 |
| Forward, embeddings and Transformer | 1.9 | 9.3 | 46.2 |
| Forward, output layer and loss | 17.3 | 17.2 | 22.4 |
| Backward, output layer and loss | 23.4 | 23.4 | 34.0 |
| Backward, the rest | 3.5 | 23.6 | 112.5 |
| Optimizer (clipping and AdamW) | 0.6 | 0.7 | 4.9 |
| Total, without data | 46.8 | 74.3 | 220.0 |

With one layer, the output layer (29,528 classes for 32,768 positions) and its loss take 87% of the step. Data loading is not the limit.

#### Deeper and wider models

1,000 steps, speed only (s/step, speed-up over one GPU of the same model). The one-GPU and DDP columns use the Trainer's `bf16`, the AutoTP columns DeepSpeed's `torch_autocast`, as in the table above:

| Model | One GPU | DDP 2 | DDP 4 | AutoTP 2, vocab | AutoTP 4, vocab | AutoTP 2, no vocab | AutoTP 4, no vocab |
|---|---|---|---|---|---|---|---|
| 8 layers, hidden 256, 4 heads | 0.0821 | 0.0607 (1.35) | 0.0522 (1.57) | 0.0750 (1.09) | 0.0602 (1.36) | 0.0857 (0.96) | 0.0806 (1.02) |
| 8 layers, hidden 1024, 16 heads | 0.2264 | 0.1300 (1.74) | 0.0797 (2.84) | 0.2006 (1.13) | 0.1435 (1.58) | 0.2130 (1.06) | 0.1769 (1.28) |

DDP stays ahead. AutoTP gains more as the layers get wider, but at hidden 1024 it is still well behind DDP. No DeepSpeed data-parallel run was made at these sizes, so these gaps also include the engine difference.

#### Why some configurations did not speed up

- **AutoTP without the vocabulary split** (measured: 1.05 times on both 2 and 4 GPUs, and the same peak memory as one GPU). Every rank computes the whole output layer and loss for the whole batch, which is most of the step, so splitting the Transformer layer saves little.
- **AutoTP with the vocabulary split, behind DDP** (inferred from the step breakdown, not profiled under AutoTP). Every AutoTP rank still runs the embeddings, conditioning and LayerNorms for the whole batch, and each split layer and the vocabulary-parallel loss add an all-reduce of activations in the forward and backward passes. DDP splits all of the work and communicates once per step. AutoTP is also behind ZeRO-1, which runs on the same engine with the same precision settings (2 GPUs: 0.0400 against 0.0297 s/step), so on 2 GPUs the engine alone does not explain the gap. On 4 GPUs and for the deeper models, AutoTP was compared only with the Trainer's DDP.
- **DDP below linear** (2.38 times on 4 GPUs; cause not measured). A guess: costs that do not shrink with the per-GPU batch, such as the Trainer's per-step overhead (the bare loop above takes 46.8 ms against the Trainer's 52.7 ms) and the gradient all-reduce.
- **ZeRO-1 ahead of DDP** (measured once, 0.0297 against 0.0329 s/step; cause not measured). This comparison is confounded: the two runs differ in the engine and in the gradient precision as well as in sharding the optimizer state. A guess: the bfloat16 gradient reduction (half the bytes of DDP's float32 all-reduce) and each rank updating only its half of the optimizer state.
- **torch.compile** (measured: 1.73 times, peak memory 11.39 to 5.98 GiB). The likely reason (inferred): compilation fuses the float32 cast of the logits with the cross-entropy, so the float32 copy of the 32,768 x 29,528 logits is not written to memory, and that part dominates the step.

Not measured: AutoTP against data parallelism on the same engine with 4 GPUs and with the deeper models (for example ZeRO-1 with the same `torch_autocast` config), and DDP against ZeRO-1 with the same gradient precision.

## `dispatch_batches` with a stream

`dispatch_batches` decides how accelerate hands an iterable dataset, such as `streaming: true`, to several processes: `true` (accelerate's default for an iterable dataset) has rank 0 read the blocks of every rank and send each rank its slice, `false` has every rank read the whole stream and keep its own slice (see [docs/en/guides/distributed.md](../docs/en/guides/distributed.md#data-loading)). `examples/config/train/lm_static_distributed.yaml` sets `false` because it was faster in every paired run below.

These runs are not those of [Measurements](#measurements). They trained the ReScan decoder's default recipe (`research/config/train/distributed.yaml`) for 1,000 steps with DDP on 2 and 4 GPUs of one node, reading the endless window stream that StaticLMs read before the `datasets` pipeline, an iterable dataset like `streaming`. Each setting ran 4 times, alternating with the other. The record of these runs does not state the GPU model or the software versions. Step time in s/step:

| GPUs | `true` (rank 0 reads), s/step | `false` (every rank reads), s/step |
|---|---|---|
| 2 | 0.0333, 0.0342, 0.0355, 0.0352 (mean 0.0346) | 0.0320, 0.0322, 0.0324, 0.0339 (mean 0.0326) |
| 4 | 0.0215, 0.0240, 0.0231, 0.0228 (mean 0.0228) | 0.0208, 0.0216, 0.0224, 0.0224 (mean 0.0218) |

Reading the windows cost little either way (0.5 ms per step on one GPU, done by the data loader workers). The likely cost of `true` (inferred, not profiled) is that every step waits for rank 0 to send the batch layout (`broadcast_object_list`) and then the batch itself. An earlier 200-step smoke run on 2 GPUs showed the opposite order (0.0332 against 0.0346 s/step, three logging intervals), so the gap is small. The 10,000-step DDP runs of [Measurements](#measurements) used `true`, accelerate's default.

## Extending

### Add a conditioning mode

1. In `research/staticlms_research/rescan/conditioning.py`, add a member to `Conditioning`, for example `GATED = 'gated'`.
2. Write an `nn.Module` with `__init__(self, embedding_size, hidden_size)` and `forward(self, sentence_embedding, target_rows) -> (B, T, H)`. Position `t` may only use `target_rows[:, :t]`.
3. Add it to `CONDITIONINGS`.
4. Add a case to `test_logits_do_not_depend_on_later_tokens` (it is parametrized over `Conditioning`, so it picks up the new member automatically) and a test of the vector your module should produce.

`ReScanConfig` accepts the new name as soon as the enum has it.

### Add a backbone

1. In `research/staticlms_research/backbones.py`, add a member to `Backbone`.
2. Write an `nn.Module` whose constructor takes `(hidden_size, num_hidden_layers, num_attention_heads, max_position_embeddings)` and whose `forward` maps `(B, T, H)` to `(B, T, H)` causally.
3. Add it to `BACKBONES`. Use `functools.partial` if one class serves several names, as `RecurrentBackbone` does for `gru` and `lstm`.
4. If it uses module types other than `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.GRU` and `nn.LSTM`, extend `ExperimentalPreTrainedModel._init_weights` (`research/staticlms_research/base.py`) so `from_pretrained` can initialize missing weights.
5. To support `activation_checkpointing`, make each repeated layer a `transformers.modeling_layers.GradientCheckpointingLayer` and pass the hidden states to it positionally, as `TransformerLayer` does. A backbone without such layers rejects `activation_checkpointing`.

### Add a learning-rate schedule

Schedules that `transformers` ships are already available through `lr_scheduler_type`. For a new one:

1. In `research/staticlms_research/schedulers.py`, write `get_<name>_schedule(optimizer, num_warmup_steps, num_training_steps) -> LambdaLR`.
2. Add it to `CUSTOM_SCHEDULERS`.
3. Select it with `custom_lr_scheduler: <name>`. Custom schedules take no `lr_scheduler_kwargs`; register a separate name for each variant.

### Not included

The preliminary experiment explored more than these models implement. These pieces were left out on purpose; add them through the registries above when a study needs them.

- Order-weighted sums as a second target for the decoder (`target co` in `sd.py`): a conditioning mode that takes an extra vector. `SpanLM` has them (`target: content_order`); with `plan: oracle` and `max_position_embeddings` equal to `span_length` it is the prototype's sentence-vector run with `--target co`.
- Sequence-to-sequence decoders and other sentence-vector formats (mean, L2-normalized): a conditioning mode or a preprocessing step that changes how `z` is built.
- Training-time noise on the decoder's sentence vector: `forward` already takes `noise_std`; a training option would pass it. `SpanLM` has it for true span vectors (`plan_noise`).
