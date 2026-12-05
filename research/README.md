# Research code

This directory holds the research models and tools that StaticLM was built with. They are not part of the `staticlm` package: the wheel and the sdist leave `research/` out, and `import staticlm` does not load anything from it.

- `staticlm_research/`: the package `staticlm_research`. The ReScan decoder (`ReScanDecoder`, `model_type: rescan`) and the two-stage language model (`SpanLM`, `model_type: span_lm`) with their backbones and conditioning modes; the `prelim_cosine` schedule (`schedulers.py`); `ResearchTrainingArguments` (`custom_lr_scheduler`, `decay_all_parameters`, DeepSpeed AutoTP) and `ResearchTrainer`; `ResearchEvalArguments` (`noise_ratios`, `greedy`, `flow_steps`) and the metrics of the research models (`evaluation.py`); the entry points `staticlm_research.train` and `staticlm_research.evaluate`. `import staticlm_research` registers `rescan` and `span_lm` with the Auto classes.
- `config/`: the model JSON files, training and evaluation YAML files of these models, and the AutoTP DeepSpeed config `train/ds_config/ds_zero0_tp.json`.
- `tools/check_prelim_parity.py`: the parity check against the preliminary prototype (section 1 below). The prototype is not on `main`: it is kept under `research/prelim/` at the tag [`archive/prelim-2026-12-04`](https://github.com/iamtatsuki05/staticlm/tree/archive/prelim-2026-12-04/research/prelim).
- `staticlm_research/sweep.py` and `config/sweep/`: grids of runs and their launcher ([Sweeps](#sweeps)); `staticlm_research/export.py`: the table of finished runs for a paper; `staticlm_research/analyses.py`: the analyses of a saved run that need no training (CPU time, the stored table, loss by token); `staticlm_research/scaling.py`: the grids of the scaling paper and its learning-rate fit. `staticlm_research/position_bodies.py`, `staticlm_research/recurrent_body.py` and `staticlm_research/stratified_table.py`: the position variants and the recurrent body of its ablations and the permuted table of its controls ([Sweeps](#sweeps)).
- `staticlm_research/downstream.py` and `tools/check_blimp_by_hand.py`: downstream evaluation through lm-evaluation-harness ([Downstream evaluation](#downstream-evaluation)).
- `tests/`: the tests of all of the above.

## Running

`staticlm_research` is not installed. After `uv sync`, run it from the repository root with `research` on `PYTHONPATH`:

```bash
PYTHONPATH=research uv run python -m staticlm_research.train research/config/train/default.yaml
PYTHONPATH=research uv run python -m staticlm_research.evaluate research/config/eval/default.yaml
uv run pytest research/tests
```

The two entry points read a config file and flags as `staticlm train` and `staticlm eval` do (see [docs/en/guides/configuration.md](../docs/en/guides/configuration.md)), take the arguments in [Configuration](#configuration) as well, and also train and score `static_lm` models. One process per GPU:

```bash
PYTHONPATH=research torchrun --standalone --nproc_per_node=<GPUs> -m staticlm_research.train \
    research/config/train/distributed.yaml
```

pytest puts `research` on its path (`pythonpath` in `pyproject.toml`), so `uv run pytest` and `uv run tox` run these tests together with StaticLM's.

## Reproducing the preliminary experiment

StaticLM was extracted from a one-file prototype, `sd.py`. The prototype, with `flow.py`, its helper scripts and the seq2seq experiment `s2s/`, is no longer on `main`; it is kept under `research/prelim/` at the tag `archive/prelim-2026-12-04`. Three checks tie the two together: the same weights give the same logits, the same corpus gives the same token files, and the same training settings give the same dev cross-entropy.

### 1. Same weights, same logits

`research/tools/check_prelim_parity.py` imports `sd.py`, builds its models, randomizes every weight, copies the weights into the matching StaticLM model, and compares logits and loss on one batch in float32:

- the decoder: `Span` (`--mode span --plan true --target c`) against `ReScanDecoder`, for five backbones (Transformer with 0, 1 and 4 layers, GRU 1, LSTM 1) and the three conditionings;
- the two-stage language model: `Span` (`--mode span` and `--mode planner`) against `SpanLM`, and `flow.py` against `SpanLM` with `plan: flow` (see below).

The prototype is taken from the tag into a directory outside the checkout:

```bash
mkdir -p /tmp/prelim
git fetch origin tag archive/prelim-2026-12-04  # only in a clone without tags, such as a shallow one
git archive archive/prelim-2026-12-04 research/prelim | tar -x -C /tmp/prelim
PYTHONPATH=research uv run python research/tools/check_prelim_parity.py --sd_path /tmp/prelim/research/prelim/sd.py \
    --output research/tests/data/prelim_rescan_parity.npz \
    --span_output research/tests/data/prelim_span_parity.npz
```

All 15 decoder cases agree within 4.8e-7, all 22 two-stage cases agree within 3.6e-7, and the 4 flow cases agree exactly (tolerance 1e-5). The `.npz` files store the inputs, weights and `sd.py` outputs, and `research/tests/test_prelim_parity.py` repeats the comparison in CI without `sd.py`.

The language model (`StaticLMForCausalLM`) is no longer checked against `Direct`. Its Transformer is now a transformers model (GPT-2 by default), and it follows transformers in its initialization, in how the labels are shifted and in having no BOS position, so the same weights no longer give `Direct`'s logits. Its numbers are to be measured again (section 3).

#### Option mapping

| `sd.py` | StaticLM |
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

| `sd.py --mode direct` | StaticLM (`model_type: static_lm`) |
|---|---|
| `--in_table learned/static/static_small/static_unit/small_only` | `input_embedding: learned/static/static_small/static_unit/small_only` |
| `--layers N` | `text_config.n_layer: N` (`--text_config_overrides n_layer=N`) |
| `--T 512` | `text_config.n_positions: 512` |
| `--bs 64` | `per_device_train_batch_size: 64` |
| `--max_eval_windows 480 --eval_bs 16` | `max_eval_samples: 480`, `per_device_eval_batch_size: 16` in `examples/config/eval/lm.yaml` |

The GPT-2 layer of the default `text_config` has the same parameters as the prototype's block. The parameter counts in [docs/en/conceptual/architecture.md](../docs/en/conceptual/architecture.md#language-model) are each 256 lower than they were before StaticLM took its Transformer from transformers: there is no BOS row or vector any more (`static_small` and `small_only` also lose the 64-wide BOS row of the small table).

#### Two-stage language model

The check builds `Span` with `--K 4 --T 16 --plan_layers 1` (four spans) for every `--plan` (`joint`, `detach`, `free`, `true`), `--cond` and `--target` with one realizer layer, plus `--plan true --noise 0.3` (both targets), `--mode planner` (both targets), a realizer with 0 layers, and `--lam 0.5 --gamma 0.85`: 22 cases, all within 3.6e-7 (most exactly 0.0). The noise cases run both models in training mode right after the same `torch.manual_seed`, so they draw the same noise.

| `sd.py --mode span` / `--mode planner` | StaticLM (`model_type: span_lm`) |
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

These cases are not stored in `prelim_span_parity.npz`: the 1,024-wide MLP would add about 30 MB per case. CI covers the flow model with behaviour tests only; run the script against `flow.py` after changing `FlowHead`.

| `flow.py` | StaticLM (`plan: flow`) |
|---|---|
| `--code co/c` | `target: content_order/content` |
| `--uncond` | `flow_unconditional: true` |
| `--noise 0.3` | `plan_noise: 0.3` |
| `--plan_layers`, `--layers`, `--K`, `--gamma` | `planner_layers`, `num_hidden_layers`, `span_length`, `gamma` |
| loss `ce + fl` | `plan_loss_weight: 1.0` |
| `--flow_steps 32` and the fixed 8 | `flow_steps: [32, 8]` in `research/config/eval/lm_generation.yaml` |
| `--prefix 256 --gen_spans 8 --eval_windows 256` | `prefix_length: 256`, `max_new_tokens: 64`, `max_eval_samples: 256` |
| evaluator `sv_d_L8.pt` and the direct samples `sv_d_L1/L2/L8` | `evaluator_name_or_path` (an 8-layer `static_lm`); run `staticlm eval` with each direct model as `model_name_or_path` for the `sample_t<T>` rows |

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
  uv run python -m staticlm_research.train research/config/train/prelim_repro.yaml --config_overrides conditioning=$c \
      --output_dir outputs/prelim_$c
  uv run python -m staticlm_research.train research/config/train/default.yaml --config_overrides conditioning=$c \
      --output_dir outputs/wsd_$c
done
for name in prelim_residual prelim_raw wsd_residual wsd_raw; do
  uv run python -m staticlm_research.evaluate research/config/eval/default.yaml \
      --model_name_or_path outputs/$name --output_file outputs/$name/eval.json
done
```

#### Results

Run on one RTX 3090 per run (four runs, about 16 minutes each). These runs used the first version of StaticLM, before the repository was rebuilt as a stack of pull requests, at a commit that predates the change to dataloader worker seeding. The model, data and training code are the same as here, but with `dataloader_num_workers: 4` the current code draws a different batch sequence, so a rerun will not repeat these numbers exactly. Dev cross-entropy is the mean over 4,000 windows of 32 tokens; the bracket is the 95% bootstrap interval over windows.

| Config | Conditioning | Dev CE | Prototype | Difference |
|---|---|---|---|---|
| `prelim_repro.yaml` | `residual` | 2.3338 [2.3172, 2.3510] | 2.3332 | +0.0006 |
| `prelim_repro.yaml` | `raw` | 3.0203 [3.0002, 3.0416] | 3.0339 | -0.0136 |
| `default.yaml` (WSD) | `residual` | 2.1868 [2.1710, 2.2033] | | |
| `default.yaml` (WSD) | `raw` | 2.7771 [2.7576, 2.7979] | | |

Both `prelim_repro` runs are within 0.03 nats of the prototype. The `residual` value 2.3338 also equals, to four decimals, a rerun of the prototype on an A100 (2.3338), but the two are separate runs: the unrounded means are 2.33381 (StaticLM) and 2.33379 (prototype rerun), and the intervals are [2.3172, 2.3510] and [2.3176, 2.3508]. The greedy overlaps also match the prototype closely: bag 0.578 / bigram 0.198 for `residual` (prototype 0.575 / 0.194) and 0.445 / 0.165 for `raw` (0.438 / 0.164). Each number comes from one seed, so the differences include seed-to-seed variation, which these runs do not measure. The WSD rows only record the default recipe as it was then, with a cosine decay, and were not tuned. `default.yaml` now decays linearly (see [training.md](../docs/en/guides/training.md#learning-rate-schedules)), so a rerun of it trains with a different schedule.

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

`generate(sentence_embedding, num_tokens)` decodes greedily. It runs one full forward pass per token, which is cheap at the sentence lengths used here (32 tokens). It is not `transformers`' `GenerationMixin.generate`: `forward` scores token `t` at position `t` with an implicit BOS, while `GenerationMixin` reads the next token from the last position, needs a prompt, and gets its speed from a KV cache this model does not have.

```python
from transformers import AutoModel, AutoTokenizer

import staticlm_research  # registers rescan and span_lm with the Auto classes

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

The Transformer block (`CausalSelfAttention`, `TransformerLayer`) is about 40 lines of code instead of `nn.TransformerEncoderLayer` or a transformers model. Its parameters map one to one onto the prototype's (`att.qkv` to `attn.qkv`, `n1` to `norm1`, and so on; see [State dict keys](#state-dict-keys)), which is what lets `check_prelim_parity.py` load prototype weights and match its logits within 1e-5. `nn.TransformerEncoderLayer` names and splits the projections differently and switches to a fused kernel in eval mode, which would change both the state dict keys and the numerics. The attention itself is PyTorch's `F.scaled_dot_product_attention`, and the recurrent backbones are `nn.GRU` / `nn.LSTM`. StaticLM's language model has no stored prototype reference and uses a transformers model instead.

### Two-stage language model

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

For `span_lm` with `plan: joint` or `detach`, the training `loss` (and the logged `perplexity`, which is `exp(loss)`) includes the weighted regression loss, so it is not a cross-entropy; use `staticlm_research.evaluate` for `ce`. With `plan: flow` it is the cross-entropy plus the weighted flow-matching loss, and the evaluated `ce` is the cross-entropy given the true span vectors.

### Registries and Hugging Face integration

- `staticlm_research.rescan.conditioning.CONDITIONINGS: dict[Conditioning, type[nn.Module]]`
- `staticlm_research.backbones.BACKBONES: dict[Backbone, factory]`

`Conditioning` and `Backbone` are `StrEnum`s. `ReScanConfig` (`model_type = "rescan"`) and `SpanLMConfig` (`"span_lm"`) are `PreTrainedConfig`s. `import staticlm_research` registers them with `AutoConfig`, and `ReScanDecoder` and `SpanLM` with both `AutoModel` and `AutoModelForCausalLM`. Both keep the static table as the frozen parameter `static_table`, which DeepSpeed AutoTP saves; StaticLM's own models hold theirs as a buffer. They keep PyTorch's default initialization (`reset_parameters`), which their reference experiments were trained with.

### Package layout

```
research/staticlm_research/
  base.py           the models' base class (initialization, activation checkpointing check)
  backbones.py      their own Transformer and recurrent blocks
  rescan/           configuration_rescan.py, modeling_rescan.py, conditioning.py
  span_lm/          configuration_span_lm.py, modeling_span_lm.py
  schedulers.py     prelim_cosine
  training_args.py  ResearchTrainingArguments, the AutoTP checks
  trainer.py        ResearchTrainer
  evaluation.py     ResearchEvalArguments and the metrics of the research models
  train.py, evaluate.py   the entry points
```

## Configuration

The entry points take every argument of `staticlm train` and `staticlm eval` (see [docs/en/guides/configuration.md](../docs/en/guides/configuration.md)) and the ones below. `model_type` (without `config_name`) also takes `rescan` and `span_lm`. A config value the model rejects (an unknown `conditioning`, or a `span_lm` option that would have no effect with the chosen `plan`) is an error before training starts. `mlm: true` and `packing: true` are errors for `rescan` and `span_lm`, and `text_config_overrides` is an error for them too.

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

Every run that the grid generators write (`staticlm_research.scaling`, `.encoder_grid`, `.block_grid`) starts from `research/config/grid/base.yaml`, which states what those runs would otherwise take from a library example or a default (`optim`, `adam_epsilon`, `logging_nan_inf_filter` and the rest); their flags pin the static table's revision (`scaling.STATIC_REVISION`) unless they read a local table. A grid written from this code needs a checkout link at or after the commit that added the file. `research/tests/test_grid_arguments.py` holds the arguments every such run resolves to, so a changed default or example fails it; after a change meant to move them, write the reference again with `WRITE_GRID_ARGUMENTS=1 pytest research/tests/test_grid_arguments.py`.

### Training arguments (`ResearchTrainingArguments`)

| Argument | Default | Meaning |
|---|---|---|
| `custom_lr_scheduler` | `null` | A schedule transformers does not ship (`prelim_cosine`). Used in place of `lr_scheduler_type`; a non-default `lr_scheduler_type` or a non-empty `lr_scheduler_kwargs` alongside it is an error |
| `decay_all_parameters` | `false` | Apply weight decay to biases and LayerNorm weights as well |
| `max_train_hours` | `null` | Stop after this many hours of training with a checkpoint and the file `incomplete` in `output_dir`, instead of a saved model; started again with the same arguments and code, the run resumes from the newest complete checkpoint of `output_dir` (a chunk with another commit or other arguments than `output_dir/run_identity.json` records is refused unless `resume_despite_changes` is set). A checkpoint is complete once its files are fsynced and the file `checkpoint_complete` is written in it, so a checkpoint whose write a kill cut off is never resumed from; the newest two complete checkpoints are kept. The stop, like every save of `checkpoint_hours`, falls on a logging step, and under DDP all processes stop when any of them reaches the limit. A resumed run ends at the weights of the unbroken run, bit for bit on the CPU, also with masked language models, `input_mask_rate`, block diffusion, dropout, data-loader workers and `train_sources` (`research/tests/test_resume_randomness.py`); a checkpoint of a run with masks written before the masks were seeded by the step is refused. A finished run deletes its checkpoints. For jobs with a time limit |
| `checkpoint_hours` | `null` | With `max_train_hours`, also save a checkpoint after every this many hours, so that a job killed without warning loses at most that much |
| `weight_snapshot_fractions` | `null` | Save the weights at these fractions of the run (rounded down to a logging step) in `output_dir/snapshot-<step>`, which no rotation deletes |
| `kept_checkpoint_fractions` | `null` | Save a checkpoint at these fractions of the run (rounded down to a logging step) and keep a copy in `output_dir/kept-checkpoint-<step>`: a later run restarts from it with `--resume_from_checkpoint` (a new `output_dir`) and continues as the run did |
| `ddp_bf16_gradients` | `false` | Under DDP, all-reduce the gradients in bf16 |
| `downstream_eval_suite` | `null` | A suite of `staticlm_research.downstream.SUITES` (`training`, `training_wide`) scored after the dev-loss evaluation and logged beside it as `eval_<task>_<shots>shot/<metric>`, the share of contexts cut to the model's length as `eval_<task>_<shots>shot/truncated_share` (`eval/...` in W&B), with `eval_downstream_seconds`. Needs the `downstream` extra |
| `downstream_eval_steps` | `null` | Score the suite only at the evaluations whose step is a multiple of this; at every evaluation when unset |
| `downstream_eval_first_step` | `null` | In place of `downstream_eval_steps`: score at this step, at each step about 1.41 times the one before (evaluating the dev loss there too) and at the last step, so that the points are evenly spaced in log tokens and fall on the same steps in every run that starts from the same step |
| `input_lr_multiplier` | `null` | Train the input layer's parameters (`model.input_embedding.*`) at `learning_rate` times this, in parameter groups of their own that the schedule scales like the others: the twin's table; for a `static_small` input its projection and learned rows too; for `tied`, whose table is also the output matrix, both layers. Not with `use_muon`, and not under FSDP, whose renamed parameters it refuses. Sets `learning_rate_multipliers: {input: m}` of the library, with the same parameter groups, so `optim` must be `adamw_torch`, `adamw_torch_fused`, `adafactor` or `sgd`; new runs can use that argument directly |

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

`staticlm_research.downstream` scores a causal model on a fixed suite of lm-evaluation-harness (`lm_eval`) tasks. Install the extra first (`uv sync --extra downstream`).

```bash
PYTHONPATH=research uv run --extra downstream python -m staticlm_research.downstream outputs/<run> \
  --suite p1 --output_file outputs/<run>/downstream.json
```

| Suite | Tasks |
|---|---|
| `p1` | LAMBADA-OpenAI (acc, perplexity), SciQ, ARC-Easy, PIQA, HellaSwag (acc, acc_norm), BLiMP (acc), WikiText-2 (word perplexity, bits per byte); zero-shot |
| `p1_fewshot` | LAMBADA-OpenAI and SciQ at 1 shot, ARC-Easy and PIQA at 1 and 5 shots (a K is dropped when more than 5% of its prompts exceed 512 tokens: SciQ at 1 shot is at 5.000% on the full set and stays; LAMBADA at 5 (28%) and SciQ at 5 (70%) are left out); LAMBADA's shots come from the original LAMBADA development set (`lambada_openai_devshots`, `staticlm_research/lm_eval_tasks/`), since `lambada_openai` has only its test set |
| `training` | LAMBADA-OpenAI (500 items), SciQ and ARC-Easy (300 each), zero-shot; for `downstream_eval_suite` |
| `training_wide` | `training` with PIQA and HellaSwag (first 500 items each) and WikiText, zero-shot; for long runs |

The output file holds each task's metrics, their standard errors, the seconds it took and `truncated_share`, the share of contexts the harness cut from the left to the model's 512 positions. lm_eval's `hf` model does not score a StaticLM correctly as it is: the BERT tokenizer of the static models has no BOS or EOS token, so the harness's default encoding wraps text in `[CLS]` ... `[SEP]` and cuts the continuation at the wrong token, and it has no token to put before a sentence scored alone. `StaticLMHarnessModel` encodes without special tokens and opens every context with `[CLS]`, as every training document opens. `research/tests/test_downstream.py` checks scores through the harness against the same scores computed from the model's logits; `tools/check_blimp_by_hand.py MODEL` does the same for one BLiMP paradigm of a trained model.

## GLUE

`python -m staticlm_research.glue finetune|cbow|table` fine-tunes or scores an encoder on GLUE dev and writes one JSON
per (task, rate, seed); its module docstring gives the protocol. `python -m staticlm_research.glue_wandb DIR...
--group p2-glue` puts the results of those directories in W&B, one run per (model, protocol, rate), as summary scalars.
An upload mirrors exactly the directories given: a W&B run keeps only the scores found in them, so a rerun given only
some of a pretraining run's directories removes the other tasks' and seeds' scores from its summary. Give every result
directory of a pretraining run each time. The upload sends no host name, git remote or commit, system statistics or
local path.

## Sweeps

`staticlm_research.sweep` turns a grid file into runs and submits them to Slurm. A grid file names axes, each a map from a label to the flags it adds; the runs are the product of the axes, named `<name>_<label>_<label>...`, so a run keeps its name when an axis grows. `rules` add `flags` or `sbatch` options to the runs a `when` clause matches, `skip` them, or put them in a later `tier`. The docstring of `sweep.py` shows the format; `config/sweep/p1_p0_throughput.yaml` is an example.

```bash
PYTHONPATH=research python -m staticlm_research.sweep expand research/config/sweep/p1_p0_throughput.yaml
python -m staticlm_research.sweep launch GRID --root RUN_ROOT --job_prefix slm-x --max_jobs 4 \
  --script RUN_ROOT/runner.sbatch --sbatch_args '-p PARTITION --time=1:00:00 ...'
```

`launch` writes each run as one line (`name|wandb group|entry|eval block sizes|train config file|flags`) to `RUN_ROOT/runs/<grid name>/<run>.txt`, and submits `--script` with `W` and `RUNS` in its environment, as job `<job_prefix>-<run>`. It skips a run whose `outputs/<run>/eval.json` exists or whose job is queued, submits the rest in tier and grid order until `--max_jobs` jobs with the prefix are queued (with `--share N --others PREFIX ...`, until as many as the other workers' queued jobs leave of N, never below `--min_jobs`), and gives a run up after `--max_attempts` failures. A submission is recorded with what the run had done by then (`outputs/<run>.launches`); a job that advanced nothing, neither finishing training nor stopping at its time limit at a later step than before, is a failure (`outputs/<run>.stalled-<submission>`), whether it crashed, was killed or failed its final evaluation; the count restarts after a submission that advanced, so a long chain of chunks is given up only after `--max_attempts` failures in a row. A job cancelled by hand while it waited also advanced nothing: delete its mark (`outputs/<run>.stalled-<n>`, n the line count of `outputs/<run>.launches`) if it should not count. A run of a later tier is submitted only when no run of a lower tier waits to be submitted, so it takes only the slots the lower tiers leave free. It is safe to run at any time; running it at the end of each job keeps the queue full. A run stopped by `max_train_hours` at a later step than its last job is submitted again and resumes from its checkpoint; the runner reports such a stop (exit 75) only when training exited on its own after writing that step. The Trainer restores the weights, the optimizer, the schedule, the RNG states and the position in the data, so on a CPU the resumed run ends at the weights of an unbroken run (`research/tests/test_time_limit.py`, and `research/tests/test_resume_randomness.py` for runs that draw random numbers); on a GPU, `torch.compile` and bf16 kernels are not bitwise deterministic, so it ends near them.

`python -m staticlm_research.export RUN_ROOT PAPER_DIR --name p1_grid [--runs 'p1_*']` writes `PAPER_DIR/data/p1_grid.csv`, one row per finished run (`outputs/<run>/eval.json`): the data path it read (`token_blocks` or `text`), the flags that set its shape and recipe, its parameters by part read from the saved weights (`params_input`, `params_position`, `params_body`, `params_output`, `params_trainable`, `params_frozen`), tokens seen, training time, the steady tokens/s without each job's first logged interval (torch.compile's warm-up), peak GPU memory, GPU, dev CE with its interval, every downstream score (`outputs/<run>/downstream*.json`), the W&B run id, and the Slurm jobs and commits. A run split into jobs by `max_train_hours` counts time and rate over all its jobs. A run whose weights were not kept takes its counts from `outputs/<run>/params_by_part.json`.

`python -m staticlm_research.analyses ANALYSIS RUN_DIR --validation_file DEV.parquet --train_blocks data/token_blocks/fineweb_000` writes `RUN_DIR/analysis_<name>.json`, which the export joins as columns `<name>/<metric>` (review experiments E8 and E9 of the scaling paper). The analyses of the ONNX decode step run four graphs: fp32, the output layer or every linear layer in int8 by ONNX Runtime's dynamic quantization, and every linear layer in int8 by its static quantization (QDQ, input scales fixed by MinMax calibration on the first 32 training blocks, outputs left float). The timed ones run the graphs in turn, the order reversed every round, a warm-up round and four timed rounds, at 1 and 4 threads, and report medians: `latency`: the decode step per token and per byte of dev text (one 512-token text fed from an empty cache, three ranges of context); `prefill`: the time to the first token, one call on a prompt of 16, 64, 256 or 511 tokens (the mean of 10 calls), beside the same prompt fed one token at a time in the same round; `throughput`: the decode step and tokens per second at batch 1, 8 and 32; `memory`: the peak resident memory of a process that runs one graph with onnxruntime and numpy alone (`staticlm_research/ort_probe.py`) after the imports, after loading and after decoding 512 positions at batch 1 and 32, the cache's and the weights' bytes; `profile`: milliseconds per step and share of kernel time by operator type, and the output layer's share; `int8`: the dev CE of each graph on the first 512 dev blocks, decoded one position at a time at batch 1 (a dynamic graph's input scale is shared by the rows of a batch), its change from fp32 with an interval, and the CE in PyTorch; `int8_suite`: the in-training downstream suite through each graph at batch 1 and through PyTorch (needs the `downstream` extra). The others read the model in PyTorch: `table`: the file size and the dev CE change with the frozen table stored in fp16 or int8; `tokens`: the `[UNK]` share of the dev targets and the CE without them, the CE by token-frequency rank (1-10, 11-100, 101-1,000, 1,001-10,000, the rest), and the share of the input norm from the static rows. One that does not apply to the run (`table` without a static table) writes no metric. Run them as CPU jobs; the module's docstring gives the definitions. `python research/tools/ladder_models.py OUT --tokenizer RUN_DIR` writes models of the grid's sizes, bodies and families with random weights, for the analyses of time and memory, which do not depend on the weights' values.

`staticlm_research.scaling` writes the grids of the scaling paper (P1) from its design: eight bodies of head dimension 64 and d_model / n_layer = 64, by default the lfm2 body (LFM2's short convolutions and full attention alternating from a convolution, its FFN width matched so that the body holds as many parameters as the Llama body of the size; one config per size in `config/model/lfm2/`, written by `python -m staticlm_research.scaling configs research/config/model/lfm2`), or with `--body llama` the Llama body (`config/model/lm_llama.json` with `text_config_overrides`, FFN round(8d/3)), or with `--body rwkv7` the RWKV-7 body (the round-2 configs `config/model/arch2/lm_rwkv7_<size>.json`, RWKV-7's time mix and channel mix, the channel mix's width matched to the Llama body's count; its runs train with flash-linear-attention's kernel, `text_config_overrides` `rwkv7_kernel=fla`, which is part of the recipe's tag, so they never take the names of the round-2 family `rwkv7`; its FLOPs count the recurrence in its step form, four products of head_dim^2 per head and token; above 512 tokens every size and both families train in passes of 32 sequences, 4 accumulated, or 32 per GPU on `processes` GPUs and 128 / (32 x processes) accumulated, because S7 peaks at 50.6 GiB with 32 on an A100 80GB and runs out of memory at 64; its first downstream step is read from RWKV-7's own A100 costs, `scaling.A100_SPEED`: seconds a step of 128 x 2,048 measured at S0, S2, S4, S5 and S7, a `training_wide` point at S0, S2, S4 and S7, the sizes between on the power law of the width through their neighbours, and 80 s of setup; these costs set the first step at every context); `table [--body]` prints any ladder's counts, seven data budgets (1/8 to 8 FineWeb files, the first blocks of the training data, so that a smaller budget is the start of a larger one; read from the token block directories of `staticlm tokenize`, `data/token_blocks/fineweb_<file>` under the run root: files 000-006 and 008 in that order, each run naming only those its budget reaches, and 007's first blocks as the dev set), S4 to S7 in micro-batches of 64 with two accumulated, batch 128 x 512, warmup_stable_decay with a linear decay to 0 over the last 30% of the steps, warmup min(N_trainable tokens, 20% of the budget), `max_train_hours 3.25`, dev CE 20 times and the `training` downstream suite about 4 times per run. `table` prints the ladder's parameter and FLOP counts; `grid lr_sweep` gives the learning-rate sweep (5 rates per size and family around `--lr_centre` x (N_trainable / 12.85M)^`--lr_exponent`, by default 3e-3 and -0.36, both part of the recipe's tag; `--extend <family>:<size>:<high|low>` adds a step of sqrt(2) past that end, once per step, where a size's best rate sat at an end, and keeps every other run's name); Every grid's name carries a tag of its recipe (body, model config, schedule, and the optimiser's batch, betas, weight decay and clipping, the sweep's centre, the context and StaticLM's input where they differ from the first sweep's), so a changed recipe never reuses a finished run, and a grid at fitted rates (`column`, `ablation`) also a tag of the fitted laws its families read (`fit_tag`), so a refit never reuses a run at the old rates; the model config must be a path inside the run root. `fit TABLE.csv` takes the export of that sweep (of one recipe: it refuses rows without the recipe columns, and rows that mix recipe tags, model configs (per size), schedules, optimiser settings, batch, budget or data paths), finds each size's best rate at the minimum of a parabola in log rate, and fits log LR* against log N_trainable per family; `grid column --budget B --lr_fit FIT.json` gives one data budget of the grid at the fitted rates. A fit without a recipe tag (one written by hand) is not checked against the recipe. The body and the schedule are arguments of both: `--model_config` (run-root relative) with `--size_overrides` (`{d}`, `{layers}`, `{heads}`, `{ffn}`), and `--schedule cosine:<floor>` or `wsd:<decay share>` (default: the Llama body, `wsd:0.3`). `--warmup` (default `tokens`, the rule above) sets every run's warmup to a number of optimizer steps instead, or with `tokens:K` (K a positive integer; `tokens` is K = 1) to min(K x StaticLM's trained tokens, 20% of the run's tokens), the rule's cap unchanged, for every family; it enters the recipe's tag only when given, so a grid at fitted rates then takes only the fit of a sweep with the same warmup. A warmup as long as the run or longer is refused, and under `wsd:<share>` so is a fixed or multiplied warmup that runs into the decay (warmup + round(share x steps) above the run's steps). `--static_input_lr m` (default 1: no flag) adds `--input_lr_multiplier m` to the runs of the family `static` only, not to the twin's; with the `static` input that scales the projection alone, since the frozen rows are no parameters. It enters the tag when not 1. The grids that refuse another input (below) refuse it too, and so does a grid without `static`, one that also gives `static` an `--input_lr_multipliers` axis, and one that holds an `init-*`, `transplant-*` or `foreign-*` family, which is compared with `static`. `--static_input` (default `static_small`; `static`, `static_norm`), an option of the recipe and so of every grid kind, gives StaticLM, the family `static`, that input: with `static`, the frozen 256-wide rows and the projection, without the learned 64-wide rows. Its runs keep the family name `static` under another recipe tag; the warmup and the sweep's centre of every family, the twin's included, are read from that StaticLM's trained count; a grid at fitted rates takes only the fit of a sweep with that input, whose tag it carries (with the Llama body, 4,235,608 at S0 and 107,858,264 at S7; warmup at 2,048 tokens 16 steps at S0 and 411 at S7, against 23 and 418). Only `lr_sweep`, `column`, `flagship`, `canary` and `rates` take another input: `ablation`, `objective`, `arch2`, `arch3` and the P3 grids of `block_grid` refuse it, because they hold StaticLM against families that each change one part of `static_small` (in the ablations `static` would be `static-norm`'s run). `table --static_input --table` counts that StaticLM. `--table` (default `8m`; `2m`, `32m-cut`, `32m`), also an option of the recipe, gives StaticLM another frozen table, at a pinned commit (`scaling.TABLES`): potion-base-2M (the 8M vocabulary, 64 wide); potion-base-32M cut to its first 29,528 rows, which are potion-base-8M's tokens id for id, read with potion-base-8M's tokenizer (`--tokenizer_name_or_path`) and data; or potion-base-32M whole, 63,091 tokens with its own tokenizer, on `data/token_blocks_potion32m/fineweb_<file>` listed in `config/grid/token_blocks_potion32m.json` (files 000-002 so far; the grid refuses a budget they cannot hold), a budget there being tokens of that tokenizer (about 4% more text than as many potion-base-8M tokens), its in-training dev set the same 3,000 documents of 007 (966 sequences of 2,048, against 1,008 under potion-base-8M). The table's width enters the map's count, its vocabulary the output layer's (and every family's on that table), so the rate and the warmup follow; the tag carries the table. The grids that refuse another input refuse another table, and a family whose layer reads a table of its own built from potion-base-8M (`normperm`, the `_2m` outputs) refuses another table. `grid rates --budget B --rates S0=<lr> S4=<lr> ... [--lr_multipliers ...]` runs each size at a given rate instead of a fit (the first look at another table runs at potion-base-8M's best rates); its name carries a hash of the rates. Per-token losses compare only within one tokenizer; across tokenizers, `python -m staticlm_research.characters` counts the characters of the tokens the post-training evaluation scores (its blocks checked against the library's), and `staticlm_research.export --characters COUNTS...` adds `bits_per_character` = CE x (block size - 1) x blocks / (ln 2 x scored characters) and `vocab_sha256` to each run, from the one count made with its tokenizer on the file and blocks its evaluation scored, and stops at a run with none or several. The exported flags include `tokenizer_name_or_path`, which tells `32m-cut` from `32m`. The largest size is tier 1 in every grid.

**Families.** A grid's runs are named by family. `FAMILIES` in `scaling.py` defines each by its input and output layer (`INPUTS`, `OUTPUTS`: the `config_overrides`, the trained parameters at width `d`, and a table of its own when it has one), its body and model config when they are not the recipe's, and the family whose fitted rate law it reads, at its own trained count. `static` and `twin` are StaticLM and its learned-input twin, the defaults of every grid. The controls of the round-1 review (`review/round1/experiments.md` of the paper): `trained` (E1, `static_small_trained`: StaticLM's input with the static rows trained from the table; the twin's law), `factored` (E2a, `small_only_norm`: the learned 64-d rows and the projection, then a LayerNorm whose gain starts at 0.02; StaticLM's law; it trains 254 d fewer parameters than StaticLM, 0.51% at S2 and 0.18% at S7, which `FAMILIES['factored'].note` and the export's `family_note` column say), `tied` (E2b, the `learned` input with the `tied` output; a sweep of its own: `grid lr_sweep --families tied`), `normperm` (E3: StaticLM reading `data/static_tables/potion-base-8M-normperm20-s0`, the potion rows permuted within 20 strata of row length of equal token count with seed 0, written by `python -m staticlm_research.stratified_table`; StaticLM's law). The ablations (E7, `grid ablation --lr_fit FIT.json`: S2, 0.706B, seeds 0-2): the inputs `static-init`, `small-only`, `static-frozen`, `static-unit`, `static-norm` and `factored`, the outputs `out-small64`, `out-init2m`, `out-small2m`, `out-unit2m` (potion-base-2M rows), and the positions `lfm2-nope`, `lfm2-sinus` (the lfm2 body without RoPE, and with fixed sinusoids added to its inputs instead; `staticlm_research.position_bodies`, one config per size in `config/model/lfm2/`), `llama` and `llama-nope`, and the recurrent body `lstm` (`staticlm_research.recurrent_body`: pre-norm residual LSTM layers, as many as come nearest the Llama body's count, 6 at S2, `config/model/lm_lstm6.json` with `text_config_overrides`; StaticLM's law at its own count). `gpt2_nopos` and `gpt2_sinusoidal` (`config/model/lm_gpt2_nopos.json`, `lm_gpt2_sinusoidal.json`) are bodies of the preliminary GPT-2 runs, not families of a grid. `tools/recurrent_step_onnx.py` exports, checks and times one decode step of a model with the recurrent body. The round-2 bodies of the architecture exploration (`p1-arch-exploration-2.md` of the program notes) are research bodies too, outside every default grid: `staticlm_research/mixer_body.py` (`mixer_body`: stacks of constant-state mixers, `conv`, `delta`, `rwkv7`, `mlstm`, and `hymba` heads with attention beside a delta rule; families `cd`, `rwkv7`, `mlstm`, `hymba` and their `-twin`, one config per size in `config/model/arch2/` written by `python -m staticlm_research.scaling arch2-configs`, each at the Llama body's count) and `staticlm_research/front_conv.py` (`llama_frontconv`: the Llama body after one residual causal convolution of its inputs; families `llama-conv4`, `llama-conv1`, their `-twin`). `grid arch2 --families ...` gives their pilots at S2 and 0.353B, StaticLM at x1, x2 and x4 of the sweep's centre and the twin at x0.71, x1.41 and x2.83 (`--static_rates`, `--twin_rates`); `llama`, `llama-twin`, `static` and `twin` may be added as references. `tools/mixer_step_onnx.py` exports, checks and times the decode step of mixer bodies beside the StaticLM export of GPT-2, Llama and LFM2 models, interleaved, at 512 positions or longer (`--length`); `tools/train_step_time.py` times a training step of several models on one GPU. The round-3 pilots (`p1-arch-exploration-3.md`) are research layers too: the input `static_small_ngram` (`_frozen`), `static_small` with rows of the hashed bigram and trigram ending at each position appended (`input_variants.NgramInput`, two tables of 262,139 x 32, trained or frozen at their random start; families `ngram-learned`, `ngram-frozen`), and the body `llama_loop` (`loop_body.py`: the Llama body's layers run twice; families `llama-loop2`, `llama-loop2-twin`, and `llama-deep2`, the unshared Llama body of 8 layers). `grid arch3 --families ...` gives them at S2 and 0.353B with `static` and `twin` as references (StaticLM at x0.5 and x0.71, the twin at x0.71; `--static_rates`, `--twin_rates`), for the recipe given on the command line. `tools/arch3_step_onnx.py` exports, checks, counts and times their decode steps beside the Llama body's with random weights. `grid column` takes `--families`, `--sizes`, and the axes of the checks, each left out of the run names unless given: `--lr_multipliers` (`lr`: the fitted rate times x0.5 to x2; E1, E2b, E4b), `--input_lr_multipliers` (`inlr`: `input_lr_multiplier`; E4c) and `--data_seeds` (`data`: `data_seed`, the order of the batches apart from the initialisation `seed`; E5). Without a data axis a run's `seed` sets both, and its flags say so (`--seed n --data_seed n`), the order the sampler takes from `seed` when no `data_seed` is given. `grid canary --families ...` gives the first 300 steps (`--steps`) of each family's S2 run at 0.706B with the schedule shortened to them, at the sweep's centre rate. The export's `family` and `family_note` (from the run name), `config_overrides`, `config_name`, `static_model_name_or_path`, `output_static_model_name_or_path`, `input_lr_multiplier` columns and the data axis's label in the run name (`_d<n>_`) tell the families and the checks apart. A run that names `--static_model_name_or_path` needs a runner that then does not add the potion table of its own.

**Starts of StaticLM.** Paper 1's added experiments change where StaticLM with the `static` input starts, and nothing else: each family takes StaticLM's flags and its rate (`rate_at='static'`: StaticLM's law read at StaticLM's trained count, not its own). `init-table` (`static_init`: the static table copied into a trained table, the map and the body as StaticLM's at the same seed; 29,528 x 256 more trained parameters) and its control `init-random` (the same, the table started from Gaussian rows of median length 1 drawn by `--static_table_random_seed 0` from a generator of its own, so that only the table's start differs). `transplant-frozen` and `transplant-trained` start the input map and the first body layer from a saved run (`grid column --donor DIR --sizes S`, run-root relative, one size, only families that start from a donor, the donor's hash in the grid's name as `_from<6 hex>`; `--transplant_from DIR` of the research training, `staticlm_research/transplant.py`, which refuses a donor of other tensor shapes, another input mode, another body config apart from its kernel, or another static table), the layers above from their initialisation; `foreign-frozen` and `foreign-trained` take the first body layer alone (`--transplant_layer_only true`) from a donor of another input over the same tokens, the learned-input comparison model, so that the map, started afresh, has to bring the static rows into the input space that layer was trained on; the donor's body config and body tensors must match, its input and table are not read. `--freeze_transplant true` keeps the taken layers out of the optimizer, and the export's `params_trainable`, counted from the saved weights, then includes them. A grid with these families needs `--static_input static`; they follow `--table` as StaticLM does (the trained table copies the chosen table, cut when it is cut, and a donor of `transplant-*` must read the same table); they are not ablations.

## RWKV-7 with FLA's kernel

The `rwkv7` mixer of `staticlm_research/mixer_body.py` computes its recurrence over a block with `dplr_chunked`, plain PyTorch in float32, which needs no compiled kernel but makes a training step several times the Llama body's at 2,048 tokens. `rwkv7_kernel: fla` in the body's `text_config` (or `--text_config_overrides rwkv7_kernel=fla`) computes it on CUDA with flash-linear-attention's chunked Triton kernel `chunk_rwkv7` instead, with bf16 inputs under autocast, the decay in float32 and FLA's default chunks of 16 positions (the chunks of 64 that FLA's own RWKV-7 layer asks for made the recurrence 5.8x slower on an A100). Install it with the extra `fla` (`fla-core>=0.6.0,<0.7`); without it the forward on CUDA raises an `ImportError` that names the package. The setting is saved in `config.json`, so a run records which kernel trained it. Off CUDA, and in the decode step and the ONNX export, the body runs the plain forms, which compute the same recurrence: a model trained with `fla` loads, scores and exports on a CPU without FLA. `dplr_chunked` stays the default, so existing configs and runs are unchanged. On one A100 80GB, a compiled training step of 128 x 2,048 tokens at S2 takes 385.6 ms with `fla` against 232.6 ms for the Llama body (`dplr_chunked`: 1,688 ms). The tests, at 10 and 133 positions, compare the recurrence alone in float32 (relative error below 2e-3; this is the test that catches a wrong sign or chunk edge) and a 3-layer body's logits and gradients under bf16 autocast, eager and compiled, where the bound is the change that rounding the plain kernel's inputs to bf16 makes (FLA within 2x of it in the logits and the median gradient); they need CUDA and FLA and are skipped elsewhere. `tools/train_step_time.py` times a whole training step with `--batch`, `--block` and `--no_compile`.

## RWKV-8's DeepEmbed and ROSA

Two mechanisms of RWKV-8 as options of the RWKV-7 body, off by default (the trial of `p1-arch-exploration-5.md`). **DeepEmbed** (`deep_embed` in the body's `text_config`, `staticlm_research/mixer_body.py`) scales each layer's channel-mix output by `1 + e_t`: `deep_embed=learned` is the published form, a learned row per token and layer (`deep_embed_vocab` rows; the body then needs the input `static_ids`, which passes the token ids beside the inputs in two columns exact in bf16, and refuses inputs of another width); `deep_embed=static` keeps the frozen-table input, `e_t = x0_t A` with `x0` the body's input (the frozen row through StaticLM's map) and one learned `H x H` matrix per layer. Both start at `e = 0`, the body without DeepEmbed. **ROSA** (`staticlm_research/rwkv8.py`) adds a vector of the token that its suffix automaton predicts at each position (the token after the latest longest earlier match of the current suffix; zero where none): `static_rosa` reads that token's frozen row through a learned `D x H` map, `static_rosa_learned` a learned row per token, the published `Emb(ROSA(x))`. Training computes ROSA in tensor form (`rosa`, O(T^2) per row), which the tests hold equal to the published automaton (`rosa_reference`, the form a decode step would run); a ROSA input refuses a one-token step, so it trains and scores whole sequences but has no exported decode step. Trained parameters added at 256 x 4 with potion-base-8M: DeepEmbed static 262,144, learned 30,236,672; ROSA static 65,536, learned 7,559,168.

## Block generation (P3)

Code for the paper on emitting more than one token per network call. `staticlm_research/block_diffusion.py` trains a `StaticLMForCausalLM` as a block-diffusion denoiser (BD3-LM): `--block_diffusion_size L` in the research training replaces next-token prediction, `--block_diffusion_rates LOW HIGH` sets the mask-rate range (default BD3-LM's for L = 4 and 16, else 0 1), the dev loss becomes the bound in nats per token, and the model config records L and the mask token. `--init_from DIR` starts any run from a saved model's weights. `block_sampler.py` holds the exact float64 sampler, the commit rule and the block decoder, on PyTorch and on the ONNX graph of `export_onnx_model(..., scores='chosen')`. `block_grid.py` writes the pilots and the grid on P1's recipe (`grid --help`, `list`); `gen_eval.py` cuts prompts, samples and scores generations; `block_likelihood.py` gives the test bound and an lm-evaluation-harness model; `tools/p3_cpu_bench.py` times the calls and generations on the real graphs.

`gen_eval score --postprocess module:function` passes the text the outside judge and MAUVE read through a function `f(prompt, continuation) -> str`, one of your own or the shipped `staticlm.truecasing:restore_case`, imported as `staticlm serve --postprocess` imports it. Measured first: with the rule-based sentence-case function of the generation guide, GPT-2 Large scores human references worse than without any function. On 100 references from the dev documents (64-token prompts, 256-token continuations, one CPU run), the judge's mean NLL per judge token of the continuation was 3.2375 for the lower-cased text without a function, 3.2903 with a lower-cased prompt and a processed continuation (+0.053, 95% interval +0.040 to +0.065) and 3.2804 with both processed (+0.043, +0.031 to +0.055); per character of the continuation, +0.0114 and +0.0090 nats. So the papers' numbers are computed without a function, unless a measurement shows one that helps. The library's statistical case restorer, `staticlm.truecasing:restore_case`, can be named the same way; it has not been measured with the judge. The numbers come from a one-off script, not kept in the repository, that calls `gen_eval.texts` and the forward of `judge_nll`. With a function, the judge reads `f('', prompt)` followed by `f(prompt, continuation)` (the lower mean of the two above; their difference, 0.010, was not tested on its own), MAUVE reads the processed continuations, and samples and references are processed alike; the in-family judge, entropy, seq-rep-4 and distinct-n are computed on token ids and do not change. The output records `"postprocess": {"function": "module:function", "judge_prompt": "postprocess('', prompt)"}`; without the option the key is absent and the output is that of before, byte for byte. Unlike the server, which passes the prompt as the client sent it, here `prompt` is the decoded, lower-cased prompt: the prompts are cut from token blocks, and no cased original exists. A score with a function is not comparable with one without it, or with one of another function.

## DeepSpeed AutoTP

The training entry point also runs DeepSpeed AutoTP tensor parallelism, which splits each layer's weights over the GPUs of a group that reads the same batch. It has only been checked with `model_type: rescan` and is an error for the other models; DDP and ZeRO (see [docs/en/guides/distributed.md](../docs/en/guides/distributed.md)) are not restricted by model. Under AutoTP the ranks of one tensor-parallel group read the same batch, and the Trainer makes one group of all processes, so the data-parallel count by which `global_batch_size` is divided is 1 (`autotp_size` must equal `WORLD_SIZE`).

| | What is split | Use when |
|---|---|---|
| DDP | The batch. Every GPU holds the whole model and optimizer state | The model fits on one GPU. The default choice |
| DeepSpeed ZeRO-1 / 2 | The batch, plus the optimizer state (1) and the gradients (2) | The optimizer state does not fit |
| DeepSpeed AutoTP | Each layer's weights. Every GPU of a group reads the same batch | One step is too slow even at a small per-GPU batch and the model is wide enough to split |

For the decoders, splitting the batch was faster than splitting the layers in every comparison measured (see [Measurements](#measurements)). The one comparison with the same engine and precision settings is on 2 GPUs under DeepSpeed: ZeRO-1 took 0.0297 s/step and AutoTP with the vocabulary split 0.0400. The other AutoTP comparisons are against the Trainer's DDP, so they also compare DeepSpeed with the Trainer. The fastest configuration measured was DDP with `torch_compile` (3.0 times one GPU on 4 GPUs). AutoTP pays off only with the vocabulary split, because the output layer is most of the step, and it is the choice only when the model no longer fits on one GPU.

```bash
PYTHONPATH=research torchrun --standalone --nproc_per_node=2 -m staticlm_research.train \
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
- StaticLM's `num_input_tokens_seen`, `tokens_per_second` and `samples_per_second` count the shared batch of the AutoTP ranks once. With `include_num_input_tokens_seen` on, the Trainer's `num_input_tokens_seen` and `train_tokens_per_second` count each rank's copy of the batch, so they are `autotp_size` times too large (see [training.md](../docs/en/guides/training.md#token-counts)). The `optimizer/*` statistics cover only the part of the parameters each process holds.

### Measurements

All runs: NVIDIA A100-SXM4-40GB on one node, the default recipe (`research/config/train/distributed.yaml`: one Transformer layer, hidden 256, residual conditioning, 32-token windows, `global_batch_size: 1024`, WSD with the cosine decay the config had then (it now decays linearly, see [training.md](../docs/en/guides/training.md#learning-rate-schedules)), 10,000 steps, but with accelerate's default `dispatch_batches: true`; precision in [Precision of these runs](#precision-of-these-runs)), DeepSpeed 0.20.2, torch 2.15.0, transformers 5.24.1. dev CE is `staticlm eval` on the first 4,000 windows of `valid.bin` (the token file of the pipeline before `datasets`; the same blocks as the first 4,000 of WikiText-103's validation split with `add_special_tokens: false`, up to the remainders described in [training.md](../docs/en/guides/training.md#data)). Step time is the mean `seconds_per_step` of the logging intervals after the first; tokens/s is `tokens_per_second` over the same intervals. Peak memory is `max_memory_allocated` on rank 0. Training time is the Trainer's `train_runtime`. Each configuration ran once, and other jobs shared the node, so differences of a few percent are within noise.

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

Every dev CE is within 0.002 of the one-GPU run (and within 0.004 of 2.1868, the same recipe trained with the first version of StaticLM), so splitting the batch or the layers did not change the result.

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

These runs are not those of [Measurements](#measurements). They trained the ReScan decoder's default recipe (`research/config/train/distributed.yaml`) for 1,000 steps with DDP on 2 and 4 GPUs of one node, reading the endless window stream that StaticLM read before the `datasets` pipeline, an iterable dataset like `streaming`. Each setting ran 4 times, alternating with the other. The record of these runs does not state the GPU model or the software versions. Step time in s/step:

| GPUs | `true` (rank 0 reads), s/step | `false` (every rank reads), s/step |
|---|---|---|
| 2 | 0.0333, 0.0342, 0.0355, 0.0352 (mean 0.0346) | 0.0320, 0.0322, 0.0324, 0.0339 (mean 0.0326) |
| 4 | 0.0215, 0.0240, 0.0231, 0.0228 (mean 0.0228) | 0.0208, 0.0216, 0.0224, 0.0224 (mean 0.0218) |

Reading the windows cost little either way (0.5 ms per step on one GPU, done by the data loader workers). The likely cost of `true` (inferred, not profiled) is that every step waits for rank 0 to send the batch layout (`broadcast_object_list`) and then the batch itself. An earlier 200-step smoke run on 2 GPUs showed the opposite order (0.0332 against 0.0346 s/step, three logging intervals), so the gap is small. The 10,000-step DDP runs of [Measurements](#measurements) used `true`, accelerate's default.

## Extending

### Add a conditioning mode

1. In `research/staticlm_research/rescan/conditioning.py`, add a member to `Conditioning`, for example `GATED = 'gated'`.
2. Write an `nn.Module` with `__init__(self, embedding_size, hidden_size)` and `forward(self, sentence_embedding, target_rows) -> (B, T, H)`. Position `t` may only use `target_rows[:, :t]`.
3. Add it to `CONDITIONINGS`.
4. Add a case to `test_logits_do_not_depend_on_later_tokens` (it is parametrized over `Conditioning`, so it picks up the new member automatically) and a test of the vector your module should produce.

`ReScanConfig` accepts the new name as soon as the enum has it.

### Add a backbone

1. In `research/staticlm_research/backbones.py`, add a member to `Backbone`.
2. Write an `nn.Module` whose constructor takes `(hidden_size, num_hidden_layers, num_attention_heads, max_position_embeddings)` and whose `forward` maps `(B, T, H)` to `(B, T, H)` causally.
3. Add it to `BACKBONES`. Use `functools.partial` if one class serves several names, as `RecurrentBackbone` does for `gru` and `lstm`.
4. If it uses module types other than `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.GRU` and `nn.LSTM`, extend `ExperimentalPreTrainedModel._init_weights` (`research/staticlm_research/base.py`) so `from_pretrained` can initialize missing weights.
5. To support `activation_checkpointing`, make each repeated layer a `transformers.modeling_layers.GradientCheckpointingLayer` and pass the hidden states to it positionally, as `TransformerLayer` does. A backbone without such layers rejects `activation_checkpointing`.

### Add a learning-rate schedule

Schedules that `transformers` ships are already available through `lr_scheduler_type`. For a new one:

1. In `research/staticlm_research/schedulers.py`, write `get_<name>_schedule(optimizer, num_warmup_steps, num_training_steps) -> LambdaLR`.
2. Add it to `CUSTOM_SCHEDULERS`.
3. Select it with `custom_lr_scheduler: <name>`. Custom schedules take no `lr_scheduler_kwargs`; register a separate name for each variant.

### Not included

The preliminary experiment explored more than these models implement. These pieces were left out on purpose; add them through the registries above when a study needs them.

- Order-weighted sums as a second target for the decoder (`target co` in `sd.py`): a conditioning mode that takes an extra vector. `SpanLM` has them (`target: content_order`); with `plan: oracle` and `max_position_embeddings` equal to `span_length` it is the prototype's sentence-vector run with `--target co`.
- Sequence-to-sequence decoders and other sentence-vector formats (mean, L2-normalized): a conditioning mode or a preprocessing step that changes how `z` is built.
- Training-time noise on the decoder's sentence vector: `forward` already takes `noise_std`; a training option would pass it. `SpanLM` has it for true span vectors (`plan_noise`).
