# Reproducing the preliminary experiment

staticlm was extracted from a one-file prototype (`prelim/sd.py`, kept in this repository as the reference). Three checks tie the two together: the same weights give the same logits, the same corpus gives the same token files, and the same training settings give the same dev cross-entropy.

## 1. Same weights, same logits

`scripts/tools/check_prelim_parity.py` imports `sd.py`, builds its models, randomizes every weight, copies the weights into the matching staticlm model, and compares logits and loss on one batch in float32:

- the decoder: `Span` (`--mode span --plan true --target c`) against `ReScanDecoder`, for five backbones (Transformer with 0, 1 and 4 layers, GRU 1, LSTM 1) and the three conditionings;
- the two-stage language model: `Span` (`--mode span` and `--mode planner`) against `SpanLM`, and `flow.py` against `SpanLM` with `plan: flow` (see below).

```bash
uv run python scripts/tools/check_prelim_parity.py --sd_path prelim/sd.py \
    --output tests/staticlm/experimental/data/prelim_rescan_parity.npz \
    --span_output tests/staticlm/experimental/data/prelim_span_parity.npz
```

All 15 decoder cases agree within 4.8e-7, all 22 two-stage cases agree within 3.6e-7, and the 4 flow cases agree exactly (tolerance 1e-5). The `.npz` files store the inputs, weights and `sd.py` outputs, and `tests/staticlm/experimental/test_prelim_parity.py` repeats the comparison in CI without `sd.py`.

The language model (`StaticLMForCausalLM`) is no longer checked against `Direct`. Its Transformer is now a transformers model (GPT-2 by default), and it follows transformers in its initialization, in how the labels are shifted and in having no BOS position, so the same weights no longer give `Direct`'s logits. Its numbers are to be measured again (section 3).

### Option mapping

| `sd.py` | staticlm |
|---|---|
| `--cond z` | `conditioning: raw` |
| `--cond z --tok_static` | `conditioning: show_rows` |
| `--cond res` | `conditioning: residual` |
| `--arch tf/gru/lstm --layers N` | `backbone: transformer/gru/lstm`, `num_hidden_layers: N` |
| `--T 32 --K 32` | `max_position_embeddings: 32` |
| `--width 256` | `hidden_size: 256` |
| `--bs 1024` | `per_device_train_batch_size: 1024` |

### State dict keys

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

### Language model settings

The training settings of `sd.py --mode direct` map as follows. The model is not the same (see above).

| `sd.py --mode direct` | staticlm (`model_type: static_lm`) |
|---|---|
| `--in_table learned/static/static_small/static_unit/small_only` | `input_embedding: learned/static/static_small/static_unit/small_only` |
| `--layers N` | `text_config.n_layer: N` (`--text_config_overrides n_layer=N`) |
| `--T 512` | `text_config.n_positions: 512` |
| `--bs 64` | `per_device_train_batch_size: 64` |
| `--max_eval_windows 480 --eval_bs 16` | `max_eval_samples: 480`, `per_device_eval_batch_size: 16` in `config/eval/lm.yaml` |

### Two-stage language model

The check builds `Span` with `--K 4 --T 16 --plan_layers 1` (four spans) for every `--plan` (`joint`, `detach`, `free`, `true`), `--cond` and `--target` with one realizer layer, plus `--plan true --noise 0.3` (both targets), `--mode planner` (both targets), a realizer with 0 layers, and `--lam 0.5 --gamma 0.85`: 22 cases, all within 3.6e-7 (most exactly 0.0). The noise cases run both models in training mode right after the same `torch.manual_seed`, so they draw the same noise.

| `sd.py --mode span` / `--mode planner` | staticlm (`model_type: span_lm`) |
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

### Flow matching

`flow.py` trains a `Span` realizer with `--plan true` (noise 0.3) and a separate `PlanFlow` (its own planner and the velocity MLP); `SpanLM` with `plan: flow` is both in one model. The check builds them with `--K 4 --T 16 --plan_layers 1 --layers 1` for `--code co` and `c`, each with and without `--uncond`, sets `PlanFlow`'s standardization from the batch, and compares: the training loss (realizer cross-entropy on the noisy true plan plus the flow loss, in training mode after the same seed, so the plan noise, the times and the path noise are the same draws), the standardization computed by `fit_to_data`, the planner context of every span, and one 4-step sample from the same context and seed. All four cases agree exactly (0.0 on every quantity). The flow head's MLP is randomized with standard deviation 0.3 / sqrt(fan-in) so its outputs stay of order one, and the context columns of its input layer are then scaled up 30 times: at the plain scale the context moves the flow loss by only about 1e-3, so the loss comparison alone would not catch a miswired context. With the scaling, the conditional and unconditional cases differ in loss by 0.17 to 0.53, and every planner weight changes the loss by more than 1e-4.

These cases are not stored in `prelim_span_parity.npz`: the 1,024-wide MLP would add about 30 MB per case. CI covers the flow model with behaviour tests only; run the script against `flow.py` after changing `FlowHead`.

| `flow.py` | staticlm (`plan: flow`) |
|---|---|
| `--code co/c` | `target: content_order/content` |
| `--uncond` | `flow_unconditional: true` |
| `--noise 0.3` | `plan_noise: 0.3` |
| `--plan_layers`, `--layers`, `--K`, `--gamma` | `planner_layers`, `num_hidden_layers`, `span_length`, `gamma` |
| loss `ce + fl` | `plan_loss_weight: 1.0` |
| `--flow_steps 32` and the fixed 8 | `flow_steps: [32, 8]` in `config/eval/lm_generation.yaml` |
| `--prefix 256 --gen_spans 8 --eval_windows 256` | `prefix_length: 256`, `max_new_tokens: 64`, `max_eval_samples: 256` |
| evaluator `sv_d_L8.pt` and the direct samples `sv_d_L1/L2/L8` | `evaluator_name_or_path` (an 8-layer `static_lm`); run `staticlm-eval` with each direct model as `model_name_or_path` for the `sample_t<T>` rows |

| `flow.py` `PlanFlow` | `SpanLM` |
|---|---|
| `small.weight`, `sum_in.*`, `bos`, `planner.*` | `planner.small.weight`, `planner.sum_in.*`, `planner.bos`, `planner.backbone.*` |
| `mu`, `sd` | `flow.code_mean`, `flow.code_std` |
| `inp.*`, `blocks.*`, `out.*` | `flow.inp.*`, `flow.blocks.*`, `flow.out.*` |

The realizer's keys map as in the table above. With `flow_unconditional`, `SpanLM` has no planner, where `PlanFlow` keeps an unused one. `fit_to_data` takes 256 training blocks drawn with `seed` (with `streaming`, through a shuffle buffer of 1,000 blocks from the start); `flow.py` drew 256 random windows with its own generator.

The dev cross-entropy and the generation numbers of the language model configs (section 3) have not been reproduced yet.

## 2. Same corpus, same token files

The `staticlm-prepare` command of earlier versions wrote `valid.bin`, `test.bin` and `table.npy` that were byte-identical (same MD5) to the files the prototype's `prep_data.py` produced. `train.bin` was not compared. The cluster runs in section 3 did not use a `train.bin` written by `staticlm-prepare` either: their jobs set `train_file` to `train.bin` in the prototype's data directory (`sd-prelim/data/`), so they trained on the prototype's own `train.bin`.

`staticlm-prepare` is gone; the shipped WikiText-103 configs read the corpus with `datasets` (see [training.md](training.md#data)) with `add_special_tokens: false`. The tokens are the same: on wikitext-2's train split, the concatenated tokens are identical to `staticlm-prepare`'s `.bin` (2,303,695 tokens). The blocks differ from the windows after the first 1,000 lines, because each batch of 1,000 lines drops its last partial block: of the first 4,000 blocks of 32 tokens of the validation split, the first 2,813 are the windows of `valid.bin` and the rest are shifted by the dropped tokens; of the 465 blocks of 512 (466 windows before), the first 175 (measured on wikitext-2's validation split, which is WikiText-103's).

## 3. Same settings, same dev cross-entropy

`config/train/prelim_repro.yaml` uses the prototype's settings: `prelim_cosine` (warmup 300), learning rate 1e-3, AdamW betas (0.9, 0.95), weight decay 0.01 on every parameter, gradient clipping 1.0, 10,000 steps of 32,768 tokens (1,024 blocks of 32 on one GPU), one Transformer layer, bf16 autocast, seed 0. The dev score is the mean cross-entropy over the first 4,000 blocks of the validation split (`config/eval/default.yaml`). The results below were scored on the first 4,000 windows of `valid.bin`, before the `datasets` pipeline; a rescore of the same models with the current code shares the first 2,813 of those blocks (section 2), so its numbers differ slightly.

Trainer draws its batches from a different random stream than the prototype, so the runs are not bit-identical. The target is the prototype's value within 0.03 nats.

On a Slurm cluster, with this repository checked out in `$R/code` and the `datasets` cache on a node-local or scratch disk (see [training.md](training.md#cache-and-offline-nodes)):

```bash
cd $R
export STATICLM_ROOT=$R HF_DATASETS_CACHE=/path/to/scratch/hf_datasets EVAL_CONFIG=config/eval/default.yaml
sbatch --export=ALL,PYTHON=/path/to/python3.12 code/scripts/slurm/setup.sbatch
# after the setup job has finished:
for c in residual raw; do
  sbatch --export=ALL,CONFIG=config/train/prelim_repro.yaml,NAME=prelim_$c,TRAIN_ARGS=--config_overrides=conditioning=$c \
    code/scripts/slurm/train_eval.sbatch
  sbatch --export=ALL,CONFIG=config/train/default.yaml,NAME=wsd_$c,TRAIN_ARGS=--config_overrides=conditioning=$c \
    code/scripts/slurm/train_eval.sbatch
done
```

### Results

Run on one RTX 3090 per job (Slurm jobs 73784 to 73787, about 16 minutes each). These runs used the first version of staticlm, before the repository was rebuilt as a stack of pull requests, at a commit that predates the change to dataloader worker seeding. The model, data and training code are the same as here, but with `dataloader_num_workers: 4` the current code draws a different batch sequence, so a rerun will not repeat these numbers exactly. Dev cross-entropy is the mean over 4,000 windows of 32 tokens; the bracket is the 95% bootstrap interval over windows.

| Config | Conditioning | Dev CE | Prototype | Difference |
|---|---|---|---|---|
| `prelim_repro.yaml` | `residual` | 2.3338 [2.3172, 2.3510] | 2.3332 | +0.0006 |
| `prelim_repro.yaml` | `raw` | 3.0203 [3.0002, 3.0416] | 3.0339 | -0.0136 |
| `default.yaml` (WSD) | `residual` | 2.1868 [2.1710, 2.2033] | | |
| `default.yaml` (WSD) | `raw` | 2.7771 [2.7576, 2.7979] | | |

Both `prelim_repro` runs are within 0.03 nats of the prototype. The `residual` value 2.3338 also equals, to four decimals, a rerun of the prototype on an A100 (2.3338), but the two are separate runs: the unrounded means are 2.33381 (staticlm) and 2.33379 (prototype rerun), and the intervals are [2.3172, 2.3510] and [2.3176, 2.3508]. The greedy overlaps also match the prototype closely: bag 0.578 / bigram 0.198 for `residual` (prototype 0.575 / 0.194) and 0.445 / 0.165 for `raw` (0.438 / 0.164). Each number comes from one seed, so the differences include seed-to-seed variation, which these runs do not measure. The WSD rows only record the default recipe as it was then, with a cosine decay, and were not tuned. `default.yaml` now decays linearly (see [training.md](training.md#learning-rate-schedules)), so a rerun of it trains with a different schedule.
