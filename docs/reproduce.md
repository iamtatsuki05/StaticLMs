# Reproducing the preliminary experiment

staticlm was extracted from a one-file prototype (`sd.py`, kept outside this repository). Three checks tie the two together: the same weights give the same logits, the same corpus gives the same token files, and the same training settings give the same dev cross-entropy.

## 1. Same weights, same logits

`scripts/tools/check_prelim_parity.py` imports `sd.py`, builds its `Span` model (`--mode span --plan true --target c`) for five backbones (Transformer with 0, 1 and 4 layers, GRU 1, LSTM 1) and the three conditionings, randomizes every weight, copies the weights into a `ReScanDecoder`, and compares logits and cross-entropy on one batch in float32.

```bash
uv run python scripts/tools/check_prelim_parity.py --sd_path /path/to/prelim/sd.py \
    --output tests/staticlm/model/data/prelim_parity.npz
```

All 15 cases agree within 4.8e-7 (tolerance 1e-5). The `.npz` file stores the inputs, weights and `sd.py` logits, and `tests/staticlm/model/test_prelim_parity.py` repeats the comparison in CI without `sd.py`.

### Option mapping

| `sd.py` | staticlm |
|---|---|
| `--cond z` | `conditioning: raw` |
| `--cond z --tok_static` | `conditioning: show_rows` |
| `--cond res` | `conditioning: residual` |
| `--arch tf/gru/lstm --layers N` | `backbone: transformer/gru/lstm`, `num_layers: N` |
| `--T 32 --K 32` | `max_positions: 32` |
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
| `real.pos.weight` | `backbone.position_embedding.weight` (only when `num_layers > 0`) |
| `real.blocks.{i}.n1.*` / `n2.*` | `backbone.layers.{i}.norm1.*` / `norm2.*` |
| `real.blocks.{i}.att.qkv.*` / `att.o.*` | `backbone.layers.{i}.attn.qkv.*` / `attn.out.*` |
| `real.blocks.{i}.ff.0.*` / `ff.2.*` | `backbone.layers.{i}.mlp.0.*` / `mlp.2.*` |
| `real.norm.*` | `backbone.norm.*` |
| `real.rnn.*` | `backbone.rnn.*` |
| `out.*` | `lm_head.*` |
| `Eu`, `gk`, `Ecz`, `Wo.weight`, `log_s` | not used on this path; dropped |

## 2. Same corpus, same token files

`staticlm-prepare config/data/wikitext103_potion8m.yaml` writes `valid.bin`, `test.bin` and `table.npy` that are byte-identical (same MD5) to the files the prototype's `prep_data.py` produced. `train.bin` was not compared. The cluster runs in section 3 did not use a `train.bin` written by `staticlm-prepare` either: their jobs pass `--data.train_file` pointing at `train.bin` in the prototype's data directory (`sd-prelim/data/`), so they trained on the prototype's own `train.bin`.

## 3. Same settings, same dev cross-entropy

`config/train/prelim_repro.yaml` uses the prototype's settings: `prelim_cosine` (warmup 300), learning rate 1e-3, AdamW betas (0.9, 0.95), weight decay 0.01 on every parameter, gradient clipping 1.0, 10,000 steps of 32,768 tokens (1,024 windows of 32 on one GPU), one Transformer layer, bf16 autocast, seed 0. The dev score is the mean cross-entropy over the first 4,000 windows of `valid.bin`.

Trainer draws its batches from a different random stream than the prototype, so the runs are not bit-identical. The target is the prototype's value within 0.03 nats.

On a Slurm cluster, with this repository checked out in `$R/code` and the token files in `$DATA`:

```bash
cd $R
export STATICLM_ROOT=$R DATA_DIR=$DATA
sbatch --export=ALL,PYTHON=/path/to/python3.12 code/scripts/slurm/setup.sbatch
# after the setup job has finished:
for c in residual raw; do
  sbatch --export=ALL,CONFIG=config/train/prelim_repro.yaml,NAME=prelim_$c,TRAIN_ARGS=--model.conditioning=$c \
    code/scripts/slurm/train_eval.sbatch
  sbatch --export=ALL,CONFIG=config/train/default.yaml,NAME=wsd_$c,TRAIN_ARGS=--model.conditioning=$c \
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

Both `prelim_repro` runs are within 0.03 nats of the prototype. The `residual` value 2.3338 also equals, to four decimals, a rerun of the prototype on an A100 (2.3338), but the two are separate runs: the unrounded means are 2.33381 (staticlm) and 2.33379 (prototype rerun), and the intervals are [2.3172, 2.3510] and [2.3176, 2.3508]. The greedy overlaps also match the prototype closely: bag 0.578 / bigram 0.198 for `residual` (prototype 0.575 / 0.194) and 0.445 / 0.165 for `raw` (0.438 / 0.164). Each number comes from one seed, so the differences include seed-to-seed variation, which these runs do not measure. The WSD rows only record the default recipe; they were not tuned.
