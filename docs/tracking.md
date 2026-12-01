# Experiment tracking

W&B and TensorBoard logging is the Trainer's `report_to` with transformers' integrations. staticlm adds three things: a run name, the extra metrics and part of the run records in both trackers under the same names, and a clear error when a tracker is missing.

## Install

```bash
pip install 'staticlm[tracking]'   # wandb and tensorboard
```

Without the extra, training and the tests work as before. Setting `report_to: wandb` or `report_to: tensorboard` without the package stops before training with an error that names the extra. `uv sync` installs both for development.

## Turn it on

```yaml
report_to: [wandb, tensorboard]
run_name: my_run          # optional, see below
```

On the command line, `--report_to` takes one integration (`--report_to wandb`) or `all`, every installed one. Choose the W&B project and the other W&B settings with environment variables (see W&B settings below):

```bash
export WANDB_PROJECT=staticlm
staticlm-train config/train/default.yaml --report_to wandb
```

## Run name

`staticlm-train` names the run `<config file stem>_<YYYYmmdd-HHMMSS>_<job id>`, for example `default_20261130-090507_12345`. The job id is `SLURM_JOB_ID`, or `local` outside Slurm. Set `run_name` to choose the name yourself. The name is the W&B run name. TensorBoard does not use it: it writes to the Trainer's default directory, `<output_dir>/runs/<date-time>_<hostname>/`, unless `TENSORBOARD_LOGGING_DIR` is set. A resumed run is a new launch with a new name; put the launches of one experiment in the same W&B group (`WANDB_RUN_GROUP`).

`parse_arguments` sets the same default name, so `train(parse_arguments([...]))` from Python names the run the same way.

## W&B settings

staticlm does not call `wandb.init` and sets no environment variable. Set the variables that W&B reads yourself:

| Variable | Meaning |
|---|---|
| `WANDB_PROJECT` | Project (W&B's default is `huggingface`) |
| `WANDB_ENTITY` | Team or user |
| `WANDB_RUN_GROUP` | Group |
| `WANDB_TAGS` | Tags, comma-separated |

W&B files go to `./wandb/` in the working directory unless `WANDB_DIR` is set. Other W&B settings (`WANDB_MODE`, `WANDB_LOG_MODEL`, `WANDB_WATCH`, ...) are read from the environment as usual.

transformers' W&B integration starts a run only when none is open. Calling `staticlm.train.run.train` twice in one process with `report_to: wandb` therefore logs both trainings into the same W&B run. Call `wandb.finish()` between them to get two runs.

### Offline and not logged in

`WANDB_MODE=offline` logs to `./wandb/offline-run-*` (or under `WANDB_DIR`) without a network or a login; upload later with `wandb sync`. In the default online mode without a login, `wandb.init` raises `UsageError: No API key configured` when training starts, before the first step, and training stops. staticlm does not switch to offline mode on its own, so a run never silently goes unlogged. This differs from the design of this feature (design v2), which asked that training go on without a login; set `WANDB_MODE=offline` for that.

W&B records its own system metadata as well: host, user name, git state and the command line exactly as typed. staticlm's masking does not reach it, so a token passed as an option (`--hub_token ...`) is uploaded in that metadata. Pass tokens through environment variables instead, and see the W&B documentation to turn the metadata off. The table below covers only what staticlm sends.

## What both trackers get

| Item | W&B | TensorBoard |
|---|---|---|
| Trainer metrics (`loss`, `grad_norm`, `learning_rate`, `eval_loss`, ...) | `train/<name>`, `eval/<name>` | same names |
| staticlm metrics (`perplexity`, `param_norm`, `seconds_per_step`, `samples_per_second`, `tokens_per_second`, `num_input_tokens_seen`, `max_memory_allocated_gib`, `batch_size`, `consumed_samples`, `optimizer/*`, `muon_learning_rate`, `eval_perplexity`) | `train/<name>`, `eval/perplexity` | same names |
| `TrainingArguments` | run config | text `args` |
| Model config | run config | text `model_config` |
| Part of `run_meta.json` (below) | run config key `run_meta` | text `run_meta` |
| staticlm arguments as given, tokens masked | run config key `staticlm_config` | text `staticlm_config` |

The `train/` and `eval/` prefixes come from transformers' `rewrite_logs`, which both integrations use. See [records.md](records.md) for the metrics and `run_meta.json`. The records reach the trackers only when `save_run_records` is true.

## What stays local and what the trackers get

Trackers are often shared with other people, so they get less than the local records by default.

| Item | Local, `<output_dir>/_staticlm/` | W&B and TensorBoard |
|---|---|---|
| Arguments as given (`config.yaml`), values of `*_token` keys masked | yes | yes, as `staticlm_config` |
| `git.commit`, `git.dirty` | yes | yes |
| `versions`, `gpus`, `world_size` | yes | yes |
| `git.untracked` (paths of untracked files) | yes | only with `git_untracked` in `tracker_extra_run_meta` |
| `hostname` | yes | only with `hostname` |
| `environment` (Slurm variables, ...) | yes | only with `environment` |
| `command`, secret option values masked | yes | only with `command` |
| `launch`, `time`, `git.patch*` | yes | no |
| `uncommitted.patch`, `progress.jsonl` | yes | no |

```yaml
tracker_extra_run_meta: [hostname, command]
```

Items left out with `run_records_exclude` are in neither place.
