# Experiment tracking

W&B and TensorBoard logging is the Trainer's `report_to` with transformers' integrations. staticlm adds four things: a run name, W&B settings in the config, the extra metrics and part of the run records in both trackers under the same names, and a clear error when a tracker is missing.

## Install

```bash
pip install 'staticlm[tracking]'   # wandb and tensorboard
```

Without the extra, training and the tests work as before. Setting `report_to: wandb` or `report_to: tensorboard` without the package stops before training with an error that names the extra. `uv sync` installs both for development.

## Turn it on

```yaml
training:
  report_to: [wandb, tensorboard]
  run_name: my_run          # optional, see below
tracking:
  wandb_project: staticlm
  wandb_entity: my-team     # optional
  wandb_group: wsd-sweep    # optional
  wandb_tags: [residual, 1layer]
```

or on the command line: `--training.report_to='[wandb,tensorboard]' --tracking.wandb_project=staticlm`.

## Run name

`staticlm-train` names the run `<config file stem>_<YYYYmmdd-HHMMSS>_<job id>`, for example `default_20261130-090507_12345`. The job id is `SLURM_JOB_ID`, or `local` outside Slurm. Set `training.run_name` to choose the name yourself. The name is the W&B run name and the TensorBoard directory `<output_dir>/runs/<run_name>/`. A resumed run is a new launch with a new name; put the launches of one experiment in the same `wandb_group`.

When you call `staticlm.train.run.train` from Python, the name is whatever `training.run_name` holds. Without one, TensorBoard uses the Trainer's default directory, `<output_dir>/runs/<date>_<hostname>`.

## W&B settings

staticlm does not call `wandb.init` itself. The `tracking` fields are exported as the environment variables `wandb.init` reads:

| Field | Variable |
|---|---|
| `wandb_project` | `WANDB_PROJECT` (W&B's default is `huggingface`) |
| `wandb_entity` | `WANDB_ENTITY` |
| `wandb_group` | `WANDB_RUN_GROUP` |
| `wandb_tags` | `WANDB_TAGS` (comma-joined) |

A field left unset leaves the variable as it is. If the variable is already set to a different value, training stops with an error instead of picking one. Setting a `wandb_*` field without `wandb` in `report_to` is an error, and so is a tag that contains a comma (the separator of `WANDB_TAGS`). W&B files go to `<output_dir>/wandb/` unless `WANDB_DIR` is set. Other W&B settings (`WANDB_MODE`, `WANDB_LOG_MODEL`, `WANDB_WATCH`, ...) are read from the environment as usual.

staticlm sets these variables (and `TENSORBOARD_LOGGING_DIR`) only while the trainer is built and while it trains, and puts the previous values back afterwards. `staticlm.train.run.train` also finishes the W&B run it started and resets wandb, which reads its environment variables once per process. Calling `train` twice in one process therefore gives two W&B runs and two TensorBoard directories, each with its own settings. When you call `trainer.train()` yourself, finish the W&B run (`wandb.finish()` and `wandb.teardown()`) before the next training.

### Offline and not logged in

`WANDB_MODE=offline` logs to `<output_dir>/wandb/offline-run-*` without a network or a login; upload later with `wandb sync`. In the default online mode without a login, `wandb.init` raises `UsageError: No API key configured` when training starts, before the first step, and training stops. staticlm does not switch to offline mode on its own, so a run never silently goes unlogged. This differs from the design of this feature (design v2), which asked that training go on without a login; set `WANDB_MODE=offline` for that.

W&B records its own system metadata as well: host, user name, git state and the command line exactly as typed. staticlm's masking does not reach it, so a token passed as an option (`--training.hub_token=...`) is uploaded in that metadata. Pass tokens through environment variables instead, and see the W&B documentation to turn the metadata off. The table below covers only what staticlm sends.

## What both trackers get

| Item | W&B | TensorBoard |
|---|---|---|
| Trainer metrics (`loss`, `grad_norm`, `learning_rate`, `eval_loss`, ...) | `train/<name>`, `eval/<name>` | same names |
| staticlm metrics (`perplexity`, `param_norm`, `seconds_per_step`, `samples_per_second`, `tokens_per_second`, `max_memory_allocated_gib`, `batch_size`, `consumed_samples`, `optimizer/*`, `muon_learning_rate`, `eval_perplexity`) | `train/<name>`, `eval/perplexity` | same names |
| `TrainingArguments` | run config | text `args` |
| Model config | run config | text `model_config` |
| Part of `run_meta.json` (below) | run config key `run_meta` | text `run_meta` |
| Resolved staticlm config, tokens masked | run config key `staticlm_config` | text `staticlm_config` |

The `train/` and `eval/` prefixes come from transformers' `rewrite_logs`, which both integrations use. See [records.md](records.md) for the metrics and `run_meta.json`. The records reach the trackers only when `records.enabled` is true.

## What stays local and what the trackers get

Trackers are often shared with other people, so they get less than the local records by default.

| Item | Local, `<output_dir>/_staticlm/` | W&B and TensorBoard |
|---|---|---|
| Resolved config (`config.yaml`), values of `*_token` keys masked | yes | yes, as `staticlm_config` |
| `git.commit`, `git.dirty` | yes | yes |
| `versions`, `gpus`, `world_size` | yes | yes |
| `git.untracked` (paths of untracked files) | yes | only with `git_untracked` in `tracking.extra_run_meta` |
| `hostname` | yes | only with `hostname` |
| `environment` (Slurm variables, ...) | yes | only with `environment` |
| `command`, secret option values masked | yes | only with `command` |
| `launch`, `time`, `git.patch*` | yes | no |
| `uncommitted.patch`, `progress.jsonl` | yes | no |

```yaml
tracking:
  extra_run_meta: [hostname, command]
```

Items left out with `records.exclude` are in neither place.
