# Experiment tracking

W&B and TensorBoard logging is the Trainer's `report_to` with transformers' integrations. rescan adds four things: a run name, W&B settings in the config, the extra metrics and run records in both trackers under the same names, and a clear error when a tracker is missing.

## Install

```bash
pip install 'rescan[tracking]'   # wandb and tensorboard
```

Without the extra, training and the tests work as before. Setting `report_to: wandb` or `report_to: tensorboard` without the package stops before training with an error that names the extra. `uv sync` installs both for development.

## Turn it on

```yaml
training:
  report_to: [wandb, tensorboard]
  run_name: my_run          # optional, see below
tracking:
  wandb_project: rescan
  wandb_entity: my-team     # optional
  wandb_group: wsd-sweep    # optional
  wandb_tags: [residual, 1layer]
```

or on the command line: `--training.report_to='[wandb,tensorboard]' --tracking.wandb_project=rescan`.

## Run name

`rescan-train` names the run `<config file stem>_<YYYYmmdd-HHMMSS>_<job id>`, for example `default_20261130-090507_12345`. The job id is `SLURM_JOB_ID`, or `local` outside Slurm. Set `training.run_name` to choose the name yourself. The name is the W&B run name and the TensorBoard directory `<output_dir>/runs/<run_name>/`. A resumed run is a new launch with a new name; put the launches of one experiment in the same `wandb_group`.

When you call `rescan.train.run.train` from Python, the name is whatever `training.run_name` holds. Without one, TensorBoard uses the Trainer's default directory, `<output_dir>/runs/<date>_<hostname>`.

## W&B settings

rescan does not call `wandb.init` itself. The `tracking` fields are exported as the environment variables `wandb.init` reads:

| Field | Variable |
|---|---|
| `wandb_project` | `WANDB_PROJECT` (W&B's default is `huggingface`) |
| `wandb_entity` | `WANDB_ENTITY` |
| `wandb_group` | `WANDB_RUN_GROUP` |
| `wandb_tags` | `WANDB_TAGS` (comma-joined) |

A field left unset leaves the variable as it is. If the variable is already set to a different value, training stops with an error instead of picking one. W&B files go to `<output_dir>/wandb/` unless `WANDB_DIR` is set. Other W&B settings (`WANDB_MODE`, `WANDB_LOG_MODEL`, `WANDB_WATCH`, ...) are read from the environment as usual.

### Offline and not logged in

`WANDB_MODE=offline` logs to `<output_dir>/wandb/offline-run-*` without a network or a login; upload later with `wandb sync`. In the default online mode without a login, `wandb.init` raises `UsageError: No API key configured` when training starts, before the first step. rescan does not switch to offline mode on its own, so a run never silently goes unlogged.

W&B records its own system metadata as well (host, git state, command). See the W&B documentation to turn that off.

## What both trackers get

| Item | W&B | TensorBoard |
|---|---|---|
| Trainer metrics (`loss`, `grad_norm`, `learning_rate`, `eval_loss`, ...) | `train/<name>`, `eval/<name>` | same names |
| rescan metrics (`perplexity`, `param_norm`, `seconds_per_step`, `samples_per_second`, `tokens_per_second`, `max_memory_allocated_gib`, `eval_perplexity`) | `train/<name>`, `eval/perplexity` | same names |
| `TrainingArguments` | run config | text `args` |
| Model config | run config | text `model_config` |
| `run_meta.json` (launch, git, versions, GPUs, ...) | run config key `run_meta` | text `run_meta` |
| Resolved rescan config | run config key `rescan_config` | text `rescan_config` |

The `train/` and `eval/` prefixes come from transformers' `rewrite_logs`, which both integrations use. See [records.md](records.md) for the metrics and `run_meta.json`. The records reach the trackers only when `records.enabled` is true.
