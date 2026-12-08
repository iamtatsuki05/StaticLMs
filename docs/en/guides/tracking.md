# Experiment tracking

StaticLMs logs experiments to W&B and TensorBoard through the Trainer's `report_to` option and `transformers` integrations. StaticLMs sends its extra metrics to both trackers under the same names.

## Install

```bash
pip install 'staticlms[tracking]'   # wandb and tensorboard
```

Training and tests work without this extra when tracking is off. If you set `report_to: wandb` or `report_to: tensorboard` without installing the corresponding package, `transformers` raises an error naming the missing package when building the Trainer (after building the model and tokenizing the text, before step 1). In a development checkout, `uv sync` installs both packages.

## Turn it on

```yaml
report_to: [wandb, tensorboard]
run_name: my_run          # optional, see below
```

In a config file, pass a list to enable multiple trackers at once. On the command line, `--report_to` accepts a single integration (`--report_to wandb`) or `all` to enable every installed tracker. Set the W&B project and other W&B options with environment variables (see [W&B settings](#wb-settings)):

```bash
export WANDB_PROJECT=staticlms
staticlms train examples/config/train/lm_static.yaml --report_to wandb
```

## Run name

`run_name` sets the W&B run name; if you omit it, W&B generates one. TensorBoard ignores `run_name` and writes to `<output_dir>/runs/<date-time>_<hostname>/` unless you set `TENSORBOARD_LOGGING_DIR`. Pushing a model with the Trainer excludes `<output_dir>/runs/` from the upload (see [Saving and sharing](training.md#saving-and-sharing)); call `upload_folder` yourself if you want to upload TensorBoard logs. Resuming from a checkpoint creates a new W&B run, so set `WANDB_RUN_GROUP` to group launches from the same experiment.

## W&B settings

StaticLMs neither calls `wandb.init` nor sets W&B environment variables. Configure W&B yourself through the environment variables it reads:

| Variable | Meaning |
|---|---|
| `WANDB_PROJECT` | Project (W&B defaults to `huggingface`) |
| `WANDB_ENTITY` | Team or user |
| `WANDB_RUN_GROUP` | Group |
| `WANDB_TAGS` | Comma-separated tags |

W&B writes local files to `./wandb/` in the working directory unless you set `WANDB_DIR`. If `wandb/` sits at the root of `output_dir`, the Trainer excludes it when pushing to the Hub (see [Saving and sharing](training.md#saving-and-sharing)). W&B reads other environment variables (`WANDB_MODE`, `WANDB_LOG_MODEL`, `WANDB_WATCH`, and others) as usual.

The `transformers` W&B integration starts a new run only when none is active in the process. Calling `staticlms.cli.train.train` twice in one Python process with `report_to: wandb` logs both runs into the same W&B run unless you call `wandb.finish()` between them.

### Offline and not logged in

`WANDB_MODE=offline` writes logs locally to `./wandb/offline-run-*` (or under `WANDB_DIR`) without network access or a login; upload them later with `wandb sync`. In the default online mode without a configured login, `wandb.init` raises `UsageError: No API key configured` before step 1 and stops training. StaticLMs never switches to offline mode on its own, preventing unlogged runs; set `WANDB_MODE=offline` when you want to train without logging in.

W&B also records system metadata, including the host, user name, git state, and exact command line. Passing a token as a command-line flag (`--hub_token ...`) exposes it in that uploaded metadata. Pass tokens through environment variables instead, and see the W&B documentation to disable metadata collection.

## What both trackers get

| Item | W&B | TensorBoard |
|---|---|---|
| Trainer metrics (`loss`, `grad_norm`, `learning_rate`, `eval_loss`, ...) | `train/<name>`, `eval/<name>` | same names |
| StaticLMs metrics (`perplexity`, `param_norm`, `seconds_per_step`, `samples_per_second`, `tokens_per_second`, `num_input_tokens_seen`, `max_memory_allocated_gib`, `batch_size`, `consumed_samples`, `optimizer/*`, `muon_learning_rate`, `eval_perplexity`) | `train/<name>`, `eval/perplexity` | same names |
| `TrainingArguments` | run config | text `args` |
| Model config | run config | text `model_config` |

Both integrations apply `transformers`' `rewrite_logs`, which adds the `train/` and `eval/` prefixes. See [Logged metrics](training.md#logged-metrics) for metric definitions.
