# Experiment tracking

W&B and TensorBoard logging is the Trainer's `report_to` with transformers' integrations. staticlm adds its extra metrics, which reach both trackers under the same names.

## Install

```bash
pip install 'staticlm[tracking]'   # wandb and tensorboard
```

Without the extra, training and the tests work as before. Setting `report_to: wandb` or `report_to: tensorboard` without the package stops with transformers' error that names the missing package. It comes when the Trainer is built, after the model is built and the text tokenized, before the first step. `uv sync` installs both for development.

## Turn it on

```yaml
report_to: [wandb, tensorboard]
run_name: my_run          # optional, see below
```

On the command line, `--report_to` takes one integration (`--report_to wandb`) or `all`, every installed one. Choose the W&B project and the other W&B settings with environment variables (see W&B settings below):

```bash
export WANDB_PROJECT=staticlm
staticlm train examples/config/train/lm_static.yaml --report_to wandb
```

## Run name

`run_name` is the W&B run name; without it, W&B picks one. TensorBoard does not use it: it writes to the Trainer's default directory, `<output_dir>/runs/<date-time>_<hostname>/`, unless `TENSORBOARD_LOGGING_DIR` is set. A push by the Trainer leaves that `runs/` directory out (see [Saving and sharing](training.md#saving-and-sharing)); `upload_folder` called by hand uploads it. A resumed run is a new W&B run; put the launches of one experiment in the same W&B group (`WANDB_RUN_GROUP`).

## W&B settings

staticlm does not call `wandb.init` and sets no environment variable. Set the variables that W&B reads yourself:

| Variable | Meaning |
|---|---|
| `WANDB_PROJECT` | Project (W&B's default is `huggingface`) |
| `WANDB_ENTITY` | Team or user |
| `WANDB_RUN_GROUP` | Group |
| `WANDB_TAGS` | Tags, comma-separated |

W&B files go to `./wandb/` in the working directory unless `WANDB_DIR` is set. When that puts `wandb/` at the root of `output_dir`, a push by the Trainer leaves it out (see [Saving and sharing](training.md#saving-and-sharing)). Other W&B settings (`WANDB_MODE`, `WANDB_LOG_MODEL`, `WANDB_WATCH`, ...) are read from the environment as usual.

transformers' W&B integration starts a run only when none is open. Calling `staticlm.cli.train.train` twice in one process with `report_to: wandb` therefore logs both trainings into the same W&B run. Call `wandb.finish()` between them to get two runs.

### Offline and not logged in

`WANDB_MODE=offline` logs to `./wandb/offline-run-*` (or under `WANDB_DIR`) without a network or a login; upload later with `wandb sync`. In the default online mode without a login, `wandb.init` raises `UsageError: No API key configured` when training starts, before the first step, and training stops. staticlm does not switch to offline mode on its own, so a run never silently goes unlogged. This differs from the design of this feature (design v2), which asked that training go on without a login; set `WANDB_MODE=offline` for that.

W&B records its own system metadata as well: host, user name, git state and the command line exactly as typed, so a token passed as an option (`--hub_token ...`) is uploaded in that metadata. Pass tokens through environment variables instead, and see the W&B documentation to turn the metadata off.

## What both trackers get

| Item | W&B | TensorBoard |
|---|---|---|
| Trainer metrics (`loss`, `grad_norm`, `learning_rate`, `eval_loss`, ...) | `train/<name>`, `eval/<name>` | same names |
| staticlm metrics (`perplexity`, `param_norm`, `seconds_per_step`, `samples_per_second`, `tokens_per_second`, `num_input_tokens_seen`, `max_memory_allocated_gib`, `batch_size`, `consumed_samples`, `optimizer/*`, `muon_learning_rate`, `eval_perplexity`) | `train/<name>`, `eval/perplexity` | same names |
| `TrainingArguments` | run config | text `args` |
| Model config | run config | text `model_config` |

The `train/` and `eval/` prefixes come from transformers' `rewrite_logs`, which both integrations use. See [Logged metrics](training.md#logged-metrics) for the metrics.
