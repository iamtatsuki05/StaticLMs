# Run records and metrics

`staticlm-train` writes files that say which code, software, hardware and config produced a run, and when it started, resumed and saved. They sit in `<output_dir>/_staticlm/`, next to the Trainer's checkpoints. Only the world process zero writes them. The directory name starts with `_` because the Trainer's `push_to_hub` leaves `_*` out of the upload, so the records stay on your machine.

## What the Trainer already records

The Trainer keeps these, so staticlm does not duplicate them:

- `checkpoint-<step>/trainer_state.json`: `log_history` (every logged value), the global step and `num_input_tokens_seen` (see [Token counts](#token-counts)).
- `checkpoint-<step>/training_args.bin`: the full `TrainingArguments`.
- With `include_num_input_tokens_seen` on (off by default, see [Token counts](#token-counts)), every training log also gets `train_runtime` and `train_tokens_per_second`, the average since this launch started.

## Files staticlm adds

All in `<output_dir>/_staticlm/`:

| File | Written | Content |
|---|---|---|
| `config.yaml` | at train begin | The arguments as given: the flat config file merged with the command-line flags, plus the default `run_name` when none was given. The value of every key ending in `_token` (such as `hub_token`) is replaced by `<KEY>`, as `TrainingArguments.to_dict` does. It is a flat argument file, so `staticlm-train <output_dir>/_staticlm/config.yaml` reruns it; pass the token again if the run used one |
| `run_meta.json` | at train begin | Code, software, hardware and launch (below) |
| `uncommitted.patch` | at train begin, if the checkout has tracked changes | `git diff HEAD --binary`, byte for byte, cut at `run_records_max_patch_bytes` (default 1,000,000) |
| `progress.jsonl` | appended at start, resume, every checkpoint save and end | One JSON object per line |

A second launch into the same `output_dir`, usually a resume, writes `config.1.yaml`, `run_meta.1.json` and `uncommitted.1.patch` (then `.2`, ...), so the first launch's files are never overwritten. Its `progress.jsonl` lines carry `"launch": 1`.

### `run_meta.json`

| Key | Content | Leave out with `run_records_exclude` |
|---|---|---|
| `launch` | 0 for the first launch into `output_dir`, then 1, 2, ... | no |
| `time` | Local time with UTC offset | no |
| `world_size` | Number of training processes | no |
| `git` | `commit`, `dirty`, `untracked` (paths of untracked files) and, when there are tracked changes, `patch` (file name), `patch_bytes` (size of the whole diff) and `patch_truncated`. `null` if the code is not in a git checkout of staticlm | `git` |
| `versions` | `python`, `torch`, `cuda` (the CUDA version torch was built with), `transformers`, `staticlm` | `versions` |
| `gpus` | `count` and `names` of the visible CUDA devices | `gpus` |
| `hostname` | `socket.gethostname()` | `hostname` |
| `environment` | The variables listed in `run_records_environment` that are set | `environment` |
| `command` | `sys.argv` with the value of every option whose name contains `token`, `key`, `secret` or `password` replaced by `<MASKED>`, in both `--name=value` and `--name value` form (paths can include your home directory) | `command` |

The git state is read from the checkout that holds the imported `staticlm` package, which is the repository itself with `pip install -e` or `uv sync`. It is recorded only when that checkout is staticlm's repository: its top level holds `pyproject.toml` with the project name `staticlm` and the package at `src/staticlm`. Installed as a wheel (`pip install git+https://github.com/iamtatsuki05/staticlm.git`, `pip install staticlm`, with or without `[tracking]`), the package sits in `site-packages`, so no git information is kept and `git` is `null`, even when the virtualenv or your home directory is inside another git repository.

If a section cannot be collected (git is missing or fails inside staticlm's checkout, a GPU query raises, ...), it is written as `null` and one warning names it. Training goes on.

`environment` is an allowlist. No other variable is read. The default list is `SLURM_JOB_ID`, `SLURM_JOB_NAME`, `SLURM_ARRAY_JOB_ID`, `SLURM_ARRAY_TASK_ID`, `SLURM_JOB_PARTITION`, `SLURM_JOB_NUM_NODES`, `SLURM_NTASKS`, `SLURM_GPUS_ON_NODE`, `SLURM_CPUS_PER_TASK`, `CUDA_VISIBLE_DEVICES`, `WORLD_SIZE` and `LOCAL_WORLD_SIZE`. A name containing `TOKEN`, `KEY`, `SECRET`, `PASSWORD`, `PASSWD`, `CREDENTIAL` or `AUTH` is rejected when the arguments are parsed.

To leave the machine out of the records:

```yaml
run_records_exclude: [hostname, command]
```

`save_run_records: false` (or `--no_save_run_records`) writes none of these files.

### `progress.jsonl`

```json
{"event": "start", "time": "2026-11-30T10:00:00+09:00", "step": 0, "num_input_tokens_seen": 0, "job_id": "12345", "world_size": 1, "launch": 0}
{"event": "save", "time": "2026-11-30T10:20:00+09:00", "step": 2000, "num_input_tokens_seen": 65536000, "job_id": "12345", "world_size": 1, "launch": 0, "checkpoint": "checkpoint-2000"}
{"event": "resume", "time": "2026-11-30T12:00:00+09:00", "step": 2000, "num_input_tokens_seen": 65536000, "job_id": "12346", "world_size": 1, "launch": 1}
{"event": "end", "time": "2026-11-30T13:00:00+09:00", "step": 10000, "num_input_tokens_seen": 327680000, "job_id": "12346", "world_size": 1, "launch": 1}
```

`event` is `start`, `resume` (the run began from a checkpoint), `save` or `end`. `job_id` is `SLURM_JOB_ID`, `null` outside Slurm. `num_input_tokens_seen` is the number of input tokens trained on up to `step` (see [Token counts](#token-counts)). A run that crashes has no `end` line.

## Logged metrics

At every `logging_steps`, `StaticLMTrainer.log` adds these to the Trainer's `loss`, `grad_norm` and `learning_rate`. They are added before the Trainer copies the values into `log_history` and passes them to the `report_to` integrations, so every destination gets the same names.

| Name | Meaning |
|---|---|
| `perplexity` | `exp(loss)` |
| `param_norm` | L2 norm of all trained parameters (the frozen static table is left out) |
| `batch_size` | Blocks per optimizer step over all data-parallel processes (the Trainer's total train batch size) |
| `consumed_samples` | Blocks trained on so far: `global_step x batch_size`. Wrong after a resume that changes the batch size, the accumulation steps or the number of processes |
| `optimizer/{variance,variance_sqrt,momentum,weight}_{l2,l1,abs_max}` | Twelve values over every parameter the optimizer holds Adam state for: the L2 norm, the L1 norm and the largest absolute entry of the second-moment estimate (`exp_avg_sq`), its square root, the first-moment estimate (`exp_avg`) and the weights. These are the values llm-jp Megatron-LM logs as `optimizer/...`; W&B shows them as `train/optimizer/...`. Left out for parameters without these states. Under DeepSpeed ZeRO and AutoTP they cover only the part of the parameters this process holds |
| `optimizer/muon_{momentum,weight}_{l2,l1,abs_max}` | With `use_muon`: the same three norms of Muon's momentum buffer and of the matrices Muon updates. The `variance`, `momentum` and `weight` values above then cover only the parameters of the other optimizer |
| `muon_learning_rate` | With `use_muon`: Muon's learning rate at the step of the Trainer's `learning_rate`, which is the other optimizer's. It is the rate before torch's per-matrix scaling by `sqrt(max(1, rows / columns))` |
| `seconds_per_step` | Wall time per optimizer step over the logging interval. Data loading counts; evaluation and checkpoint saving do not. The clock starts at the first step of each launch, so start-up and, on a resume, skipping the batches read before the checkpoint do not count (nor does the data loading of that first step) |
| `samples_per_second` | Blocks per second over the interval, all processes together: the Trainer's total batch (`per_device_train_batch_size x data-parallel processes x gradient_accumulation_steps`) / `seconds_per_step`. AutoTP ranks share a batch, so they count once |
| `tokens_per_second` | Input tokens per second over the interval, all processes together, AutoTP ranks counted once: `samples_per_second x block_size` |
| `num_input_tokens_seen` | Input tokens trained on so far, in every log (evaluation and the final log included). See [Token counts](#token-counts) |
| `max_memory_allocated_gib` | Peak `torch.cuda.max_memory_allocated` on this process's GPU since the previous log. Absent on CPU |
| `eval_perplexity` | `exp(eval_loss)`, logged with each evaluation |

`samples_per_second` and `tokens_per_second` are per interval, unlike the Trainer's `train_tokens_per_second`, which averages from the start of the launch.

### Token counts

Every training block has the same length, `block_size`, so staticlm counts tokens from the step: `num_input_tokens_seen = global_step x batch_size x block_size`. It reads `block_size` from the training dataset's `input_ids` feature, which declares one length for every block (`List(Value('int32'), length=block_size)`, as `staticlm.data.language_modeling` builds it, `streaming` included); a dataset without one length is an error that points to `include_num_input_tokens_seen`. `batch_size` is the Trainer's total train batch size (`per_device_train_batch_size x gradient_accumulation_steps x data-parallel processes`). No step reads the batch or waits for the GPU. staticlm writes this count to `state.num_input_tokens_seen`, so the logs, `trainer_state.json` and `progress.jsonl` show the same number. Gradient accumulation and DDP change `batch_size`, not the formula. On a resume the count starts again from the checkpoint's step. Like `consumed_samples`, the count assumes that every launch of a run used the same `batch_size`. `global_batch_size` keeps it fixed when the number of GPUs changes. Under DeepSpeed AutoTP the ranks share one batch, and the count includes that batch once. `accelerator_config.split_batches: true` is an error with this count, because the Trainer's total train batch size then counts each process's share as a whole batch.

The count assumes that every batch is full. The last batch of an epoch holds the blocks left over, fewer than `batch_size`, but is counted as a full one, so the count runs ahead by less than one batch per epoch: under 0.03% with the shipped configs (estimated: they start at most 3 epochs in 10,000 steps or more), but 20% for 40 blocks in batches of 16 trained for 6 steps. For an exact count, set `dataloader_drop_last: true`, which skips that last batch (a test checks the count against the Trainer's), or use the Trainer's own count.

Packed rows (`packing: true`, see [training.md](training.md#packing)) differ in length, so staticlm counts them at their mean: `num_input_tokens_seen = round(global_step x batch_size x mean row length)`, where the mean row length is the tokens of the training rows, padding left out, over their number, computed once when training starts. No step reads the batch. The count of a step is an estimate, since a batch holds rows of other lengths than the mean; over an epoch the errors cancel, apart from the last batch as above. A resume counts from the checkpoint's step again. `include_num_input_tokens_seen: true` counts the padding of each batch too; `non_padding` counts the ids that are not `[PAD]`, since the packed batches hold no `attention_mask`: the tokens of the rows less any `[PAD]` written in the text, which the potion tokenizers also give id 0 (a test checks it over one epoch on a text without one).

staticlm does not use the Trainer's own count because it calls `.item()` after every micro-batch, which makes the CPU wait for the GPU (see [Steps that wait for the GPU](training.md#steps-that-wait-for-the-gpu)). To use the Trainer's count, set `include_num_input_tokens_seen: true` (or `non_padding`). staticlm then does not count, and the Trainer's number fills `num_input_tokens_seen` in the logs, `trainer_state.json` and `progress.jsonl`. `tokens_per_second` is then the Trainer's count per second over the interval, and every training log also gets the Trainer's `train_runtime` and `train_tokens_per_second`. Under AutoTP the Trainer's `num_input_tokens_seen` and `train_tokens_per_second` add up the batch of every rank, so they are `autotp_size` times the tokens trained on. staticlm's `tokens_per_second` divides that out.

### A NaN or infinite loss stops training

staticlm sets `logging_nan_inf_filter: false` (the Trainer's default is `true`). A NaN or infinite loss at any step then makes the logged `loss` of that interval NaN or infinite. `StaticLMTrainer.log` passes that log to `log_history` and the trackers, and then raises `RuntimeError`. When checkpoints are saved at logging steps, as in the shipped configs, the run stops before the checkpoint of that step is saved, so `save_total_limit` does not delete the last good checkpoint. A checkpoint saved between two logs can hold NaN weights: with a `save_steps` that is not a multiple of `logging_steps`, with `log_spaced_saves`, or at the last step when `max_steps` is not a multiple of `logging_steps`. A NaN after the last log makes the final `train_loss` NaN, and training stops at that log, before `staticlm-train` saves `final/`. Without fp16's loss scaler, one such step makes the weights NaN, and training could not recover. Resume from the last checkpoint, for example with a lower `learning_rate`.

The check reads the loss that the Trainer already averages at each `logging_steps`, so it adds no wait. It does not catch a loss that grows but stays finite. Watch `loss`, `grad_norm` and the `optimizer/*` norms for that.

With `logging_nan_inf_filter: true`, the Trainer replaces a NaN or infinite step loss with the mean of the earlier steps of the interval, training goes on until `max_steps`, and evaluation leaves NaN or infinite blocks out of `eval_loss`. Once the weights are NaN, every step is NaN, and the logged `loss` is `0.0` (`perplexity` 1.0) while `grad_norm` is NaN. Set it to `true` with fp16 if you want the loss scaler to skip such steps and keep training.

## Log-spaced checkpoints

`log_spaced_saves: true` saves at the steps llm-jp's Megatron-LM uses: 1 to 9, every 10 up to 90, every 100 up to 9,900, then every 1,000, plus the last step. It replaces the `save_steps` rule, so `save_steps` is not used, and it needs `save_strategy: steps`.

These options are errors together with `log_spaced_saves`:

- `save_total_limit`: it deletes the early, densely spaced checkpoints that log-spaced saving is for. The shipped configs set `save_total_limit: 1`, so remove that line. A flag cannot set it back to `null`.
- `load_best_model_at_end` and `metric_for_best_model`: the best evaluation step is usually not a saved step, so the Trainer would keep or load a checkpoint that is not the best.
