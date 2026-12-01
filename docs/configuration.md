# Configuration

Every command reads one config file and validates it with pydantic before doing any work. Unknown keys and invalid values stop the command with an error that names the field.

## File formats and overrides

Config files can be YAML (`.yaml`, `.yml`), JSON (`.json`) or TOML (`.toml`). The shipped files are YAML, under `config/`, in the same tree as `scripts/` and `src/staticlm/`.

Any value can be overridden on the command line. A dot addresses a field inside a section:

```bash
staticlm-train config/train/default.yaml --model.conditioning=raw --training.max_steps=100
```

Each command runs `cli()`, which sets up logging (INFO for staticlm, WARNING for other libraries) and runs `main(config_file_path, **kwargs)` through `fire`. The scripts under `scripts/` call the same `cli()`, so the same overrides work with `python scripts/train/train.py ...`. Importing staticlm as a library does not change your logging configuration.

## Training (`staticlm-train`)

Six sections (`records` and `tracking` are optional). See `config/train/default.yaml` and `config/train/prelim_repro.yaml` for the decoder, and `config/train/lm_baseline.yaml`, `config/train/lm_static.yaml` , `config/train/lm_span.yaml` and `config/train/lm_flow.yaml` for the language models.

### `model`

`architecture` is required and picks the model. Each architecture accepts only its own fields.

#### `architecture: rescan` (ReScan decoder)

| Field | Default | Meaning |
|---|---|---|
| `backbone` | `transformer` | `transformer`, `gru` or `lstm` |
| `conditioning` | `residual` | `raw`, `show_rows` or `residual` (see [architecture.md](architecture.md)) |
| `hidden_size` | 256 | Decoder width |
| `num_hidden_layers` | 1 | Backbone depth. `0` is allowed for `transformer` |
| `num_attention_heads` | 4 | Attention heads |
| `max_position_embeddings` | 32 | Sentence length. Training windows have exactly this many tokens |

#### `architecture: static_lm` (language model)

| Field | Default | Meaning |
|---|---|---|
| `input_embedding` | `learned` | `learned`, `static`, `static_small`, `static_unit`, `small_only` or `static_init` (see [architecture.md](architecture.md#language-model)) |
| `output_embedding` | `learned` | `learned` or `static`, which scores against the fixed static rows |
| `hidden_size` | 256 | Model width |
| `num_hidden_layers` | 1 | Transformer layers. `0` is allowed |
| `num_attention_heads` | 4 | Attention heads |
| `max_position_embeddings` | 512 | Window length. Training windows have exactly this many tokens |

#### `architecture: span_lm` (two-stage language model)

See [architecture.md](architecture.md#two-stage-language-model). `config/train/lm_span.yaml` lists every field.

| Field | Default | Meaning |
|---|---|---|
| `hidden_size` | 256 | Width of the planner and the realizer |
| `num_hidden_layers` | 1 | Realizer layers. `0` is allowed |
| `planner_layers` | 4 | Planner layers. `0` is allowed |
| `num_attention_heads` | 4 | Attention heads |
| `max_position_embeddings` | 512 | Window length, a multiple of `span_length` |
| `span_length` | 8 | Tokens per span, at least 4 |
| `conditioning` | `residual` | `raw` or `residual`, applied within each span |
| `plan` | `joint` | `joint`, `detach`, `free`, `oracle` or `flow` |
| `target` | `content_order` | `content` or `content_order` |
| `gamma` | 0.7 | Decay of the order weights |
| `plan_loss_weight` | 1.0 | Weight of the regression loss (`joint`, `detach`) or of the flow-matching loss (`flow`) |
| `plan_noise` | 0.0 | Relative noise on the true span vector the realizer reads during training (`plan: oracle` or `flow`) |
| `planner_only` | `false` | Train the planner alone on the regression loss (`plan: joint` only) |
| `flow_unconditional` | `false` | Give the flow head no planner context, the baseline for its loss (`plan: flow` only) |

An option that would have no effect with the chosen `plan` (`plan_noise` without `oracle` or `flow`, `planner_only` without `joint`, `flow_unconditional` without `flow`) is an error when the config is read.

For every architecture, `vocab_size` and `embedding_size` come from the table and are not set here.

### `table`

| Field | Default | Meaning |
|---|---|---|
| `source` | `npy` | `npy` (a `.npy` file) or `model2vec` (a Hub id or local directory with `model.safetensors`) |
| `path` | required | File, directory or Hub id |
| `random_seed` | `null` | If set, the values are replaced by Gaussian noise of the same shape (random-table control) |

The table is always scaled so that its median row norm is 1.

### `data`

| Field | Default | Meaning |
|---|---|---|
| `train_file` | required | uint16 `.bin` file from `staticlm-prepare` |
| `train_windows` | `random` | `random`: windows at random offsets, with replacement. `epoch`: the non-overlapping windows, in a new random order each pass |
| `eval_file` | `null` | Optional `.bin` file for `eval_strategy` during training |
| `max_eval_windows` | `null` | Windows taken from the start of `eval_file` |

### `training`

Keyword arguments of `StaticLMTrainingArguments`, which is `transformers.TrainingArguments` plus the three fields below, and one key `staticlm-train` reads itself:

| Field | Default | Meaning |
|---|---|---|
| `custom_lr_scheduler` | `null` | A schedule transformers does not ship (`prelim_cosine`). Used in place of `lr_scheduler_type`; a non-default `lr_scheduler_type` or a non-empty `lr_scheduler_kwargs` alongside it is an error |
| `decay_all_parameters` | `false` | Apply weight decay to biases and LayerNorm weights as well |
| `log_spaced_saves` | `false` | Save at llm-jp Megatron-LM's log-spaced steps (1-9, every 10 to 90, every 100 to 9,900, then every 1,000) and at the last step, in place of every `save_steps`. Needs `save_strategy: steps`; `save_total_limit`, `load_best_model_at_end` and `metric_for_best_model` are errors with it (see [records.md](records.md)) |
| `use_muon` | `false` | Train the `nn.Linear` weight matrices (all but the vocabulary projection) with `torch.optim.Muon` and the rest with `optim` |
| `muon_learning_rate` | `0.02` | Peak learning rate of Muon |
| `muon_momentum` | `0.95` | Momentum of Muon |
| `global_batch_size` | `null` | Windows per optimizer step over all processes, in place of `per_device_train_batch_size`, which becomes `global_batch_size / (data-parallel processes x gradient_accumulation_steps)`. Not divisible, or set together with `per_device_train_batch_size`, is an error (see [distributed.md](distributed.md)) |

DeepSpeed AutoTP (`tensor_parallel.autotp_size` above 1) has only been checked with `architecture: rescan` and is an error for the others; DDP and ZeRO are not restricted by architecture.

All other fields (`output_dir`, `max_steps`, `per_device_train_batch_size`, `learning_rate`, `adam_beta1`, `bf16`, `report_to`, `deepspeed`, `torch_compile`, ...) keep their transformers meaning. A `deepspeed` config with an `optimizer` or `scheduler` section is an error, and so is one when DeepSpeed is not installed (see [distributed.md](distributed.md)). The model is saved to `<output_dir>/final`. `staticlm-train` sets `run_name` to `<config file stem>_<YYYYmmdd-HHMMSS>_<job id>` when the config leaves it unset (see [tracking.md](tracking.md)).

### `records`

Run records written to `<output_dir>/_staticlm/` (see [records.md](records.md)).

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Write `config.yaml`, `run_meta.json`, `uncommitted.patch` and `progress.jsonl` |
| `exclude` | `[]` | `run_meta.json` sections to leave out: `git`, `versions`, `gpus`, `hostname`, `environment`, `command` |
| `environment` | Slurm job variables, `CUDA_VISIBLE_DEVICES`, `WORLD_SIZE`, `LOCAL_WORLD_SIZE` | Environment variables to record when set. No other variable is read; names that look like credentials are rejected |
| `max_patch_bytes` | `1000000` | Longest `uncommitted.patch` to write. A longer diff is cut and `run_meta.json` has `git.patch_truncated: true` |

### `tracking`

W&B settings for `report_to: wandb`, exported as the environment variables `wandb.init` reads, and what the trackers get of the run records (see [tracking.md](tracking.md)). A `wandb_*` value without `wandb` in `report_to`, or one that contradicts an already set variable, is an error.

| Field | Default | Meaning |
|---|---|---|
| `wandb_project` | `null` | `WANDB_PROJECT` |
| `wandb_entity` | `null` | `WANDB_ENTITY` |
| `wandb_group` | `null` | `WANDB_RUN_GROUP` |
| `wandb_tags` | `[]` | `WANDB_TAGS`. A tag with a comma is an error |
| `extra_run_meta` | `[]` | `run_meta.json` items to send to W&B and TensorBoard on top of the default: `command`, `environment`, `hostname`, `git_untracked` |

## Evaluation (`staticlm-eval`)

See `config/eval/default.yaml` for the decoder, `config/eval/lm.yaml` for the language models and `config/eval/lm_generation.yaml` for generation quality. The command reads the model type from the saved `config.json`.

| Field | Default | Meaning |
|---|---|---|
| `model_path` | required | Directory from `save_pretrained`, or a Hub id |
| `eval_file` | required | uint16 `.bin` file |
| `output_file` | required | JSON result |
| `max_windows` | 4000 | Windows of `max_position_embeddings` tokens from the start of `eval_file` |
| `batch_size` | 256 | Windows per forward pass |
| `bf16` | `true` | bf16 autocast on CUDA. Ignored on CPU |
| `noise_ratios` | `[0.2, 0.5]` | Extra cross-entropy with noise of this relative length on the sentence vector. Decoder only: must be `[]` for a language model |
| `greedy` | `true` | Also decode greedily and score word overlap. Decoder only: must be `false` for a language model |
| `bootstrap_samples` | 1000 | Resamples for the 95% intervals |
| `seed` | 0 | Seed for noise, sampling and bootstrap |
| `generation` | `null` | Also generate continuations and score them (language models only; see below) |

`generation` (see [training.md](training.md#generation-quality)):

| Field | Default | Meaning |
|---|---|---|
| `evaluator_path` | required | Saved `static_lm` model that scores the generated tokens |
| `prefix_length` | 256 | Prompt tokens per window (a multiple of `span_length` for `span_lm`) |
| `num_tokens` | 64 | Tokens to generate (a multiple of `span_length` for `span_lm`) |
| `temperatures` | `[1.0, 0.7]` | Sampling temperatures for a `static_lm` model |
| `flow_steps` | `[32, 8]` | Euler steps of the flow sampler for a `span_lm` model with `plan: flow` |

## Data preparation (`staticlm-prepare`)

See `config/data/wikitext103_potion8m.yaml`.

| Field | Default | Meaning |
|---|---|---|
| `output_dir` | required | Where `table.npy` and `<split>.bin` go |
| `static_model` | `minishlab/potion-base-8M` | model2vec model giving the tokenizer and the table |
| `dataset_name`, `dataset_config` | WikiText-103 raw | Passed to `datasets.load_dataset` |
| `data_files` | `null` | `data_files` for local corpora (for example with `dataset_name: text`) |
| `splits` | train / valid / test | Output file stem to dataset split |
| `text_column` | `text` | Column with the text |
| `batch_size` | 20000 | Lines per tokenizer call |
| `add_special_tokens` | `false` | Keep the special tokens the tokenizer puts around every text (`[CLS]` and `[SEP]` for the potion tokenizers), as transformers' `run_clm.py` does, so that document starts and ends are marked. The same strings written in a text give the same tokens |

Empty lines are dropped. Token ids are concatenated in corpus order without special tokens, so windows can cross line boundaries.
