# Configuration

`staticlms train` and `staticlms eval` accept a config file and command-line flags parsed by `HfArgumentParser`, using the same argument names as Hugging Face `TrainingArguments` and `transformers`' `run_clm.py` example script. `staticlms train` groups its arguments into three dataclasses (model, data, and training), while `staticlms eval` uses two dataclasses (evaluation settings plus the data arguments shared with `staticlms train`).

## Training (`staticlms train`)

```bash
staticlms train [CONFIG] [--flag value ...]
```

`CONFIG` is an optional flat YAML (`.yaml`, `.yml`), JSON (`.json`), or TOML (`.toml`) file mapping argument names to values; the file extension selects the parser. Command-line flags override values from the file. Unknown keys, unknown flags, and syntax errors in the config file raise an error naming the offending key, flag, or file. `argparse` converts command-line flags to each argument's target type, while Pydantic (in lax mode) converts values read from the config file: `"false"` becomes `false`, `"1e-3"` becomes `0.001`, and an integer is accepted where a float is expected. Unconvertible values, booleans given for numeric arguments, and out-of-range values fail with an error naming the argument. Validation runs in four stages (reading the file, checking for unknown keys, checking cross-argument rules, and validating values); the command prints all errors from the first failing stage and exits with status 1. Run `staticlms train --help` to list every argument and its default.

YAML, JSON, and TOML produce identical parsed arguments for equivalent content, as in the three examples below, with four format-specific differences:

- YAML parses exponential notation as a float only when both a decimal point and a signed exponent are present (`1.0e-3`). It reads `1e-3` and `1.0e3` as strings, which Pydantic then converts for float arguments; JSON and TOML parse `1e-3` as a number.
- TOML has no `null` literal. Omit a key to keep its default value.
- YAML and TOML parse unquoted dates such as `2026-12-02` as date objects, which fail validation for string arguments. Wrap dates in quotes.
- Dictionary arguments such as `lr_scheduler_kwargs` take a mapping in YAML, an object in JSON, and a table or inline table in TOML.

```yaml
static_model_name_or_path: minishlab/potion-base-8M
config_name: examples/config/model/lm_static.json
dataset_name: Salesforce/wikitext
dataset_config_name: wikitext-103-raw-v1
output_dir: outputs/small
learning_rate: 1.0e-3
lr_scheduler_type: warmup_stable_decay
lr_scheduler_kwargs:
  num_decay_steps: 3000
  decay_type: linear
```

```json
{
  "static_model_name_or_path": "minishlab/potion-base-8M",
  "config_name": "examples/config/model/lm_static.json",
  "dataset_name": "Salesforce/wikitext",
  "dataset_config_name": "wikitext-103-raw-v1",
  "output_dir": "outputs/small",
  "learning_rate": 1e-3,
  "lr_scheduler_type": "warmup_stable_decay",
  "lr_scheduler_kwargs": {"num_decay_steps": 3000, "decay_type": "linear"}
}
```

```toml
static_model_name_or_path = "minishlab/potion-base-8M"
config_name = "examples/config/model/lm_static.json"
dataset_name = "Salesforce/wikitext"
dataset_config_name = "wikitext-103-raw-v1"
output_dir = "outputs/small"
learning_rate = 1e-3
lr_scheduler_type = "warmup_stable_decay"

[lr_scheduler_kwargs]
num_decay_steps = 3000
decay_type = "linear"
```

```bash
staticlms train examples/config/train/lm_static.yaml --max_steps 100 --config_overrides input_embedding=static_unit
```

Logging matches `run_clm.py`: the main process logs StaticLMs and `transformers` messages at INFO (change this with `--log_level`), and worker processes log at WARNING. Importing `staticlms` as a Python library leaves your logging configuration untouched.

Sample training configs live under `examples/config/train/`: `lm_baseline.yaml`, `lm_static.yaml`, and `lm_static_tied.yaml` for causal language models; `mlm_static.yaml` for a masked language model; `lm_baseline_fineweb_packed.yaml` and `mlm_static_fineweb_packed.yaml` for sequence packing; and `lm_static_distributed.yaml` for multi-GPU runs. Configs for the experimental models in `research/` live under `research/config/` (see [research/README.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README.md)).

### Where each argument is described

`staticlms train --help` prints all arguments and defaults in three groups:

- Model (`ModelArguments`): the static embedding model, model config file, and config overrides
- Data (`DataTrainingArguments`): arguments matching `transformers`' `run_clm.py` and `run_mlm.py` (v4.55.0) in both name and default
- Training (`StaticLMTrainingArguments`): `transformers.TrainingArguments` plus `global_batch_size`, `use_muon`, `muon_learning_rate`, and `muon_momentum`

`staticlms schema train` exports the same argument definitions as a JSON Schema (see [below](#config-file-schema-staticlms-schema)). Detailed behavior is documented in each feature's guide:

| Topic | Guide |
|---|---|
| Model config fields (`config_name`): `input_embedding`, `output_embedding`, `output_small_size`, `output_embedding_size`, `output_static_unit`, `text_config` | [`StaticLMConfig`](../api/models.md#staticlmsconfig) in the API reference, and [architecture.md](../conceptual/architecture.md#language-model) |
| Tokenization into fixed-length blocks and differences from `run_clm.py` | [training.md](training.md#data) |
| `datasets` cache and running on offline nodes (including static models) | [training.md](training.md#cache-and-offline-nodes) |
| `train_blocks`, `validation_blocks`, and pre-tokenizing with `staticlms tokenize` | [training.md](training.md#token-block-directories) |
| `mlm`, `mlm_probability` | [training.md](training.md#masked-language-model) |
| `packing` and packing options | [training.md](training.md#packing) |
| `logging_nan_inf_filter` | [training.md](training.md#steps-that-wait-for-the-gpu) |
| `use_muon` and Muon arguments | [training.md](training.md#optimizer) |
| Saved checkpoint contents and provenance metadata | [training.md](training.md#saving-and-sharing), [architecture.md](../conceptual/architecture.md#hugging-face-integration) |
| `global_batch_size`, `deepspeed` | [distributed.md](distributed.md) |
| `report_to` and tracker environment variables | [tracking.md](tracking.md) |

### Rules that the help does not state

- You must set one of `dataset_name`, `train_file`, or `train_blocks`.
- `config_overrides` applies `key=value` pairs after loading the model config, including configs loaded via `config_name` (unlike `run_clm.py`). To modify inner `text_config` fields, use `text_config_overrides` with the backbone's own field names (for example `n_layer=4` for GPT-2). Passing `--config_overrides` on the command line replaces the entire string from the config file rather than merging with it, so repeat any pairs you want to keep.
- Unknown keys in a model config file or unsupported field values (such as an unknown `input_embedding`) raise an error before training starts. Setting `output_embedding_size` in a model config requires `output_static_model_name_or_path`, whose embedding table width must equal `output_embedding_size`.
- List arguments such as `label_names` accept space-separated values after a single flag: `--label_names start_positions end_positions`. `report_to` is an exception: on the command line it accepts a single integration name or `all` (`--report_to wandb tensorboard` is an error, and `--report_to wandb,tensorboard` is parsed as one integration name). To enable multiple trackers, pass a list in the config file: `report_to: [wandb, tensorboard]` (see [tracking.md](tracking.md#turn-it-on)).
- Argument parsing rejects the following combinations under `invalid arguments`, naming the conflicting arguments:
  - `dataset_name` together with `train_file` or `validation_file`
  - `train_blocks` or `validation_blocks` together with any raw-text or packing option (`dataset_name`, `dataset_config_name`, `train_file`, `validation_file`, `validation_split_percentage`, `keep_linebreaks`, `streaming`, `preprocessing_num_workers`, `overwrite_cache`, or `packing`)
  - `mlm_probability` other than 0.15 without `mlm: true`
  - `packing_strategy` other than `bfd_split`, or `packing_mask_document_starts: false`, without `packing: true`
  - `packing` together with `streaming`
  - `packing_mask_document_starts: false` together with `mlm`
  - `streaming` together with `preprocessing_num_workers` or `overwrite_cache`
  - `global_batch_size` together with `per_device_train_batch_size` or `auto_find_batch_size`
  - `use_muon` together with `deepspeed`
- Passing `train_file` and `validation_file` with different file extensions also fails, naming the files rather than the argument names: `the data files are read by one datasets builder, so need one extension: {'train': 'a.txt', 'validation': 'b.json'}`.
- Setting `static_model_revision` or `output_static_model_revision` alongside a local directory passes initial argument parsing and fails during model construction, naming the directory: `<directory> is a local directory, so revision='main' cannot apply to it`. Setting `output_static_model_revision` without `output_static_model_name_or_path` also fails during model construction: `output_static_model_revision needs output_static_model_name_or_path`.
- `tokenizer_name_or_path` trains with an alternate tokenizer instead of the static model's bundled tokenizer and saves it with the trained model. Every token in the alternate tokenizer must match the prefix of the static model's vocabulary ID for ID. When the static table has extra rows beyond `len(tokenizer)`, StaticLMs slices the first `len(tokenizer)` rows, records the full original row count in `config.static_table_rows`, and computes embedding scaling over the kept rows. Model construction stops with an error if the tokenizer has more tokens than the table has rows, if any token ID disagrees (reporting the first mismatched ID), if `tokenizer_revision` points to a local directory, or if a truncated table is paired with `output_static_model_name_or_path`. Pre-tokenized block directories must be built with the same alternate tokenizer (`staticlms tokenize --static_model_name_or_path` must name the tokenizer's model, such as `minishlab/potion-base-8M` when training `static_model_name_or_path: minishlab/potion-base-32M` with `tokenizer_name_or_path: minishlab/potion-base-8M`), or the vocabulary check stops the run.
- `streaming` requires `max_steps` and a dataset with a validation split (read only when `eval_strategy` runs evaluation).

## Defaults taken from transformers and torch

Arguments shared with `transformers` or PyTorch keep their upstream defaults unless listed below:

| Setting | StaticLMs | Upstream default | Reason |
|---|---|---|---|
| `lr_scheduler_type` | `warmup_stable_decay` | `linear` (`TrainingArguments`) | Default choice for training from scratch ([training.md](training.md#learning-rate-schedules)) |
| WSD `decay_type` | `linear` | `cosine` (`get_wsd_schedule`) | The author's choice |
| WSD `num_decay_steps` | 0.3 of training steps | required (`get_wsd_schedule`) | Chosen with the default schedule |
| Attention | flash SDPA path on unmasked full blocks (`staticlms_sdpa`) | `sdpa` | Faster training with matching outputs |
| `num_threads` (ONNX) | `min(4, usable CPUs)` | 0 (ONNX Runtime pins one thread per physical core) | Under a restricted CPU set, ONNX Runtime's default was 1.6x to 9.7x slower at decoding than the fastest thread count |
| `packing_strategy` | `bfd_split` | `bfd` (`trl`'s `pack_dataset`) | `bfd` drops 48% of tokens on the first 20,000 FineWeb documents at `block_size: 512` |
| Unset `block_size` | model's `max_position_embeddings` | capped at 1024 (`run_clm.py`) | Prevents a 2,048-token model from training at 1,024 without warning |
| `model_type` | `static_lm` | unset (`run_clm.py`) | StaticLMs trains `static_lm` models |
| `max_new_tokens` (`staticlms eval`) | 64 | `generate`'s `max_length: 20` | Leaves room to generate after a 256-token prompt |
| `classifier_pooling` | `mean` | `cls` (`ModernBertConfig`) | Causal backbones restrict token 0 to attending to itself; on bidirectional backbones `mean` also scored higher in a GLUE pilot (GLUE-L4, the mean over the four largest tasks: 81.5 vs. 80.8, one seed) |
| `provider` (ONNX) | `CPUExecutionProvider` | first available provider (`sentence-transformers` ONNX backend) | StaticLMs targets CPU inference and validates decode steps on CPU |
| `temperature`, `top_p` (`staticlms serve`) | unset (uses model `generation_config`, greedy by default) | 1 and 1 (OpenAI Completions API) | Matches `transformers` `generate` |
| Muon weight decay | Trainer's `weight_decay` (0.0) | 0.1 (`torch.optim.Muon`) | Controls both optimizers with one argument |
| Default `text_config` `vocab_size`, `bos_token_id`, `eos_token_id` | 1, none, none | 50257, 50256, 50256 (`GPT2Config`) | Static embedding table replaces GPT-2's token table |

Earlier versions of StaticLMs used different defaults for the five arguments below; specify the previous value explicitly to match older runs. Because `bf16` now defaults to `false` in `staticlms eval`, `--no_bf16` has been removed; pass `--bf16 false`.

| Argument | Previous default | Current default | Upstream source |
|---|---|---|---|
| `muon_learning_rate` (`staticlms train`) | 0.02 | 1e-3 | `lr` in `torch.optim.Muon` |
| `per_device_eval_batch_size` (`staticlms eval`) | 256 | 8 | `TrainingArguments` |
| `bf16` (`staticlms eval`) | true | false | `TrainingArguments` |
| `seed` (`staticlms eval`) | 0 | 42 | `TrainingArguments` |
| `logging_nan_inf_filter` (`staticlms train`) | false | true | `TrainingArguments` |

Leaving `seed` unset changes random noise, generation sampling (`evaluator_name_or_path`), and bootstrap resamples (which shifts confidence intervals). Changing `bf16` alters `ce` on CUDA. Changing `per_device_eval_batch_size` affects evaluation runtime, `decode_step_ms` when `backend` is set, and `ce` on int8-quantized ONNX graphs (`quantize`), where dynamic quantization depends on the batch (see [generation.md](generation.md)). All shipped evaluation configs set `seed`, `bf16`, and `per_device_eval_batch_size` explicitly, so their outputs remain unchanged. Setting `logging_nan_inf_filter: true` synchronizes with the GPU at every step to inspect the loss ([training.md](training.md#steps-that-wait-for-the-gpu)); the shipped training configs and the sweep configs in `research/config/` set `logging_nan_inf_filter: false`.

## Evaluation (`staticlms eval`)

`staticlms eval` accepts `[CONFIG] [--flag value ...]` with the same YAML, JSON, and TOML parsing and flag-override rules as `staticlms train`. It logs StaticLMs messages to stdout and `transformers` messages to stderr at INFO (or `--log_level`).

See `examples/config/eval/lm.yaml` for causal language model perplexity/cross-entropy, `examples/config/eval/lm_generation.yaml` for continuation generation quality, and `examples/config/eval/lm_fineweb.yaml` for models trained on FineWeb. `staticlms eval` reads the model architecture from `config.json` in `model_name_or_path` and loads the tokenizer saved alongside it.

`staticlms eval --help` lists arguments in two groups: Eval (required `model_name_or_path` and `output_file`, plus batch size, bootstrap, continuation generation, and inference backend options) and Data (the `staticlms train` data arguments excluding `train_file`, `train_blocks`, `max_train_samples`, `mlm`, and `mlm_probability`). `staticlms schema eval` prints the corresponding JSON Schema. Additional validation rules:

- You must set one of `dataset_name`, `validation_file`, or `validation_blocks`.
- Setting `evaluator_name_or_path` to a saved `static_lm` checkpoint enables continuation generation and reference-model scoring (see [training.md](training.md#generation-quality)). Passing `prefix_length`, `max_new_tokens`, or `temperatures` without `evaluator_name_or_path` raises an error.
- With `packing: true`, `ce` averages the per-row mean cross-entropies and is not comparable to fixed-block `ce`. `packing` cannot be combined with `streaming` or generation evaluation (see [training.md](training.md#packing)).
- `temperatures` accepts space-separated values after one flag (`--temperatures 1.0 0.7`), and all values must be distinct.
- `prefix_length + max_new_tokens` cannot exceed `block_size` or the evaluator's `max_position_embeddings`; otherwise `staticlms eval` stops after loading the evaluator with `prefix_length + max_new_tokens is <n>, but the blocks hold <block_size> tokens and the evaluator has max_position_embeddings=<m>`.
- `backend` scores blocks through an inference backend (see [generation.md](generation.md#measure-a-backend-from-the-command-line)). `num_threads`, `quantize`, `file_name`, `provider`, and `export` apply only to `backend: onnx` and raise an error without it unless left at their defaults; `backend: torch` takes no extra settings. `packing` and `evaluator_name_or_path` are rejected when `backend` is set, even when given at their default values, and `bf16` is ignored (as on CPU).

Arguments and metrics specific to the experimental models in `research/` (`noise_ratios`, `greedy`, `flow_steps`) belong to the `research/` evaluation script; see [research/README.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README.md#configuration).

## Token blocks (`staticlms tokenize`)

`staticlms tokenize [CONFIG] [--flag value ...]` uses the same config and flag parser as `staticlms train`. `text_file`, `static_model_name_or_path`, `block_size`, `output_dir`, and `cache_dir` are required. `add_special_tokens`, `append_eos_token`, `keep_linebreaks`, and `preprocessing_num_workers` behave just as in `staticlms train`, and any training or evaluation run reading the resulting directory must match `add_special_tokens`, `append_eos_token`, and `block_size`. See `examples/config/tokenize/fineweb.yaml`, `staticlms tokenize --help`, and [training.md](training.md#token-block-directories) for directory layout and usage with `train_blocks` and `validation_blocks`.

## Config file schema (`staticlms schema`)

`staticlms schema tokenize`, `staticlms schema train`, `staticlms schema eval`, and `staticlms schema serve` print the JSON Schema for each command's config file, listing every argument's type, default, and description while disallowing unknown keys. Because required arguments can be supplied on the command line, no key is marked required in the schema. `staticlms schema result` prints the JSON Schema for `staticlms eval` output files. Schema-aware editors provide autocomplete and inline validation; for example, the VS Code YAML extension reads a modeline comment on line 1:

```bash
staticlms schema train > train.schema.json
```

```yaml
# yaml-language-server: $schema=train.schema.json
static_model_name_or_path: minishlab/potion-base-8M
```

The JSON Schema enforces strict JSON/YAML types: `staticlms` reads YAML with PyYAML (YAML 1.1), which parses `1e-3` as a string unless written `1.0e-3`; `staticlms` converts it at runtime, but a schema-aware editor can flag it, so prefer `1.0e-3`. Conversely, open string arguments such as `lr_scheduler_type` or `optim` accept any string in the schema, while the CLI rejects unrecognized names at startup. Generated schemas cover `staticlms` CLI arguments only and flag `research/`-only arguments as unknown keys.
