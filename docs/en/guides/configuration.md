# Configuration

`staticlm train` takes its arguments the way transformers' example script `run_clm.py` does: three dataclasses read by `HfArgumentParser`, with the names of `TrainingArguments` and `run_clm.py`. `staticlm eval` reads its own the same way, into two dataclasses, one of which is the data arguments shared with `staticlm train`.

## Training (`staticlm train`)

```bash
staticlm train [CONFIG] [--flag value ...]
```

`CONFIG` is an optional flat YAML (`.yaml`, `.yml`), JSON (`.json`) or TOML (`.toml`) file that maps argument names to values; its suffix picks the parser. Flags on the command line override its values. A key or flag that is no argument is an error that names it, and so is a file its parser rejects. Flags are converted to the argument's type by argparse. Values in the file are converted by pydantic (in its lax mode): the string `"false"` is the bool `false`, the string `"1e-3"` the float 0.001, and an int is accepted where a float is expected. A value that cannot be converted, a bool given for a number, or a value outside the argument's range is an error that names the argument; the command prints the errors of the first failing check (reading the file, its unknown keys, the checks across arguments, then the values) and exits with status 1. `staticlm train --help` lists every argument with its default.

The three formats give the same arguments for the same content, as these three files do. They differ in a few values:

- YAML reads a number with an exponent as a float only with a decimal point and a signed exponent; it reads `1e-3` and `1.0e3` as strings, which a float argument then converts. JSON and TOML read `1e-3` as a number.
- TOML has no null. Leave a key out to keep its default.
- YAML and TOML read an unquoted date such as `2026-12-02` as a date, which is an error for a string argument. Quote it.
- A dict argument such as `lr_scheduler_kwargs` is a mapping in YAML, an object in JSON, and a table or an inline table in TOML.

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
staticlm train examples/config/train/lm_static.yaml --max_steps 100 --config_overrides input_embedding=static_unit
```

Logging follows `run_clm.py`: INFO from staticlm and transformers on the main process (set `--log_level` to change it), WARNING on the other processes. Importing staticlm as a library does not change your logging configuration.

The shipped files are under `examples/config/train/`: `lm_baseline.yaml`, `lm_static.yaml` and `lm_static_tied.yaml` for the language models; `mlm_static.yaml` for the masked language model; `lm_baseline_fineweb_packed.yaml` and `mlm_static_fineweb_packed.yaml` for packing; `lm_static_distributed.yaml` for multi-GPU runs. The configs of the research models are in `research/config/` (see [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md)).

### Model arguments (`ModelArguments`)

| Argument | Default | Meaning |
|---|---|---|
| `static_model_name_or_path` | required | model2vec model (Hub id such as `minishlab/potion-base-8M`, or a local directory with `model.safetensors`) whose embedding matrix is the static table. The table is scaled so that its median row norm is 1, and it sets the config's `vocab_size` and `embedding_size`. Its tokenizer is saved with the trained model. A node without network reads it from the Hub cache (`HF_HUB_OFFLINE=1`), so download it there first |
| `static_model_revision` | `null` | Branch, tag or commit of `static_model_name_or_path` on the Hub, which pins the table and the tokenizer. An error with a local directory. A `static_lm` model records the Hub id as `static_model_id` and the commit the revision resolved to as `static_model_revision` in its config, with the SHA-256 of the table file; for a local directory it records the SHA-256 alone, not the path |
| `output_static_model_name_or_path` | `null` | model2vec model whose embedding matrix is a separate output table: `output_embedding` `static`, `static_small` and `static_init` score against it instead of the input's table, for example `minishlab/potion-base-2M` beside `minishlab/potion-base-8M`. It must have as many rows as the input table, and its tokenizer must give every token the id that the input model's tokenizer gives it (both are read and compared), else it is an error. Its width sets the config's `output_embedding_size`; a model config that states another width is an error. A `static_lm` model only. `static_table_random_seed` does not replace it |
| `output_static_model_revision` | `null` | Branch, tag or commit of `output_static_model_name_or_path` on the Hub. An error with a local directory, and without `output_static_model_name_or_path` |
| `config_name` | `null` | Model config JSON. Its `model_type` picks the model, and a key the config class lacks is an error. The shipped ones, in `examples/config/model/`, are the models of the shipped training configs |
| `model_type` | `static_lm` | Model whose default config is used when `config_name` is not set: `static_lm` |
| `config_overrides` | `null` | Comma-separated `key=value` pairs applied to the config after it is loaded, for example `input_embedding=static,output_embedding=static`. It cannot reach into a `static_lm` model's `text_config`. Unlike `run_clm.py`, it also applies on top of `config_name`. A flag replaces the whole string from the file, so repeat the pairs you want to keep |
| `text_config_overrides` | `null` | Comma-separated `key=value` pairs applied to a `static_lm` model's `text_config`, with the Transformer's own names: `n_layer=4` for GPT-2 |
| `static_table_random_seed` | `null` | Replace the table with Gaussian noise of the same shape from this seed (random-table control). A `static_lm` model records it as `static_table_random_seed` |

A config value the model rejects (an unknown `input_embedding`, for example) is an error before training starts.

The model config fields:

`model_type: static_lm` (language model)

| Field | Default | Meaning |
|---|---|---|
| `input_embedding` | `learned` | `learned`, `static`, `static_small`, `static_unit`, `small_only` or `static_init` (see [architecture.md](../conceptual/architecture.md#language-model)) |
| `output_embedding` | `learned` | `learned`, `static`, `static_small`, `static_init` or `small_only` (see [architecture.md](../conceptual/architecture.md#language-model)) |
| `output_small_size` | `0` | Width of the learned output table of `static_small` and `small_only` (the rank of `small_only`). Required by those two, 0 for the others |
| `output_embedding_size` | `null` | Width of a separate output table (`output_static_model_name_or_path` sets it). `null` scores against the input's table. Only with `static`, `static_small` and `static_init` |
| `output_static_unit` | `false` | Score against the fixed static rows scaled to length 1 (see [architecture.md](../conceptual/architecture.md#language-model)). Only with `static` and `static_small` |
| `text_config` | one GPT-2 layer | The Transformer's config, with its `model_type` and its own field names (GPT-2: `n_embd`, `n_layer`, `n_head`, `n_positions`). Its `max_position_embeddings` is the longest input and the default `block_size`. A dict must state each dropout field whose default is not 0 (see [architecture.md](../conceptual/architecture.md#language-model)). `n_layer: 0` is allowed |

### Data arguments (`DataTrainingArguments`)

The names and defaults of transformers' `run_clm.py` and `run_mlm.py` (v4.55.0). How the text becomes blocks, and where staticlm differs from those scripts, is in [training.md](training.md#data). `dataset_name` or `train_file` is required. The validation split is read only when the Trainer evaluates (`eval_strategy`).

| Argument | Default | Meaning |
|---|---|---|
| `train_file` | `null` | Text file to train on, as `validation_file` |
| `dataset_name` | `null` | Dataset for `datasets.load_dataset`: a Hub id such as `Salesforce/wikitext`, or a local directory. An error together with `train_file` or `validation_file` |
| `dataset_config_name` | `null` | Its configuration, such as `wikitext-103-raw-v1` |
| `validation_file` | `null` | Text file to score on: `.txt` (one text per line), `.csv`, `.json` or `.parquet` (the column `text`, else the first column), local or `hf://`. Same extension as `train_file` |
| `validation_split_percentage` | 5 | Without a validation split (or `validation_file`), the first this many percent of the train split are held out for validation and not trained on (1 to 99) |
| `keep_linebreaks` | `true` | Keep the line breaks of `.txt` files (each line is one text either way) |
| `add_special_tokens` | `true` | Put the tokenizer's special tokens around every text (`[CLS]` and `[SEP]` for the potion tokenizers), as `run_clm.py` does. `false` keeps the text tokens only (the shipped WikiText-103 configs, as in the preliminary experiment). Score a model with the setting it was trained with |
| `block_size` | model's | Tokens per block. Defaults to, and must not exceed, the `max_position_embeddings` of the model's Transformer |
| `max_eval_samples` | `null` | Score only the first this many blocks of the validation split. With `packing`, the first rows, which hold the longest texts of the first batches |
| `streaming` | `false` | Read and tokenize while iterating, without the `datasets` cache. Needs data with a validation split. Training then reads the blocks in file order and needs `max_steps` |
| `preprocessing_num_workers` | `null` | Processes for `datasets.map` (not with `streaming`) |
| `overwrite_cache` | `false` | Tokenize again instead of reading the `datasets` cache (not with `streaming`) |
| `max_train_samples` | `null` | Train only on the first this many blocks. With `packing`, the first rows, which hold the longest texts of the first batches |
| `mlm` | `false` | Train the config's masked language model (`AutoModelForMaskedLM`, for a bidirectional `text_config`) on blocks masked by `DataCollatorForLanguageModeling`, instead of the causal language model. See [training.md](training.md#masked-language-model) |
| `mlm_probability` | 0.15 | Share of tokens to predict with `mlm`; 80% of them become `[MASK]`, 10% a random token, 10% stay. Special tokens are never chosen. A value other than 0.15 without `mlm: true` is an error |
| `packing` | `false` | Pack whole texts into rows of at most `block_size` tokens, in which a token attends only to its own text, instead of blocks. Needs trl 1.19 or later (`pip install 'staticlm[packing]'`) and a `static_lm` model with full attention in every layer (GPT-2, BERT; not ModernBERT); not with `streaming`. See [training.md](training.md#packing) |
| `packing_strategy` | `bfd_split` | `bfd_split` packs the rest of a text longer than `block_size` as further texts, each from position 0 and without the pieces before it; `bfd` cuts it off. Only with `packing` |
| `packing_mask_document_starts` | `true` | Leave the first token of each text out of the causal language model loss. Only with `packing`; not with `mlm` |

### Training arguments (`StaticLMTrainingArguments`)

`transformers.TrainingArguments` plus the arguments below. All the others (`output_dir`, `max_steps`, `per_device_train_batch_size`, `learning_rate`, `adam_beta1`, `bf16`, `report_to`, `deepspeed`, `torch_compile`, ...) keep their transformers meaning. The model is saved at the root of `output_dir`, with its tokenizer and model card (see [training.md](training.md#saving-and-sharing)).

| Argument | Default | Meaning |
|---|---|---|
| `global_batch_size` | `null` | Blocks per optimizer step over all processes. `per_device_train_batch_size` becomes `global_batch_size / (data-parallel processes x gradient_accumulation_steps)`. Not divisible, a `per_device_train_batch_size` other than its default, or `auto_find_batch_size` alongside it is an error (see [distributed.md](distributed.md)) |
| `logging_nan_inf_filter` | `false` | The Trainer's argument, whose default is `true` in the Trainer. `false` checks no step's loss, and a NaN or infinite training loss stops training at the next log. `true` checks every step, which makes the CPU wait for the GPU, logs such a loss as the mean of the other steps and keeps training (see [training.md](training.md#steps-that-wait-for-the-gpu)) |
| `use_muon` | `false` | Train the `nn.Linear` weight matrices (all but the vocabulary projection) with `torch.optim.Muon` and the rest with `optim` |
| `muon_learning_rate` | `0.02` | Peak learning rate of Muon |
| `muon_momentum` | `0.95` | Momentum of Muon |

A list argument takes several values after one flag: `--report_to wandb tensorboard`.

A `deepspeed` config with an `optimizer` or `scheduler` section is an error, and so is one when DeepSpeed is not installed (see [distributed.md](distributed.md)).

W&B and TensorBoard take their settings from their own environment variables (`WANDB_PROJECT`, `TENSORBOARD_LOGGING_DIR`, ...; see [tracking.md](tracking.md)).

## Evaluation (`staticlm eval`)

`staticlm eval` takes `[CONFIG] [--flag value ...]` as `staticlm train` does: an optional flat YAML, JSON or TOML file, flags that override it, and an error for a key or flag that is no argument. `--help` lists the arguments. It logs as `staticlm train` does, at INFO or the level of `--log_level`: staticlm's messages to standard output, transformers' to standard error.

See `examples/config/eval/lm.yaml` for the language models, `examples/config/eval/lm_generation.yaml` for generation quality and `examples/config/eval/lm_fineweb.yaml` for a model trained on FineWeb. The command reads the model type from the saved `config.json` and tokenizes with the tokenizer saved next to it.

The data arguments are those of `staticlm train` without `train_file`, `max_train_samples`, `mlm` and `mlm_probability`; `dataset_name` or `validation_file` is required:

| Argument | Default | Meaning |
|---|---|---|
| `dataset_name` | `null` | Dataset for `datasets.load_dataset`: a Hub id such as `Salesforce/wikitext`, or a local directory. An error together with `train_file` or `validation_file` |
| `dataset_config_name` | `null` | Its configuration, such as `wikitext-103-raw-v1` |
| `validation_file` | `null` | Text file to score on: `.txt` (one text per line), `.csv`, `.json` or `.parquet` (the column `text`, else the first column), local or `hf://`. Same extension as `train_file` |
| `validation_split_percentage` | 5 | Without a validation split (or `validation_file`), the first this many percent of the train split are held out for validation and not trained on (1 to 99) |
| `keep_linebreaks` | `true` | Keep the line breaks of `.txt` files (each line is one text either way) |
| `add_special_tokens` | `true` | Put the tokenizer's special tokens around every text (`[CLS]` and `[SEP]` for the potion tokenizers), as `run_clm.py` does. `false` keeps the text tokens only (the shipped WikiText-103 configs, as in the preliminary experiment). Score a model with the setting it was trained with |
| `block_size` | model's | Tokens per block. Defaults to, and must not exceed, the `max_position_embeddings` of the model's Transformer |
| `max_eval_samples` | `null` | Score only the first this many blocks of the validation split. With `packing`, the first rows, which hold the longest texts of the first batches |
| `streaming` | `false` | Read and tokenize while iterating, without the `datasets` cache. Needs data with a validation split. Training then reads the blocks in file order and needs `max_steps` |
| `preprocessing_num_workers` | `null` | Processes for `datasets.map` (not with `streaming`) |
| `overwrite_cache` | `false` | Tokenize again instead of reading the `datasets` cache (not with `streaming`) |
| `packing` | `false` | Score packed rows of whole texts, each token within its own text, instead of blocks: `ce` is the mean of the rows' means, not comparable with the `ce` of blocks. Not with `streaming` or generation. See [training.md](training.md#packing) |
| `packing_strategy` | `bfd_split` | As in training. Only with `packing` |
| `packing_mask_document_starts` | `true` | As in training: leave the first token of each text unscored. Only with `packing` |

The other arguments:

| Field | Default | Meaning |
|---|---|---|
| `model_name_or_path` | required | Directory from `save_pretrained`, or a Hub id |
| `output_file` | required | JSON result |
| `per_device_eval_batch_size` | 256 | Blocks per forward pass |
| `bf16` | `true` | bf16 autocast on CUDA. Ignored on CPU |
| `bootstrap_samples` | 1000 | Resamples for the 95% intervals |
| `seed` | 0 | Seed for noise, sampling and bootstrap |
| `evaluator_name_or_path` | `null` | Saved `static_lm` model that scores generated continuations. Set, a language model also generates (see [training.md](training.md#generation-quality)); setting one of the three arguments below without it is an error |
| `prefix_length` | 256 | Prompt tokens per block |
| `max_new_tokens` | 64 | Tokens to generate |
| `temperatures` | `[1.0, 0.7]` | Sampling temperatures for a `static_lm` model |
| `log_level` | `passive` | Level of the log messages, as `TrainingArguments.log_level`: `passive` logs at INFO |

A list takes several values after one flag: `--temperatures 1.0 0.7`. The research models' arguments and metrics (`noise_ratios`, `greedy`, `flow_steps`) belong to the research entry point; see [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#configuration).

## Config file schema (`staticlm schema`)

`staticlm schema train` and `staticlm schema eval` print the JSON Schema of a config file of either command: every argument with its type, default and description, and no other key. No argument is required in the file, since flags can give the rest. `staticlm schema result` prints the schema of the JSON that `staticlm eval` writes. An editor that reads JSON Schema completes and checks a config file with it, for example the YAML extension of VS Code through a comment on the first line of the file:

```bash
staticlm schema train > train.schema.json
```

```yaml
# yaml-language-server: $schema=train.schema.json
static_model_name_or_path: minishlab/potion-base-8M
```

The schema checks the types strictly. A value that the command converts, such as YAML's string `1e-3` for a float argument, is flagged by the editor and still accepted by the command; write `1.0e-3`. The other way round, an argument that takes a name or any string, such as `lr_scheduler_type` or `optim`, passes the schema with any string, and the command rejects a name it does not know. The schemas cover staticlm's arguments; a research entry point's own arguments are unknown keys to them.
