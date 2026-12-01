# Changelog

All notable changes to this project are recorded in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

The first version. It is a rewrite of a one-file research prototype as a library, built up in pull requests #1 to #12.

### Changed

- The DeepSpeed example configs moved from `config/deepspeed/` to `config/train/ds_config/` as `ds_zero1.json`, `ds_zero2.json` and `ds_zero0_tp.json` (before: `zero1.json`, `zero2.json`, `autotp.json`). They set `fp16` and `bf16` to `"auto"` instead of `torch_autocast`, so DeepSpeed follows `training.bf16`; with `bf16: true` the whole model, the static table included, is cast to bfloat16.
- Training configs name the model in a required `model.architecture` field (`rescan` for the decoder); the shipped configs set it. `staticlm-eval` loads any registered model through `AutoModel` and picks the metrics by its class. The decoder shares its static-table and initialization code with the new model through the base class `StaticTableModel`. The parity references store the loss as `prelim_loss` and the model type in each config; the decoder's values are unchanged.
- The project, the package and the commands are named `staticlm` (before: `rescan`). The run-record folder is `_staticlm/`, and `ReScanTrainer` / `ReScanTrainingArguments` are now `StaticLMTrainer` / `StaticLMTrainingArguments`. The decoder keeps its name (`ReScanConfig`, `ReScanDecoder`, `model_type = "rescan"`), so saved checkpoints load unchanged.

### Added

- `data.train_windows: epoch` reads the non-overlapping training windows in a new random order each pass, so that epochs can be counted. `staticlm-prepare` takes `add_special_tokens`, which keeps the tokenizer's special tokens around every text. Both follow transformers' `run_clm.py`. `config/data/fineweb_potion8m.yaml` prepares one file of FineWeb.
- Logged at every logging interval: `batch_size`, `consumed_samples` and twelve `optimizer/*` values (L2, L1 and largest absolute entry of Adam's first and second moment estimates and of the weights), the values llm-jp Megatron-LM logs.
- `training.use_muon`: `torch.optim.Muon` for the weight matrices and the Trainer's optimizer for the other parameters, with `muon_learning_rate` and `muon_momentum`. Logs `muon_learning_rate` and `optimizer/muon_*`.
- `prelim/`: the preliminary prototype (`sd.py`, `flow.py` and its helper scripts), so that `scripts/tools/check_prelim_parity.py` runs from a clone. Before, the prototype was kept outside the repository.
- `StaticLM` options for reusing the static table: `input_embedding: static_init` trains a copy of the static rows (the same computation as `static` at the first step), and `output_embedding: static` scores against the fixed static rows through a learned map, which leaves 1,082,712 trained values for one layer of width 256. `config/train/lm_static_tied.yaml`.

- Package scaffold: config loading from JSON, YAML or TOML with dotted command-line overrides (`--training.max_steps=50`), and logging that only the command-line entry points configure (#1).
- `ReScanConfig` and `ReScanDecoder`, a Hugging Face `PretrainedConfig` / `PreTrainedModel` pair registered with `AutoConfig` and `AutoModel`. Backbones `transformer` (0 or more layers), `gru` and `lstm`; conditioning modes `raw`, `show_rows` and `residual`; static tables from a `.npy` file or a model2vec model; greedy `generate` (#2).
- `scripts/tools/check_prelim_parity.py` and a stored reference, which check that the decoder matches the prototype's logits within 1e-5 (#2).
- `staticlm-prepare`: tokenizes a corpus with a model2vec tokenizer and writes token files and the static table. Random-window and contiguous-window datasets (#3).
- `staticlm-train`: training with `transformers.Trainer`, a warmup-stable-decay default schedule and the prototype's `prelim_cosine` schedule (#5).
- `staticlm-eval`: cross-entropy, cross-entropy by position, greedy bag and bigram overlap, and bootstrap intervals from `scipy.stats.bootstrap`. Slurm scripts, README in English and Japanese, and the guides in `docs/` (#7).
- Run records in `<output_dir>/_staticlm/` (resolved config, run metadata, progress events), interval metrics (perplexity, parameter norm, step time, throughput, peak GPU memory) and log-spaced checkpoints (#9).
- W&B and TensorBoard through the Trainer's `report_to`, with a run-name rule, W&B settings in the config and the optional extra `tracking` (#10).
- Activation checkpointing for the Transformer backbone, and documentation of gradient accumulation and tokens per optimizer step (#11).
- `training.global_batch_size`, which keeps the global batch fixed as GPUs are added. DeepSpeed ZeRO and AutoTP tensor parallelism through `TrainingArguments.deepspeed`, the optional extra `distributed`, example DeepSpeed configs, a multi-GPU Slurm script and measurements (#12).
- `StaticLMConfig` and `StaticLM` (`model_type = "static_lm"`), a causal language model over long token windows with five input embeddings: `learned` (the baseline), and `static`, `static_unit`, `static_small`, `small_only`, which read the frozen static table, a small learned table, or both (experiment C of the preliminary study). `config/train/lm_baseline.yaml`, `config/train/lm_static.yaml` (WSD schedule) and `config/eval/lm.yaml`. `check_prelim_parity.py` also checks it against the prototype's `Direct` model (`--lm_output`).
- `SpanLMConfig` and `SpanLM` (`model_type = "span_lm"`), the two-stage language model of experiment A: a planner predicts the content (and order-weighted) vector of each span of `span_length` tokens from the spans before it, and a realizer emits the span from it. `plan: joint`, `detach`, `free` or `oracle` (with `plan_noise`), `planner_only`, `target: content` or `content_order`. `staticlm-eval` adds the plan metrics `cos_c`, `cos_o` and `first_tok_acc`. `config/train/lm_span.yaml`, and parity with the prototype's `Span` model in `check_prelim_parity.py`.
- `plan: flow` for `SpanLM` (experiment B): the realizer learns from the true span vector while a flow-matching head (`FlowHead`) learns to sample it from the planner's context; `SpanLM.generate` samples and decodes, `SpanLM.decode_spans` decodes given vectors, `flow_unconditional` drops the context. `StaticLM.sample` samples with a temperature. `staticlm-eval` scores generated text under a separate language model with a `generation` section (NLL, distinct-token ratio, match with the reference, and for flow the cosines of the sampled vectors). `config/train/lm_flow.yaml`, `config/eval/lm_generation.yaml`, and parity with the prototype's `flow.py` in `check_prelim_parity.py`.
- Sphinx documentation site with an API reference, GitHub Pages and PyPI Trusted Publishing workflows (not yet switched on), this changelog and `CONTRIBUTING.md`.
- CI tests Python 3.12 to 3.15 and runs lint and the docs build as separate jobs; the package metadata lists those Python versions. A pull request template.

### Fixed

- A model loaded with `from_pretrained` (or `AutoModel.from_pretrained`) kept its static table frozen only in name: transformers' loader rebuilt it with `requires_grad=True`, so fine-tuning a saved model would have updated the table. `StaticTableModel.from_pretrained` freezes it again for every model.
- Evaluation with a single window returns a zero-width interval instead of failing (#8).
