# Changelog

All notable changes to this project are recorded in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

The first version. It is a rewrite of a one-file research prototype as a library, built up in pull requests #1 to #12.

### Changed

- The project, the package and the commands are named `staticlm` (before: `rescan`). The run-record folder is `_staticlm/`, and `ReScanTrainer` / `ReScanTrainingArguments` are now `StaticLMTrainer` / `StaticLMTrainingArguments`. The decoder keeps its name (`ReScanConfig`, `ReScanDecoder`, `model_type = "rescan"`), so saved checkpoints load unchanged.

### Added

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
- Sphinx documentation site with an API reference, GitHub Pages and PyPI Trusted Publishing workflows (not yet switched on), this changelog and `CONTRIBUTING.md`.
- CI tests Python 3.12 to 3.15 and runs lint and the docs build as separate jobs; the package metadata lists those Python versions. A pull request template.

### Fixed

- Evaluation with a single window returns a zero-width interval instead of failing (#8).
