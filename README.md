<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/StaticLMs/main/docs/_static/brand/logo/lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamtatsuki05/StaticLMs/main/docs/_static/brand/logo/lockup-light.svg">
    <img alt="StaticLMs" src="https://raw.githubusercontent.com/iamtatsuki05/StaticLMs/main/docs/_static/brand/readme/pypi-logo.png" width="360">
  </picture>
</p>

<p align="center">Lightweight language models built on static embeddings.</p>

<p align="center">
  <a href="https://github.com/iamtatsuki05/StaticLMs/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/iamtatsuki05/StaticLMs/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://iamtatsuki05.github.io/StaticLMs/"><img alt="Documentation" src="https://img.shields.io/website?url=https%3A%2F%2Fiamtatsuki05.github.io%2FStaticLMs%2F&label=docs"></a>
  <a href="https://github.com/iamtatsuki05/StaticLMs/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/github/license/iamtatsuki05/StaticLMs"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue">
</p>

<p align="center">English / <a href="https://github.com/iamtatsuki05/StaticLMs/blob/main/README_JA.md">日本語</a></p>

- Documentation: <https://iamtatsuki05.github.io/StaticLMs/> (guides and API reference; Japanese guides at <https://iamtatsuki05.github.io/StaticLMs/ja/>)
- Repository: <https://github.com/iamtatsuki05/StaticLMs>
- Issues: <https://github.com/iamtatsuki05/StaticLMs/issues>
- Changelog: [CHANGELOG.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/CHANGELOG.md)

StaticLMs builds small text generation models on static (model2vec) embeddings, aiming for language models light enough for fast CPU generation. It provides two main model classes:

- **Causal language model** (`StaticLMForCausalLM`, `model_type: static_lm`): a standard causal language model trained on contiguous blocks of tokens. Any Hugging Face Transformer that accepts `inputs_embeds` can serve as its backbone (GPT-2 by default). For the input embedding, you can choose a standard learned table (the baseline), a frozen static table on its own, or a frozen static table concatenated with a small learned table.
- **Masked language model** (`StaticLMForMaskedLM`, `model_type: static_lm` trained with `mlm: true`): pairs the same input embedding modes with a bidirectional Transformer such as BERT or ModernBERT. Its trained body works as a sentence encoder in sentence-transformers, and `StaticLMForSequenceClassification` fine-tunes it on classification or regression tasks such as GLUE.

Two experimental architectures from the preliminary study live outside the package in [research/](https://github.com/iamtatsuki05/StaticLMs/tree/main/research), with their own entry points and configs: the ReScan decoder, which reconstructs a sentence from the sum of its static token embeddings, and a two-stage language model.

Every model subclasses Hugging Face `PreTrainedModel`: it saves and loads with `save_pretrained` and `from_pretrained`, registers with the matching `AutoModelForCausalLM`, `AutoModelForMaskedLM`, or `AutoModelForSequenceClassification` class (plus `AutoModel` for the headless body), and trains with `transformers.Trainer`. A single YAML, JSON, or TOML config file defines an entire run.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/StaticLMs/main/docs/_static/brand/diagrams/overview-dark.svg">
    <img alt="Lookup of the token &quot;cat&quot; as one row in the frozen static table (static_table). That row becomes the input embedding for the trainable Transformer (text_model), and the output layer (lm_head) computes inner products against the table to score the vocabulary and choose the next token, &quot;sat&quot;. Shown with input_embedding and output_embedding set to static." src="https://raw.githubusercontent.com/iamtatsuki05/StaticLMs/main/docs/_static/brand/diagrams/overview-light.svg" width="830">
  </picture>
</p>

## Install

```bash
pip install git+https://github.com/iamtatsuki05/StaticLMs.git
pip install 'staticlms[tracking] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # with W&B and TensorBoard
pip install 'staticlms[distributed] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # with DeepSpeed (Linux + CUDA)
pip install 'staticlms[model2vec] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # with model2vec, for to_static_model
pip install 'staticlms[packing] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # with trl, for packing
pip install 'staticlms[onnx] @ git+https://github.com/iamtatsuki05/StaticLMs.git'      # with ONNX Runtime, for StaticLMGenerator(backend='onnx')
pip install 'staticlms[serve] @ git+https://github.com/iamtatsuki05/StaticLMs.git'     # with FastAPI and Uvicorn, for staticlms serve
```

To set up a local development environment:

```bash
git clone https://github.com/iamtatsuki05/StaticLMs.git
cd StaticLMs
uv sync
```

StaticLMs requires Python 3.12 or later.

## Quick start

Run the commands below from the root of a cloned repository (`examples/config/` is not included in the wheel package):

```bash
staticlms train examples/config/train/lm_static.yaml                    # tokenize WikiText-103, train; saves outputs/lm_static
staticlms eval examples/config/eval/lm.yaml --model_name_or_path outputs/lm_static \
    --output_file outputs/lm_static/eval.json                          # dev cross-entropy
```

Like `run_clm.py` in `transformers`, both commands load text with `datasets` (`dataset_name`, or `train_file` and `validation_file`), tokenize it with the static model's tokenizer, and split it into `block_size`-token blocks. `datasets` caches tokenized blocks in `HF_DATASETS_CACHE` (`~/.cache/huggingface/datasets` by default); see [Training and evaluation](https://iamtatsuki05.github.io/StaticLMs/en/guides/training.html#data). To tokenize a file once at 2 bytes per token, run `staticlms tokenize` and pass the output directory to `train_blocks` and `validation_blocks` instead of raw text ([token block directories](https://iamtatsuki05.github.io/StaticLMs/en/guides/training.html#token-block-directories)). Other shipped configs follow the same workflow:

```bash
staticlms train examples/config/train/lm_baseline.yaml                  # learned input embedding; outputs/lm_baseline
staticlms train examples/config/train/lm_static_tied.yaml               # static table fixed at the input and the output
staticlms train examples/config/train/lm_output_static_2m.yaml          # output scored against the 64-wide potion-base-2M rows
staticlms eval examples/config/eval/lm_generation.yaml                  # generated text scored by an 8-layer language model
staticlms eval examples/config/eval/lm.yaml                             # dev cross-entropy of outputs/lm_baseline
staticlms train examples/config/train/lm_baseline_fineweb.yaml          # one epoch of one FineWeb file (about 706M tokens)
staticlms train examples/config/train/lm_baseline_fineweb_packed.yaml   # the same, each document packed whole (needs trl)
staticlms eval examples/config/eval/lm_fineweb.yaml                     # dev cross-entropy on a held-out FineWeb file
```

Command-line flags override config file values in both `staticlms train` and `staticlms eval`. Pass `--config_overrides` to modify `StaticLMConfig` fields and `--text_config_overrides` to modify Transformer fields (such as `n_layer=4`):

```bash
staticlms train examples/config/train/lm_static.yaml --text_config_overrides n_layer=4 --lr_scheduler_type cosine \
    --lr_scheduler_kwargs '{}' --output_dir outputs/l4_cosine
staticlms eval examples/config/eval/lm.yaml --model_name_or_path outputs/l4_cosine \
    --output_file outputs/l4_cosine/eval.json
```

If you installed StaticLMs with `pip` without cloning the repository, pass your own YAML, JSON, or TOML config file to `staticlms train` or `staticlms eval` (see [Configuration](https://iamtatsuki05.github.io/StaticLMs/en/guides/configuration.html)). Start from copies of the templates in [examples/config/](https://github.com/iamtatsuki05/StaticLMs/tree/main/examples/config). For training, copy [examples/config/train/lm_static.yaml](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/config/train/lm_static.yaml), point `config_name` to a local copy of `examples/config/model/lm_static.json`, replace `dataset_name` and `dataset_config_name` with your dataset (or set `train_file` and `validation_file` for `.txt`, `.csv`, `.json`, or `.parquet` files), and set `static_model_name_or_path` if you want a model2vec table other than `minishlab/potion-base-8M`:

```bash
staticlms train path/to/train.yaml
```

Run `staticlms train --help` or `staticlms eval --help` to list all arguments by group. `staticlms schema train` prints the JSON Schema of a training config file for editor completion and validation (see [Configuration](https://iamtatsuki05.github.io/StaticLMs/en/guides/configuration.html#config-file-schema-staticlms-schema)).

With `pip install 'staticlms[serve]'`, `staticlms serve outputs/lm_static` exposes a trained causal language model over an OpenAI-compatible completions API on `127.0.0.1:8000` (see [Serving over HTTP](https://iamtatsuki05.github.io/StaticLMs/en/guides/serving.html)).

You can also use the Python API without config files.

## Python API

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

import staticlms  # registers the models with the Auto classes

tokenizer = AutoTokenizer.from_pretrained('minishlab/potion-base-8M')
model = AutoModelForCausalLM.from_pretrained('outputs/lm_baseline').eval()
# Without add_special_tokens=False the prompt would end in [SEP], which marks the end of a document.
ids = tokenizer('the cat sat on', add_special_tokens=False, return_tensors='pt').input_ids

out = model(ids, labels=ids)  # out.loss; out.logits[:, t] predicts ids[:, t + 1]
# transformers' generate; top_k=0 samples from the full softmax instead of the 50 most likely tokens
generated = model.generate(ids, max_new_tokens=20, do_sample=True, temperature=0.7, top_k=0)
print(tokenizer.decode(generated[0]))
```

Call `from_model2vec` to initialize a new model from a model2vec checkpoint: its embedding matrix becomes the static table and sets `vocab_size` and `embedding_size`, while remaining keyword arguments configure `StaticLMConfig`. Omitting `text_config` builds a GPT-2 Transformer with `GPT2Config` defaults (12 layers of width 768, dropout 0.1) minus GPT-2's own token embedding table. To choose another Transformer, pass `text_config` as a dict naming any `transformers` `model_type` that accepts `inputs_embeds`, and list every dropout rate whose default is non-zero. Do not pass a bidirectional Transformer (such as BERT without `is_decoder: True`) to `StaticLMForCausalLM`: because each position attends in both directions, it can read the target tokens it is meant to predict and cannot serve as a causal language model:

```python
from transformers import AutoTokenizer

from staticlms import StaticLMForCausalLM

name = 'minishlab/potion-base-8M'
model = StaticLMForCausalLM.from_model2vec(name, input_embedding='static')
model.save_pretrained('my_model')  # saves the static table alongside the weights
AutoTokenizer.from_pretrained(name).save_pretrained('my_model')
```

Use `StaticLMForMaskedLM` when pairing static embeddings with a bidirectional Transformer; after training, its body serves as a sentence encoder ([Training and evaluation](https://iamtatsuki05.github.io/StaticLMs/en/guides/training.html#use-as-a-sentence-encoder)):

```python
from staticlms import StaticLMForMaskedLM

bert = {
    'model_type': 'bert',
    'hidden_size': 256,
    'num_hidden_layers': 1,
    'num_attention_heads': 4,
    'intermediate_size': 1024,
    'vocab_size': 1,  # staticlms removes BERT's token table
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
}
model = StaticLMForMaskedLM.from_model2vec(name, input_embedding='static', text_config=bert).eval()
inputs = tokenizer('the cat sat on the [MASK] .', return_tensors='pt')  # token_type_ids included
logits = model(**inputs).logits  # (1, T, V); logits[:, t] scores token t itself
```

Calling `model.to_static_model(tokenizer)` exports each token's input vector for the Transformer as a row of a model2vec `StaticModel`, ready to load in model2vec or sentence-transformers ([Training and evaluation](https://iamtatsuki05.github.io/StaticLMs/en/guides/training.html#export-the-token-rows-to-model2vec)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/StaticLMs/main/docs/_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="StaticLMs between model2vec, sentence-transformers, and Transformers. StaticLMs loads its static table from model2vec (load_static_table) and exports token vectors back as a model2vec model (to_static_model). sentence-transformers loads the trained body of a masked language model (StaticLMModel) as a sentence encoder, and Hugging Face Transformers provides PreTrainedModel, AutoModel, Trainer, and the GPT-2 and BERT bodies." src="https://raw.githubusercontent.com/iamtatsuki05/StaticLMs/main/docs/_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>

## Generate on a CPU

A causal language model with the RWKV-7 body (`mixer_body`) maintains a fixed-size state, so generating each new token costs the same regardless of sequence length. Install the `onnx` extra (`pip install 'staticlms[onnx] @ git+https://github.com/iamtatsuki05/StaticLMs.git'`) to run CPU generation through ONNX Runtime:

```python
from staticlms import StaticLMTextGenerator, export_onnx_model

export_onnx_model('path/to/model')  # writes four ONNX graphs sharing one weights.bin to path/to/model/onnx/
generator = StaticLMTextGenerator.from_pretrained(
    'path/to/model', backend='onnx', model_kwargs={'num_threads': 1}, add_start_token=True
)
print(generator('the history of', max_new_tokens=32)[0])
```

The ONNX backend processes a prompt in 64- and 16-token chunks, then decodes one token per step from the recurrent state. In default float32 precision, greedy decoding matches the PyTorch backend (`backend='torch'`). Passing `add_start_token=True` prepends the start token (`[CLS]` for potion tokenizers) placed before each text during training; if a model's config omits `text_start_token_id` (such as checkpoints from the repository's research trainer), you must specify `add_start_token` or initialization raises an error.

Calling `export_dynamic_quantized_onnx_model('path/to/model', layers='output')` exports the same graphs with an int8 output layer. Pass `model_kwargs={'quantize': 'output'}` to load them; StaticLMs does not select quantized graphs by default. When the top two token scores are close, int8 quantization may choose a different token than PyTorch. Across two models trained on 1.41B tokens (2 layers of width 128, and 6 layers of width 384), int8 output quantization raised held-out cross-entropy by 0.0019 and 0.0013 nats per token (`staticlms eval --backend onnx` over 32 blocks of 2,048 tokens from a held-out FineWeb file, one run each), while the float32 ONNX graphs matched PyTorch within 4e-7 nats per token. To benchmark float32 and int8 latency on your hardware, run `library_parity.py` with and without `--quantize output`.

[examples/generate_rwkv7_cpu.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/generate_rwkv7_cpu.py) runs CPU generation from the command line and compares output against PyTorch; [research/tools/library_parity.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/tools/library_parity.py) compares generated tokens and per-token latency against the research benchmark script (`research/tools/cpu_speed.py`). See [Fast generation on a CPU](https://iamtatsuki05.github.io/StaticLMs/en/guides/generation.html#the-rwkv-7-body) for details on the exported files.

## Examples

[examples/](https://github.com/iamtatsuki05/StaticLMs/tree/main/examples) contains short, self-contained scripts that run on a CPU. Each script declares its dependencies in an inline header, so `uv run examples/<script>.py` installs what it needs and runs on public models and datasets by default:

- [train_causal_lm.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/train_causal_lm.py): build a causal language model from a model2vec checkpoint, train it with `StaticLMTrainer`, save it, and generate text.
- [train_masked_lm.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/train_masked_lm.py): train a masked language model and save its body as a sentence-transformers encoder.
- [evaluate_embeddings.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/evaluate_embeddings.py): evaluate a sentence-transformers encoder on STS-B with `EmbeddingSimilarityEvaluator`.
- [export_model2vec.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/export_model2vec.py): export a model's input token vectors to model2vec format with `to_static_model`.
- [generate_onnx.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/generate_onnx.py): export a causal language model to ONNX and run `StaticLMGenerator` on both `torch` and `onnx`.
- [generate_rwkv7_cpu.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/generate_rwkv7_cpu.py): export an RWKV-7 model to ONNX and generate text on a CPU in float32 or with an int8 output layer.

## Key settings

Set `model_type`, `input_embedding`, and `output_embedding` in the model config JSON (`examples/config/model/*.json`) or via `--config_overrides`; `lr_scheduler_type` is a training argument.

| Setting | Values |
|---|---|
| `model_type` | `static_lm` (causal language model by default, or masked language model when trained with `mlm: true`) |
| `input_embedding` (`static_lm`) | `learned`, `learned_proj`, `static`, `static_direct`, `static_small`, `static_unit`, `small_only`, `static_init` |
| `input_proj_init` | `random` (default) or `identity` for square projections in `static` and `learned_proj` |
| `output_embedding` (`static_lm`) | `learned`, `static`, `static_small`, `static_init`, `small_only`, `tied` |
| `lr_scheduler_type` | `warmup_stable_decay` (default; uses a linear decay over the last 30% of steps when `lr_scheduler_kwargs` is omitted) or any other transformers scheduler. Runs that omit `lr_scheduler_type` use WSD; set `lr_scheduler_type: linear` to use the Trainer's linear schedule |

## Documentation

- [Architecture](https://iamtatsuki05.github.io/StaticLMs/en/conceptual/architecture.html): tensor shapes, causal and masked language models, and embedding registries
- [StaticLMs, model2vec and sentence-transformers](https://iamtatsuki05.github.io/StaticLMs/en/conceptual/positioning.html): how each library uses the static table and how to convert models between them
- [Configuration](https://iamtatsuki05.github.io/StaticLMs/en/guides/configuration.html): combining config files and CLI flags, argument reference locations, and JSON Schema
- [Training and evaluation](https://iamtatsuki05.github.io/StaticLMs/en/guides/training.html): Trainer behavior, schedules, optimizers (AdamW, Muon), logged metrics, and evaluation output schema
- [Fast generation on a CPU](https://iamtatsuki05.github.io/StaticLMs/en/guides/generation.html): `StaticLMGenerator`, ONNX backend, int8 quantization, and thread count
- [Serving over HTTP](https://iamtatsuki05.github.io/StaticLMs/en/guides/serving.html): `staticlms serve`, OpenAI-compatible completions API, and concurrent requests
- [Experiment tracking](https://iamtatsuki05.github.io/StaticLMs/en/guides/tracking.html): W&B and TensorBoard setup, run names, and offline mode
- [Distributed training](https://iamtatsuki05.github.io/StaticLMs/en/guides/distributed.html): multi-GPU training at a fixed global batch size, DDP, DeepSpeed ZeRO, and `torch.compile`
- [Extending](https://iamtatsuki05.github.io/StaticLMs/en/guides/extending.html): adding custom Transformer backbones, input/output embeddings, heads, or generation backends
- [API reference](https://iamtatsuki05.github.io/StaticLMs/en/api/models.html): models, trainer, generator, evaluation utilities, and static table helpers

Japanese guides are available on the [Japanese documentation site](https://iamtatsuki05.github.io/StaticLMs/ja/). Research architectures, preliminary experiment reproduction, and DeepSpeed AutoTP benchmarks are documented in [research/README.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README.md).

## Development

```bash
uv run tox                  # ruff check, ruff format --check, mypy, mypy on research/ (lint-research), pytest -n auto, docs build
sh scripts/build_docs.sh    # docs only, into docs/_build/html
```

See [CONTRIBUTING.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/CONTRIBUTING.md) for development checks, documentation publishing, and release steps.

## Layout

```
examples/  scripts for training, evaluation, export, and generation; config/ holds model/ JSON files, train/ and
           eval/ YAML files, and train/ds_config/ DeepSpeed JSON files
scripts/   build_docs.sh
src/staticlms/
  models/            causal and masked language models (static_lm/), RWKV-7 body (mixer_body/), input/output embeddings
  static_table.py    static table loading and normalization
  data.py            text-to-block tokenization (datasets, group_texts) matching transformers' run_clm.py,
                     packed rows, and token block directories
  data_collator.py   collators for packed rows
  trainer.py         Trainer subclass
  training_args.py   StaticLMTrainingArguments and distributed checks
  optimization.py    Muon optimizer
  evaluation.py      evaluation metrics
  cli/               argument parsing, tokenize() (staticlms tokenize), train() (staticlms train),
                     evaluate() (staticlms eval), and completions server (staticlms serve)
tests/     mirrors src/staticlms/; CLI training tests share fixtures in tests/cli/
docs/      documentation sources: docs/en/ (English) and docs/ja/ (Japanese)
research/  outside the package: research models (staticlms_research/), configs, tests, and parity checks (tools/)
           against the preliminary prototype archived at tag archive/prelim-2026-12-04
```

## Citation

The accompanying StaticLMs paper has not been published yet. Until then, cite the software with the provisional entry below; we will replace it once the paper appears.

```bibtex
@misc{staticlms2026,
  title  = {{StaticLMs}},
  author = {{The StaticLMs authors}},
  year   = {2026},
  note   = {Software. The accompanying paper is not published yet.},
  url    = {https://github.com/iamtatsuki05/StaticLMs}
}
```

## License

MIT
