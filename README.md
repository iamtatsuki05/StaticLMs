<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/logo/lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/logo/lockup-light.svg">
    <img alt="StaticLM" src="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/readme/pypi-logo.png" width="360">
  </picture>
</p>

<p align="center">Lightweight language models built on static embeddings.</p>

<p align="center">
  <a href="https://github.com/iamtatsuki05/staticlm/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/iamtatsuki05/staticlm/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://iamtatsuki05.github.io/staticlm/"><img alt="Documentation" src="https://img.shields.io/website?url=https%3A%2F%2Fiamtatsuki05.github.io%2Fstaticlm%2F&label=docs"></a>
  <a href="https://github.com/iamtatsuki05/staticlm/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/github/license/iamtatsuki05/staticlm"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue">
</p>

<p align="center">English / <a href="https://github.com/iamtatsuki05/staticlm/blob/main/README_JA.md">日本語</a></p>

- Documentation: <https://iamtatsuki05.github.io/staticlm/> (guides and the API reference; the guides in Japanese at <https://iamtatsuki05.github.io/staticlm/ja/>)
- Repository: <https://github.com/iamtatsuki05/staticlm>
- Issues: <https://github.com/iamtatsuki05/staticlm/issues>
- Changelog: [CHANGELOG.md](https://github.com/iamtatsuki05/staticlm/blob/main/CHANGELOG.md)

StaticLM is a library for small text generation models built on static (model2vec) embeddings, with the goal of language models light enough to run fast on a CPU. Its main model is a causal language model:

- **Language model** (`StaticLMForCausalLM`, `model_type: static_lm`): an ordinary causal language model over long blocks of text, whose Transformer is any Hugging Face model (GPT-2 by default) fed through `inputs_embeds`. Its input embedding is either learned (the baseline) or the fixed static table, alone or with a small learned table (experiment C of the preliminary study).
- **Masked language model** (`StaticLMForMaskedLM`, `model_type: static_lm` trained with `mlm: true`): the same input embedding in front of a bidirectional Transformer such as BERT or ModernBERT. Its trained body is a sentence encoder for sentence-transformers, and `StaticLMForSequenceClassification` fine-tunes it on a classification or regression task such as those of GLUE.

The research models of the preliminary study, the ReScan decoder (a sentence decoded from the sum of its static token embeddings) and a two-stage language model, are not part of the package. They live in [research/](https://github.com/iamtatsuki05/staticlm/tree/main/research) with their own entry points and configs.

Each model is a Hugging Face `PreTrainedModel`: it saves and loads with `save_pretrained` / `from_pretrained`, works with `AutoModelForCausalLM` or, for the masked language model, `AutoModelForMaskedLM` (the body of either also with `AutoModel`), and trains with `transformers.Trainer`. Every run is described by one config file in YAML, JSON or TOML.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/diagrams/overview-dark.svg">
    <img alt="A token, &quot;cat&quot;, is looked up as one row of the frozen static table (static_table). The row becomes the input embedding, passes through the trained Transformer (text_model), and the output layer (lm_head) scores every token against the table to choose the next token, &quot;sat&quot;. Shown with input_embedding and output_embedding set to static." src="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/diagrams/overview-light.svg" width="830">
  </picture>
</p>

## Install

```bash
pip install git+https://github.com/iamtatsuki05/staticlm.git
pip install 'staticlm[tracking] @ git+https://github.com/iamtatsuki05/staticlm.git'   # with W&B and TensorBoard
pip install 'staticlm[distributed] @ git+https://github.com/iamtatsuki05/staticlm.git'   # with DeepSpeed (Linux + CUDA)
pip install 'staticlm[model2vec] @ git+https://github.com/iamtatsuki05/staticlm.git'   # with model2vec, for to_static_model
pip install 'staticlm[packing] @ git+https://github.com/iamtatsuki05/staticlm.git'   # with trl, for packing
pip install 'staticlm[onnx] @ git+https://github.com/iamtatsuki05/staticlm.git'      # with ONNX Runtime, for StaticLMGenerator(backend='onnx')
pip install 'staticlm[serve] @ git+https://github.com/iamtatsuki05/staticlm.git'     # with FastAPI and Uvicorn, for staticlm serve
```

For development:

```bash
git clone https://github.com/iamtatsuki05/staticlm.git
cd staticlm
uv sync
```

Python 3.12 or later is required.

## Quick start

Run these from the root of a cloned repository. The `examples/config/` files are not part of the wheel.

```bash
staticlm train examples/config/train/lm_static.yaml                    # tokenize WikiText-103, train; saves outputs/lm_static
staticlm eval examples/config/eval/lm.yaml --model_name_or_path outputs/lm_static \
    --output_file outputs/lm_static/eval.json                          # dev cross-entropy
```

As in transformers' `run_clm.py`, the commands read the text with `datasets` (`dataset_name`, or `train_file` and `validation_file`), tokenize it with the static model's tokenizer and cut it into blocks of `block_size` tokens. The tokenized blocks are cached in `HF_DATASETS_CACHE` (by default `~/.cache/huggingface/datasets`); see [Training and evaluation](https://iamtatsuki05.github.io/staticlm/en/guides/training.html#data). `staticlm tokenize` stores the blocks of a file once, at 2 bytes per token, for `train_blocks` and `validation_blocks` to read in place of the text ([token block directories](https://iamtatsuki05.github.io/staticlm/en/guides/training.html#token-block-directories)). The other configs read the same data:

```bash
staticlm train examples/config/train/lm_baseline.yaml                  # learned input embedding; outputs/lm_baseline
staticlm train examples/config/train/lm_static_tied.yaml               # static table fixed at the input and the output
staticlm train examples/config/train/lm_output_static_2m.yaml          # output scored against the 64-wide potion-base-2M rows
staticlm eval examples/config/eval/lm_generation.yaml                  # generated text scored by an 8-layer language model
staticlm eval examples/config/eval/lm.yaml                             # dev cross-entropy of outputs/lm_baseline
staticlm train examples/config/train/lm_baseline_fineweb.yaml          # one epoch of one FineWeb file (about 706M tokens)
staticlm train examples/config/train/lm_baseline_fineweb_packed.yaml   # the same, each document packed whole (needs trl)
staticlm eval examples/config/eval/lm_fineweb.yaml                     # dev cross-entropy on a held-out FineWeb file
```

Command-line flags override the values in the file, for both commands. Fields of the model config go through `--config_overrides`, and those of a language model's Transformer through `--text_config_overrides` (for example `n_layer=4`):

```bash
staticlm train examples/config/train/lm_static.yaml --text_config_overrides n_layer=4 --lr_scheduler_type cosine \
    --lr_scheduler_kwargs '{}' --output_dir outputs/l4_cosine
staticlm eval examples/config/eval/lm.yaml --model_name_or_path outputs/l4_cosine \
    --output_file outputs/l4_cosine/eval.json
```

If you installed with `pip` only, write your own config files (YAML, JSON or TOML; see [Configuration](https://iamtatsuki05.github.io/staticlm/en/guides/configuration.html)) and pass their paths. `staticlm train` and `staticlm eval` each take one; start from copies of the files in [examples/config/](https://github.com/iamtatsuki05/staticlm/tree/main/examples/config). For training, copy [examples/config/train/lm_static.yaml](https://github.com/iamtatsuki05/staticlm/blob/main/examples/config/train/lm_static.yaml) and replace `dataset_name` and `dataset_config_name` with your own dataset, or with `train_file` (and `validation_file`) for text files (`.txt`, `.csv`, `.json`, `.parquet`). Replace `config_name: examples/config/model/lm_static.json` with a copy of that file. Set `static_model_name_or_path` if your table comes from a model2vec model other than `minishlab/potion-base-8M`:

```bash
staticlm train path/to/train.yaml
```

`staticlm train --help` and `staticlm eval --help` list every argument by group, and `staticlm schema train` prints the JSON Schema of a training config file, with which an editor completes and checks the file (see [Configuration](https://iamtatsuki05.github.io/staticlm/en/guides/configuration.html#config-file-schema-staticlm-schema)).

`staticlm serve outputs/lm_static` serves a trained causal language model over an OpenAI-compatible completions API on `127.0.0.1:8000`, with `pip install 'staticlm[serve]'` (see [Serving over HTTP](https://iamtatsuki05.github.io/staticlm/en/guides/serving.html)).

Or skip the config files and use the Python API below.

## Python API

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

import staticlm  # registers the models with the Auto classes

tokenizer = AutoTokenizer.from_pretrained('minishlab/potion-base-8M')
model = AutoModelForCausalLM.from_pretrained('outputs/lm_baseline').eval()
# Without add_special_tokens=False the prompt would end in [SEP], which starts a new document.
ids = tokenizer('the cat sat on', add_special_tokens=False, return_tensors='pt').input_ids

out = model(ids, labels=ids)  # out.loss; out.logits[:, t] predicts ids[:, t + 1]
# transformers' generate; top_k=0 samples from the full softmax instead of the 50 most likely tokens
generated = model.generate(ids, max_new_tokens=20, do_sample=True, temperature=0.7, top_k=0)
print(tokenizer.decode(generated[0]))
```

To build a new model, start from a model2vec model with `from_model2vec`: its embedding matrix becomes the static table, which sets `vocab_size` and `embedding_size`. The other keywords are `StaticLMConfig` fields. Without `text_config` the Transformer is GPT-2 with `GPT2Config`'s defaults (12 layers of width 768, dropout 0.1), less its token table; `text_config` takes any transformers model that accepts `inputs_embeds`, as a dict that names its `model_type` and states every dropout rate whose default is not 0. A bidirectional Transformer, such as BERT without `is_decoder: True`, sees the tokens it is scored on and does not make a causal language model:

```python
from transformers import AutoTokenizer

from staticlm import StaticLMForCausalLM

name = 'minishlab/potion-base-8M'
model = StaticLMForCausalLM.from_model2vec(name, input_embedding='static')
model.save_pretrained('my_model')  # the static table is saved with the weights
AutoTokenizer.from_pretrained(name).save_pretrained('my_model')
```

A bidirectional Transformer makes a masked language model, whose trained body is a sentence encoder ([Training and evaluation](https://iamtatsuki05.github.io/staticlm/en/guides/training.html#use-as-a-sentence-encoder)):

```python
from staticlm import StaticLMForMaskedLM

bert = {
    'model_type': 'bert',
    'hidden_size': 256,
    'num_hidden_layers': 1,
    'num_attention_heads': 4,
    'intermediate_size': 1024,
    'vocab_size': 1,  # staticlm removes BERT's token table
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
}
model = StaticLMForMaskedLM.from_model2vec(name, input_embedding='static', text_config=bert).eval()
inputs = tokenizer('the cat sat on the [MASK] .', return_tensors='pt')  # token_type_ids included
logits = model(**inputs).logits  # (1, T, V); logits[:, t] scores token t itself
```

`model.to_static_model(tokenizer)` exports, for each token, the vector it contributes to the Transformer's input as a row of a model2vec `StaticModel`, which model2vec and sentence-transformers load ([Training and evaluation](https://iamtatsuki05.github.io/staticlm/en/guides/training.html#export-the-token-rows-to-model2vec)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="StaticLM in the middle. It loads its static table from model2vec (load_static_table) and can export the token rows back as a model2vec model (to_static_model). sentence-transformers loads the body of a masked language model (StaticLMModel) as a sentence encoder. Everything builds on Transformers: PreTrainedModel, AutoModel, Trainer, and the GPT-2 and BERT bodies." src="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>

## Generate on a CPU

A causal language model with the RWKV-7 body (`mixer_body`) keeps a state of fixed size, so each new token costs the same at every position. With `pip install 'staticlm[onnx] @ git+https://github.com/iamtatsuki05/staticlm.git'`, it generates on a CPU through ONNX Runtime:

```python
from staticlm import StaticLMTextGenerator, export_onnx_model

export_onnx_model('path/to/model')  # writes path/to/model/onnx/: four graphs over one weights.bin
generator = StaticLMTextGenerator.from_pretrained(
    'path/to/model', backend='onnx', model_kwargs={'num_threads': 1}, add_start_token=True
)
print(generator('the history of', max_new_tokens=32)[0])
```

The backend reads a prompt by chunks of 64 and 16 tokens, then generates one token per call from the carried state. In float32, the default, it picks the greedy tokens of the PyTorch backend (`backend='torch'`). `add_start_token=True` puts the start token (`[CLS]` for the potion tokenizers) before the prompt, as training put it before every text; a model whose config records no `text_start_token_id`, such as one trained by the repository's research trainer, is refused without it.

`export_dynamic_quantized_onnx_model('path/to/model', layers='output')` writes the same graphs with the output layer in int8, which `model_kwargs={'quantize': 'output'}` runs; it is never chosen for you. Where the two highest scores are close it may pick another token than PyTorch. On two trained models, 128 wide with 2 layers and 384 wide with 6 layers, trained on 1.41B tokens, it raised the held-out loss by 0.0019 and 0.0013 nats per token (`staticlm eval --backend onnx` over 32 blocks of 2,048 tokens of a held-out FineWeb file, one run each); the float32 graphs gave the loss of PyTorch to within 4e-7 nats per token. To time float32 and int8 on your machine, run `library_parity.py` below with and without `--quantize output`.

[examples/generate_rwkv7_cpu.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/generate_rwkv7_cpu.py) does the same from the command line and compares with PyTorch; [research/tools/library_parity.py](https://github.com/iamtatsuki05/staticlm/blob/main/research/tools/library_parity.py) compares the tokens and the time per token with the repository's research tool (`research/tools/cpu_speed.py`). [Fast generation on a CPU](https://iamtatsuki05.github.io/staticlm/en/guides/generation.html#the-rwkv-7-body) describes the files.

## Examples

[examples/](https://github.com/iamtatsuki05/staticlm/tree/main/examples) holds short scripts that run on a CPU. Each declares its dependencies in its header, so `uv run examples/<script>.py` installs them; the defaults read public models and datasets:

- [train_causal_lm.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/train_causal_lm.py): build a causal language model from a model2vec model, train it with `StaticLMTrainer`, save it and generate.
- [train_masked_lm.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/train_masked_lm.py): train a masked language model and save its body as a sentence-transformers model.
- [evaluate_embeddings.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/evaluate_embeddings.py): score a sentence-transformers model on STS-B with sentence-transformers' `EmbeddingSimilarityEvaluator`.
- [export_model2vec.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/export_model2vec.py): export a model's token rows to model2vec with `to_static_model`.
- [generate_onnx.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/generate_onnx.py): export a causal language model to ONNX and generate with `StaticLMGenerator` on `torch` and `onnx`.
- [generate_rwkv7_cpu.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/generate_rwkv7_cpu.py): export a model with the RWKV-7 body to ONNX and generate text from text on a CPU, in float32 or with the int8 output layer.

## Choices

`model_type` and the model fields below it are set in the model config JSON (`examples/config/model/*.json`) or with `config_overrides`; the last row is a training argument.

| Setting | Values |
|---|---|
| `model_type` | `static_lm` (language model; trained with `mlm: true`, the masked language model) |
| `input_embedding` (`static_lm`) | `learned`, `static`, `static_small`, `static_unit`, `small_only`, `static_init` |
| `output_embedding` (`static_lm`) | `learned`, `static`, `static_small`, `static_init`, `small_only` |
| `lr_scheduler_type` | `warmup_stable_decay` (the default; without `lr_scheduler_kwargs` it decays linearly over the last 30% of the steps) or any other transformers schedule. A run that names no schedule trains with WSD, not the Trainer's `linear`; set `lr_scheduler_type: linear` for that |

## Documentation

- [Architecture](https://iamtatsuki05.github.io/staticlm/en/conceptual/architecture.html): data shapes, the language model and the masked language model, registries
- [StaticLM, model2vec and sentence-transformers](https://iamtatsuki05.github.io/staticlm/en/conceptual/positioning.html): what each computes from the static table, and moving a model between them
- [Configuration](https://iamtatsuki05.github.io/staticlm/en/guides/configuration.html): how config files and flags combine, where each argument is described, the config file schema
- [Training and evaluation](https://iamtatsuki05.github.io/staticlm/en/guides/training.html): Trainer, schedules, optimizer, logged metrics, result schema
- [Fast generation on a CPU](https://iamtatsuki05.github.io/staticlm/en/guides/generation.html): `StaticLMGenerator`, the ONNX backend, int8 quantization, thread count
- [Serving over HTTP](https://iamtatsuki05.github.io/staticlm/en/guides/serving.html): `staticlm serve`, the OpenAI-compatible completions API, concurrent requests
- [Experiment tracking](https://iamtatsuki05.github.io/staticlm/en/guides/tracking.html): W&B and TensorBoard, run names, offline mode
- [Distributed training](https://iamtatsuki05.github.io/staticlm/en/guides/distributed.html): more GPUs at a fixed global batch, DDP, DeepSpeed ZeRO, torch.compile
- [Extending](https://iamtatsuki05.github.io/staticlm/en/guides/extending.html): another Transformer, an input or output embedding or a head
- [API reference](https://iamtatsuki05.github.io/staticlm/en/api/models.html): the models, the trainer, the generator, evaluation and the static tables

The guides in Japanese are on the [Japanese site](https://iamtatsuki05.github.io/staticlm/ja/). The research models, the reproduction of the preliminary experiment and AutoTP are documented in [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md).

## Development

```bash
uv run tox                  # ruff check, ruff format --check, mypy, mypy on research/ (lint-research), pytest -n auto, docs build
sh scripts/build_docs.sh    # docs only, into docs/_build/html
```

See [CONTRIBUTING.md](https://github.com/iamtatsuki05/staticlm/blob/main/CONTRIBUTING.md) for the workflow, the docs site and releases.

## Layout

```
examples/  scripts that train, evaluate, export and generate; config/ holds the model/ JSON files, the train/ and
           eval/ YAML files and the train/ds_config/ DeepSpeed JSON files
scripts/   build_docs.sh
src/staticlm/
  models/            the language model (static_lm/), input and output embeddings
  static_table.py    the static table
  data.py            text to blocks of tokens (datasets, group_texts), as transformers' run_clm.py, packed rows,
                     and token block directories
  data_collator.py   the collators of packed rows
  trainer.py         Trainer subclass
  optimization.py    Muon optimizer
  evaluation.py      metrics
  cli/               arguments, distributed checks, tokenize() (staticlm tokenize), train() (staticlm train),
                     evaluate() (staticlm eval), the completions server (staticlm serve)
tests/     mirrors src/staticlm/; the tests of training runs share the fixtures of tests/cli/
docs/      documentation: docs/en/ English, docs/ja/ Japanese
research/  not part of the package: the research models (staticlm_research/), their configs and tests, and the parity
           check (tools/) against the preliminary prototype, which is kept at the tag archive/prelim-2026-12-04
```

## Citation

The paper on StaticLM is not published yet. Until it is, cite the software with the entry below. It is a placeholder and will be replaced by the paper's entry.

```bibtex
@misc{staticlm2026,
  title  = {{StaticLM}},
  author = {{The StaticLM authors}},
  year   = {2026},
  note   = {Software. The accompanying paper is not published yet.},
  url    = {https://github.com/iamtatsuki05/staticlm}
}
```

## License

MIT
