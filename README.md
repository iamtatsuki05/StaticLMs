<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/logo/lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/logo/lockup-light.svg">
    <img alt="staticlm" src="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/readme/pypi-logo.png" width="360">
  </picture>
</p>

<p align="center">Lightweight language models built on static embeddings.</p>

<p align="center">
  <a href="https://github.com/iamtatsuki05/staticlm/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/iamtatsuki05/staticlm/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/iamtatsuki05/staticlm/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/github/license/iamtatsuki05/staticlm"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue">
</p>

<p align="center">English / <a href="https://github.com/iamtatsuki05/staticlm/blob/main/README_JA.md">日本語</a></p>

- Documentation: <https://iamtatsuki05.github.io/staticlm/> (guides and API reference)
- Repository: <https://github.com/iamtatsuki05/staticlm>
- Issues: <https://github.com/iamtatsuki05/staticlm/issues>
- Changelog: [CHANGELOG.md](https://github.com/iamtatsuki05/staticlm/blob/main/CHANGELOG.md)

staticlm is a library for small text generation models built on static (model2vec) embeddings, with the goal of language models light enough to run fast on a CPU. Its main model is a causal language model:

- **Language model** (`StaticLMForCausalLM`, `model_type: static_lm`): an ordinary causal language model over long blocks of text, whose Transformer is any Hugging Face model (GPT-2 by default) fed through `inputs_embeds`. Its input embedding is either learned (the baseline) or the fixed static table, alone or with a small learned table (experiment C of the preliminary study).
- **Masked language model** (`StaticLMForMaskedLM`, `model_type: static_lm` trained with `mlm: true`): the same input embedding in front of a bidirectional Transformer such as BERT or ModernBERT. Its trained body is a sentence encoder for sentence-transformers.

Two research models are in `staticlm.experimental`:

- **ReScan decoder** (`ReScanDecoder`, `model_type: rescan`): decodes a sentence back from its *sentence vector*, the sum of the static embeddings of its tokens. It is a small causal model (Transformer, GRU or LSTM) conditioned on the sentence vector. With `residual` conditioning, position `t` receives the part of the vector that the tokens emitted so far do not yet explain.
- **Two-stage language model** (`SpanLM`, `model_type: span_lm`): a planner predicts the sum vector of the next few tokens and a shallow realizer emits them (experiment A). With `plan: flow` the vector is sampled with flow matching instead (experiment B).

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
```

For development:

```bash
git clone https://github.com/iamtatsuki05/staticlm.git
cd staticlm
uv sync
```

Python 3.12 or later is required.

## Quick start

Run these from the root of a cloned repository. The `config/` files are not part of the wheel.

```bash
staticlm-train config/train/default.yaml                      # tokenize WikiText-103, train; saves outputs/default/final
staticlm-eval config/eval/default.yaml                        # dev metrics to outputs/default/eval.json
```

As in transformers' `run_clm.py`, the commands read the text with `datasets` (`dataset_name`, or `train_file` and `validation_file`), tokenize it with the static model's tokenizer and cut it into blocks of `block_size` tokens. The tokenized blocks are cached in `HF_DATASETS_CACHE` (by default `~/.cache/huggingface/datasets`); see [docs/training.md](https://github.com/iamtatsuki05/staticlm/blob/main/docs/training.md#data). The language models read the same data:

```bash
staticlm-train config/train/lm_baseline.yaml                  # learned input embedding; outputs/lm_baseline/final
staticlm-train config/train/lm_static.yaml                    # input embedding fixed to the static table
staticlm-train config/train/lm_static_tied.yaml               # static table fixed at the input and the output
staticlm-train config/train/lm_output_static_2m.yaml          # output scored against the 64-wide potion-base-2M rows
staticlm-train config/train/lm_span.yaml                      # planner + realizer
staticlm-train config/train/lm_flow.yaml                      # flow-matching sampler + realizer
staticlm-eval config/eval/lm_generation.yaml                  # generated text scored by an 8-layer language model
staticlm-eval config/eval/lm.yaml                             # dev cross-entropy of outputs/lm_baseline/final
staticlm-train config/train/lm_baseline_fineweb.yaml          # one epoch of one FineWeb file (about 706M tokens)
staticlm-train config/train/lm_baseline_fineweb_packed.yaml   # the same, each document packed whole (needs trl)
staticlm-eval config/eval/lm_fineweb.yaml                     # dev cross-entropy on a held-out FineWeb file
```

Command-line flags override the values in the file, for both commands. Fields of the model config go through `--config_overrides`, and those of a language model's Transformer through `--text_config_overrides` (for example `n_layer=4`):

```bash
staticlm-train config/train/default.yaml --config_overrides conditioning=raw --lr_scheduler_type cosine \
    --lr_scheduler_kwargs '{}' --output_dir outputs/raw_cosine
staticlm-eval config/eval/default.yaml --model_name_or_path outputs/raw_cosine/final \
    --output_file outputs/raw_cosine/eval.json
```

If you installed with `pip` only, write your own config files (YAML, JSON or TOML; see [docs/configuration.md](https://github.com/iamtatsuki05/staticlm/blob/main/docs/configuration.md)) and pass their paths. `staticlm-train` and `staticlm-eval` each take one; start from copies of the files in [config/](https://github.com/iamtatsuki05/staticlm/tree/main/config). For training, copy [config/train/default.yaml](https://github.com/iamtatsuki05/staticlm/blob/main/config/train/default.yaml) and replace `dataset_name` and `dataset_config_name` with your own dataset, or with `train_file` (and `validation_file`) for text files (`.txt`, `.csv`, `.json`, `.parquet`). Replace `config_name: config/model/rescan.json` with a copy of that file, or with `model_type: rescan`, which has the same defaults. Set `static_model_name_or_path` if your table comes from a model2vec model other than `minishlab/potion-base-8M`:

```bash
staticlm-train path/to/train.yaml
```

Or skip the config files and use the Python API below.

## Python API

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

import staticlm  # registers the models with the Auto classes

tokenizer = AutoTokenizer.from_pretrained('minishlab/potion-base-8M')
model = AutoModelForCausalLM.from_pretrained('outputs/lm_baseline/final').eval()
# Without add_special_tokens=False the prompt would end in [SEP], which starts a new document.
ids = tokenizer('the cat sat on', add_special_tokens=False, return_tensors='pt').input_ids

out = model(ids, labels=ids)  # out.loss; out.logits[:, t] predicts ids[:, t + 1]
# transformers' generate; top_k=0 samples from the full softmax instead of the 50 most likely tokens
generated = model.generate(ids, max_new_tokens=20, do_sample=True, temperature=0.7, top_k=0)
print(tokenizer.decode(generated[0]))
```

To build a model from scratch, give the Transformer as `text_config` (any transformers model that accepts `inputs_embeds`; `DEFAULT_TEXT_CONFIG` is a one-layer GPT-2 of width 256 without dropout). A dict names its `model_type` and states every dropout rate whose default is not 0. A bidirectional Transformer, such as BERT without `is_decoder: True`, sees the tokens it is scored on and does not make a causal language model:

```python
from transformers import AutoTokenizer

from staticlm import StaticLMConfig, StaticLMForCausalLM, load_static_table
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG

name = 'minishlab/potion-base-8M'
table = load_static_table(name)
config = StaticLMConfig(
    vocab_size=table.shape[0],
    embedding_size=table.shape[1],
    input_embedding='static',
    static_model_name_or_path=name,
    text_config=DEFAULT_TEXT_CONFIG | {'n_layer': 4},
)
model = StaticLMForCausalLM(config, table)
model.save_pretrained('my_model')  # the static table is saved with the weights
AutoTokenizer.from_pretrained(name).save_pretrained('my_model')
```

A bidirectional Transformer makes a masked language model, whose trained body is a sentence encoder ([docs/training.md](https://github.com/iamtatsuki05/staticlm/blob/main/docs/training.md#use-as-a-sentence-encoder)):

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
config = StaticLMConfig(
    vocab_size=table.shape[0], embedding_size=table.shape[1], input_embedding='static', text_config=bert
)
model = StaticLMForMaskedLM(config, table).eval()
inputs = tokenizer('the cat sat on the [MASK] .', return_tensors='pt')  # token_type_ids included
logits = model(**inputs).logits  # (1, T, V); logits[:, t] scores token t itself
```

`model.to_static_model(tokenizer)` exports, for each token, the vector it contributes to the Transformer's input as a row of a model2vec `StaticModel`, which model2vec and sentence-transformers load ([docs/training.md](https://github.com/iamtatsuki05/staticlm/blob/main/docs/training.md#export-the-token-rows-to-model2vec)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="staticlm in the middle. It loads its static table from model2vec (load_static_table) and can export the token rows back as a model2vec model (to_static_model). sentence-transformers loads the body of a masked language model (StaticLMModel) as a sentence encoder. Everything builds on Transformers: PreTrainedModel, AutoModel, Trainer, and the GPT-2 and BERT bodies." src="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>

The research models are used the same way. The decoder trained by `config/train/default.yaml`:

```python
from transformers import AutoModel

model = AutoModel.from_pretrained('outputs/default/final').eval()  # a staticlm.experimental.ReScanDecoder
ids = tokenizer('the cat sat on the mat', add_special_tokens=False, return_tensors='pt').input_ids

z = model.sentence_embedding(ids)  # (1, 256): sum of the static rows
decoded = model.generate(z, num_tokens=ids.shape[1])  # greedy decoding from the vector alone
print(tokenizer.decode(decoded[0]))
```

## Choices

`model_type` and the model fields below it are set in the model config JSON (`config/model/*.json`) or with `config_overrides`; the last two rows are training arguments.

| Setting | Values |
|---|---|
| `model_type` | `rescan` (decoder), `static_lm` (language model), `span_lm` (two-stage language model) |
| `plan` (`span_lm`) | `joint`, `detach`, `free`, `oracle`, `flow` |
| `input_embedding` (`static_lm`) | `learned`, `static`, `static_small`, `static_unit`, `small_only`, `static_init` |
| `output_embedding` (`static_lm`) | `learned`, `static`, `static_small`, `static_init`, `small_only` |
| `conditioning` (`rescan`) | `raw` (vector only), `show_rows` (vector plus the previous token's row), `residual` (vector minus the emitted rows) |
| `backbone` (`rescan`) | `transformer` (0 or more layers), `gru`, `lstm` |
| `lr_scheduler_type` | `warmup_stable_decay` (default config) or any other transformers schedule |
| `custom_lr_scheduler` | `prelim_cosine` (used in place of `lr_scheduler_type`) |

## Documentation

- [Architecture](https://github.com/iamtatsuki05/staticlm/blob/main/docs/architecture.md): data shapes, forward pass, conditioning modes, registries
- [Configuration](https://github.com/iamtatsuki05/staticlm/blob/main/docs/configuration.md): every config field
- [Training and evaluation](https://github.com/iamtatsuki05/staticlm/blob/main/docs/training.md): Trainer, schedules, optimizer, logged metrics, result schema
- [Experiment tracking](https://github.com/iamtatsuki05/staticlm/blob/main/docs/tracking.md): W&B and TensorBoard, run names, offline mode
- [Distributed training](https://github.com/iamtatsuki05/staticlm/blob/main/docs/distributed.md): more GPUs at a fixed global batch, DDP, DeepSpeed ZeRO and AutoTP, torch.compile, measurements
- [Reproduction](https://github.com/iamtatsuki05/staticlm/blob/main/docs/reproduce.md): equivalence with the preliminary prototype and reproduced numbers
- [Extending](https://github.com/iamtatsuki05/staticlm/blob/main/docs/extending.md): another Transformer, an input or output embedding, a head, a conditioning mode, a backbone or a schedule
- [Docs site and releases](https://github.com/iamtatsuki05/staticlm/blob/main/docs/release.md): building the docs, GitHub Pages, PyPI Trusted Publishing, release steps

Japanese versions are in [docs/ja/](https://github.com/iamtatsuki05/staticlm/tree/main/docs/ja).

## Development

```bash
uv run tox                  # ruff check, ruff format --check, mypy, pytest -n auto, docs build
sh scripts/build_docs.sh    # docs only, into docs/_build/html
```

See [CONTRIBUTING.md](https://github.com/iamtatsuki05/staticlm/blob/main/CONTRIBUTING.md) for the workflow and [docs/release.md](https://github.com/iamtatsuki05/staticlm/blob/main/docs/release.md) for releases.

## Layout

```
config/    model/ JSON files, train/ and eval/ YAML files, train/ds_config/ DeepSpeed JSON files
scripts/   train/, eval/ entry points, tools/check_prelim_parity.py
src/staticlm/
  models/        the language model (static_lm/), input and output embeddings, static table
  experimental/  research models: rescan/ (decoder, conditioning), span_lm/ (two-stage language model), their backbones
  data/          text to blocks of tokens (datasets, group_texts), as transformers' run_clm.py, and packed rows
  train/         arguments, schedules, Trainer subclass, optimizers, distributed checks, train()
  eval/          metrics, evaluate()
tests/     mirrors src/
docs/      English documentation, docs/ja/ Japanese
prelim/    the preliminary prototype (sd.py, flow.py), the reference of the parity check
```

## Citation

The paper on staticlm is not published yet. Until it is, cite the software with the entry below. It is a placeholder and will be replaced by the paper's entry.

```bibtex
@misc{staticlm2026,
  title  = {staticlm: Decoding a Sentence from the Sum of Its Static Token Embeddings},
  author = {{The staticlm authors}},
  year   = {2026},
  note   = {Software. The accompanying paper is not published yet.},
  url    = {https://github.com/iamtatsuki05/staticlm}
}
```

## License

MIT
