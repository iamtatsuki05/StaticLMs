# rescan

English / [日本語](https://github.com/iamtatsuki05/rescan/blob/main/README_JA.md)

- Documentation: <https://iamtatsuki05.github.io/rescan/> (guides and API reference)
- Repository: <https://github.com/iamtatsuki05/rescan>
- Issues: <https://github.com/iamtatsuki05/rescan/issues>
- Changelog: [CHANGELOG.md](https://github.com/iamtatsuki05/rescan/blob/main/CHANGELOG.md)

rescan decodes a sentence back from its *sentence vector*, the sum of the static (model2vec) embeddings of its tokens. The decoder is a small causal model (Transformer, GRU or LSTM) conditioned on the sentence vector. With `residual` conditioning, position `t` receives the part of the vector that the tokens emitted so far do not yet explain.

The model is a Hugging Face `PreTrainedModel`: it saves and loads with `save_pretrained` / `from_pretrained`, works with `AutoModel`, and trains with `transformers.Trainer`. Every run is described by one YAML file.

## Install

```bash
pip install git+https://github.com/iamtatsuki05/rescan.git
pip install 'rescan[tracking] @ git+https://github.com/iamtatsuki05/rescan.git'   # with W&B and TensorBoard
pip install 'rescan[distributed] @ git+https://github.com/iamtatsuki05/rescan.git'   # with DeepSpeed (Linux + CUDA)
```

For development:

```bash
git clone https://github.com/iamtatsuki05/rescan.git
cd rescan
uv sync
```

Python 3.12 or later is required.

## Quick start

Run these from the root of a cloned repository. The `config/` files are not part of the wheel.

```bash
rescan-prepare config/data/wikitext103_potion8m.yaml        # tokenize WikiText-103, write table.npy and *.bin
rescan-train config/train/default.yaml                      # train; saves outputs/default/final
rescan-eval config/eval/default.yaml                        # dev metrics to outputs/default/eval.json
```

Override any field from the command line, using dots for nested fields:

```bash
rescan-train config/train/default.yaml --model.conditioning=raw --training.lr_scheduler_type=cosine \
    --training.lr_scheduler_kwargs='{}' --training.output_dir=outputs/raw_cosine
```

Each command is also available as a script, for example `uv run python scripts/train/train.py config/train/default.yaml`.

If you installed with `pip` only, write your own YAML files and pass their paths. `rescan-prepare`, `rescan-train` and `rescan-eval` each take one; start from copies of the files in [config/](https://github.com/iamtatsuki05/rescan/tree/main/config). For training, copy [config/train/default.yaml](https://github.com/iamtatsuki05/rescan/blob/main/config/train/default.yaml) and point `table.path` and `data.train_file` at your files:

```bash
rescan-train path/to/train.yaml
```

Or skip the YAML files and use the Python API below.

## Python API

```python
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoModel

import rescan  # registers the model with AutoConfig / AutoModel

tokenizer = Tokenizer.from_file(hf_hub_download('minishlab/potion-base-8M', 'tokenizer.json'))
model = AutoModel.from_pretrained('outputs/default/final').eval()
ids = torch.tensor([tokenizer.encode('the cat sat on the mat', add_special_tokens=False).ids])

out = model(ids, labels=ids)  # out.loss; out.logits[:, t] predicts ids[:, t]
z = model.sentence_embedding(ids)  # (1, 256): sum of the static rows
decoded = model.generate(z, num_tokens=ids.shape[1])  # greedy decoding from the vector alone
print(tokenizer.decode(decoded[0].tolist()))
```

To build a model from scratch:

```python
from rescan import ReScanConfig, ReScanDecoder, load_static_table

table = load_static_table('model2vec', 'minishlab/potion-base-8M')
config = ReScanConfig(
    vocab_size=table.shape[0], static_dim=table.shape[1], backbone='transformer', num_layers=1, conditioning='residual'
)
model = ReScanDecoder(config, table)
```

## Choices

| Setting | Values |
|---|---|
| `model.conditioning` | `raw` (vector only), `show_rows` (vector plus the previous token's row), `residual` (vector minus the emitted rows) |
| `model.backbone` | `transformer` (0 or more layers), `gru`, `lstm` |
| `training.lr_scheduler_type` | `warmup_stable_decay` (default config) or any other transformers schedule |
| `training.custom_lr_scheduler` | `prelim_cosine` (used in place of `lr_scheduler_type`) |

## Documentation

- [Architecture](https://github.com/iamtatsuki05/rescan/blob/main/docs/architecture.md): data shapes, forward pass, conditioning modes, registries
- [Configuration](https://github.com/iamtatsuki05/rescan/blob/main/docs/configuration.md): every config field
- [Training and evaluation](https://github.com/iamtatsuki05/rescan/blob/main/docs/training.md): Trainer, schedules, optimizer, metrics, result schema
- [Run records and metrics](https://github.com/iamtatsuki05/rescan/blob/main/docs/records.md): files written to `<output_dir>/_rescan/`, logged metrics, log-spaced checkpoints
- [Experiment tracking](https://github.com/iamtatsuki05/rescan/blob/main/docs/tracking.md): W&B and TensorBoard, run names, offline mode
- [Distributed training](https://github.com/iamtatsuki05/rescan/blob/main/docs/distributed.md): more GPUs at a fixed global batch, DDP, DeepSpeed ZeRO and AutoTP, torch.compile, measurements
- [Reproduction](https://github.com/iamtatsuki05/rescan/blob/main/docs/reproduce.md): equivalence with the preliminary prototype and reproduced numbers
- [Extending](https://github.com/iamtatsuki05/rescan/blob/main/docs/extending.md): adding a conditioning mode, a backbone or a schedule
- [Docs site and releases](https://github.com/iamtatsuki05/rescan/blob/main/docs/release.md): building the docs, GitHub Pages, PyPI Trusted Publishing, release steps

Japanese versions are in [docs/ja/](https://github.com/iamtatsuki05/rescan/tree/main/docs/ja).

## Development

```bash
uv run tox                  # ruff check, ruff format --check, mypy, pytest -n auto, docs build
sh scripts/build_docs.sh    # docs only, into docs/_build/html
```

See [CONTRIBUTING.md](https://github.com/iamtatsuki05/rescan/blob/main/CONTRIBUTING.md) for the workflow and [docs/release.md](https://github.com/iamtatsuki05/rescan/blob/main/docs/release.md) for releases.

## Layout

```
config/    data/, train/, eval/ YAML files, deepspeed/ JSON files
scripts/   data/, train/, eval/ entry points, tools/check_prelim_parity.py, slurm/*.sbatch
src/rescan/
  model/   configuration, model, backbones, conditioning, static table
  data/    corpus preparation, window datasets
  train/   arguments, schedules, Trainer subclass, run records, tracking, distributed checks, train()
  eval/    metrics, evaluate()
tests/     mirrors src/
docs/      English documentation, docs/ja/ Japanese
```

## Citation

The paper on rescan is not published yet. Until it is, cite the software with the entry below. It is a placeholder and will be replaced by the paper's entry.

```bibtex
@misc{rescan2026,
  title  = {rescan: Decoding a Sentence from the Sum of Its Static Token Embeddings},
  author = {{The rescan authors}},
  year   = {2026},
  note   = {Software. The accompanying paper is not published yet.},
  url    = {https://github.com/iamtatsuki05/rescan}
}
```

## License

MIT
