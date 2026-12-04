# Quickstart

## Command line

Run these from the root of a cloned repository. The `examples/config/` files are not part of the wheel.

```bash
staticlm train examples/config/train/lm_static.yaml                    # tokenize WikiText-103, train; saves outputs/lm_static
staticlm eval examples/config/eval/lm.yaml --model_name_or_path outputs/lm_static \
    --output_file outputs/lm_static/eval.json                          # dev cross-entropy
```

As in transformers' `run_clm.py`, the commands read the text with `datasets` (`dataset_name`, or `train_file` and `validation_file`), tokenize it with the static model's tokenizer and cut it into blocks of `block_size` tokens. The tokenized blocks are cached in `HF_DATASETS_CACHE` (by default `~/.cache/huggingface/datasets`); see [Training and evaluation](guides/training.md#data). `staticlm tokenize` stores the blocks of a file once, at 2 bytes per token, for `train_blocks` and `validation_blocks` to read in place of the text ([token block directories](guides/training.md#token-block-directories)). The other configs read the same data:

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

If you installed with `pip` only, write your own config files (YAML, JSON or TOML; see [Configuration](guides/configuration.md)) and pass their paths. `staticlm train` and `staticlm eval` each take one; start from copies of the files in [examples/config/](https://github.com/iamtatsuki05/staticlm/tree/main/examples/config). For training, copy [examples/config/train/lm_static.yaml](https://github.com/iamtatsuki05/staticlm/blob/main/examples/config/train/lm_static.yaml) and replace `dataset_name` and `dataset_config_name` with your own dataset, or with `train_file` (and `validation_file`) for text files (`.txt`, `.csv`, `.json`, `.parquet`). Replace `config_name: examples/config/model/lm_static.json` with a copy of that file. Set `static_model_name_or_path` if your table comes from a model2vec model other than `minishlab/potion-base-8M`:

```bash
staticlm train path/to/train.yaml
```

`staticlm train --help` and `staticlm eval --help` list every argument by group, and `staticlm schema train` prints the JSON Schema of a training config file, with which an editor completes and checks the file (see [Configuration](guides/configuration.md#config-file-schema-staticlm-schema)).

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

A bidirectional Transformer makes a masked language model, whose trained body is a sentence encoder ([Training and evaluation](guides/training.md#use-as-a-sentence-encoder)):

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

`model.to_static_model(tokenizer)` exports, for each token, the vector it contributes to the Transformer's input as a row of a model2vec `StaticModel`, which model2vec and sentence-transformers load ([Training and evaluation](guides/training.md#export-the-token-rows-to-model2vec)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="StaticLM in the middle. It loads its static table from model2vec (load_static_table) and can export the token rows back as a model2vec model (to_static_model). sentence-transformers loads the body of a masked language model (StaticLMModel) as a sentence encoder. Everything builds on Transformers: PreTrainedModel, AutoModel, Trainer, and the GPT-2 and BERT bodies." src="../_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>
