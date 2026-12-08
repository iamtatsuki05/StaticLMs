# Quickstart

## Command line

Run the commands below from the root of a cloned repository (`examples/config/` is not included in the wheel package):

```bash
staticlms train examples/config/train/lm_static.yaml                    # tokenize WikiText-103, train; saves outputs/lm_static
staticlms eval examples/config/eval/lm.yaml --model_name_or_path outputs/lm_static \
    --output_file outputs/lm_static/eval.json                          # dev cross-entropy
```

Like `run_clm.py` in `transformers`, both commands load text with `datasets` (`dataset_name`, or `train_file` and `validation_file`), tokenize it with the static model's tokenizer, and split it into `block_size`-token blocks. `datasets` caches tokenized blocks in `HF_DATASETS_CACHE` (`~/.cache/huggingface/datasets` by default); see [Training and evaluation](guides/training.md#data). To tokenize a file once at 2 bytes per token, run `staticlms tokenize` and pass the output directory to `train_blocks` and `validation_blocks` instead of raw text ([token block directories](guides/training.md#token-block-directories)). Other shipped configs follow the same workflow:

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

If you installed StaticLMs with `pip` without cloning the repository, pass your own YAML, JSON, or TOML config file to `staticlms train` or `staticlms eval` (see [Configuration](guides/configuration.md)). Start from copies of the templates in [examples/config/](https://github.com/iamtatsuki05/StaticLMs/tree/main/examples/config). For training, copy [examples/config/train/lm_static.yaml](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/config/train/lm_static.yaml), point `config_name` to a local copy of `examples/config/model/lm_static.json`, replace `dataset_name` and `dataset_config_name` with your dataset (or set `train_file` and `validation_file` for `.txt`, `.csv`, `.json`, `.jsonl`, or `.parquet` files), and set `static_model_name_or_path` if you want a model2vec table other than `minishlab/potion-base-8M`:

```bash
staticlms train path/to/train.yaml
```

Run `staticlms train --help` or `staticlms eval --help` to list all arguments by group. `staticlms schema train` prints the JSON Schema of a training config file for editor completion and validation (see [Configuration](guides/configuration.md#config-file-schema-staticlms-schema)).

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

Use `StaticLMForMaskedLM` when pairing static embeddings with a bidirectional Transformer; after training, its body serves as a sentence encoder ([Training and evaluation](guides/training.md#use-as-a-sentence-encoder)):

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

Calling `model.to_static_model(tokenizer)` exports each token's input vector for the Transformer as a row of a model2vec `StaticModel`, ready to load in model2vec or sentence-transformers ([Training and evaluation](guides/training.md#export-the-token-rows-to-model2vec)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="StaticLMs between model2vec, sentence-transformers, and Transformers. StaticLMs loads its static table from model2vec (load_static_table) and exports token vectors back as a model2vec model (to_static_model). sentence-transformers loads the trained body of a masked language model (StaticLMModel) as a sentence encoder, and Hugging Face Transformers provides PreTrainedModel, AutoModel, Trainer, and the GPT-2 and BERT bodies." src="../_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>
