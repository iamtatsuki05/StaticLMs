# Training and evaluation

## Training loop

Training runs on `transformers.Trainer`. staticlm adds no loop of its own: checkpoints, resuming, logging (`report_to`), seeding, evaluation intervals and bf16 mixed precision are the Trainer's. `report_to: wandb` or `report_to: tensorboard` needs the `tracking` extra (`pip install 'staticlm[tracking]'`); see [tracking.md](tracking.md). `StaticLMTrainer` changes these things:

- `create_scheduler` builds the schedule named by `custom_lr_scheduler` from `staticlm.train.schedulers.CUSTOM_SCHEDULERS` (currently `prelim_cosine`).
- `get_decay_parameter_names` returns every parameter when `decay_all_parameters: true`.
- `log` adds throughput, the input token count, parameter norm, perplexity and GPU memory to every log, and raises when the logged training loss is NaN or infinite. See [Logged metrics](#logged-metrics).

One optimizer step sees `per_device_train_batch_size x data-parallel processes x gradient_accumulation_steps x block_size` tokens (32,768 with the shipped configs on one GPU; see [Batch size and memory](#batch-size-and-memory)). With several GPUs, each process reads its own share of every batch; see [distributed.md](distributed.md).

## Data

`staticlm-train` and `staticlm-eval` prepare text as transformers' example scripts `run_clm.py` and `run_mlm.py` (v4.55.0) do, with their argument names (see [configuration.md](configuration.md#data-arguments-datatrainingarguments)):

1. `datasets.load_dataset` reads the text: `dataset_name` (and `dataset_config_name`), a Hub id or a local directory, or the files `train_file` and `validation_file` (`.txt`, one text per line; `.csv`, `.json` or `.parquet`, from the column `text` or else the first column). A local path or an `hf://` path works. Without a validation split, the first `validation_split_percentage` percent (5) of the train split are held out for validation.
2. The tokenizer of `static_model_name_or_path` (`AutoTokenizer`) tokenizes every text and, with `add_special_tokens: true` (the default), puts its special tokens around it: `[CLS]` (id 2) before and `[SEP]` (id 3) after each text for the potion tokenizers.
3. `group_texts` concatenates the tokens of each batch of 1,000 texts and cuts them into blocks of `block_size` tokens (by default, and at most, the `max_position_embeddings` of the model's Transformer). A block can cross the boundary between two texts. The tokens after the last full block of each batch are dropped.
4. The Trainer reads the blocks in a new random order each epoch (seeded by `seed`). `num_train_epochs` counts epochs; `max_steps`, when set, overrides it, and the Trainer starts a new epoch when it runs out of blocks. `max_train_samples` and `max_eval_samples` keep the first blocks only.

Each block holds `input_ids` and, for a causal language model, `labels`, a copy of `input_ids` (the model shifts them itself). A masked language model's blocks hold `input_ids` only; the collator makes the labels (see [Masked language model](#masked-language-model)).

Where staticlm differs from `run_clm.py` and `run_mlm.py`:

- Empty and blank texts are skipped. `run_clm.py` would tokenize each as `[CLS] [SEP]`; in wikitext-2's validation split, 1,299 of the 3,760 lines are blank.
- `add_special_tokens: false` keeps the text tokens only. The shipped WikiText-103 configs use it, so that their blocks are the windows the preliminary experiment trained on.
- The blocks keep `input_ids` (and `labels`) only, without the tokenizer's `attention_mask` and `token_type_ids`: every block is full, so the mask would be all ones, and a GPT-2 Transformer would add a token-type embedding for `token_type_ids`.
- `block_size` defaults to the `max_position_embeddings` of the model's Transformer (32 for the ReScan decoder, 512 for the shipped language models) and must not exceed it; `run_clm.py` takes the tokenizer's `model_max_length`, capped at 1,024.
- Files may be `.parquet` (FineWeb), and `dataset_name` together with a file is an error instead of the file being ignored. `train_file` and `validation_file` are read each on its own, so a run that does not evaluate does not read the validation file.
- `streaming` needs data with a validation split (a `validation_file`, or a dataset that has one) and is an error otherwise. `run_clm.py` holds out a stream's rows by their index, which every dataloader worker counts from 0 over its own shards, so training and `staticlm-eval` would hold out different rows.
- Only the splits a run uses are tokenized: the train split, and the validation split when the Trainer evaluates (`eval_strategy`). `run_clm.py` tokenizes every split.
- The blocks are stored as lists of exactly `block_size` int32 ids. The token count of the logs relies on that length (see [Token counts](#token-counts)).

The dropped remainders depend on how the texts fall into batches of 1,000 (and on `preprocessing_num_workers`, which splits the texts into that many contiguous shards). On average a batch drops half a block. For FineWeb's file of 1,048,581 documents (about 706M tokens) that is about 1,049 batches x 256 = 270k tokens, or 0.04% of the tokens (estimated; a sample of the first 20,000 documents dropped 320 tokens per batch on average). The old pipeline cut one concatenation of the whole file and dropped fewer than 512 tokens.

The old `train_windows: random` (windows at uniformly random offsets, drawn with replacement) is gone, with nothing in its place: the blocks start at multiples of `block_size` within each batch, and an epoch reads each block once.

### Cache and offline nodes

Both `datasets.map` steps (tokenizing, grouping) write Arrow files to the `datasets` cache, `HF_DATASETS_CACHE` (default `~/.cache/huggingface/datasets`), and the next run with the same text, tokenizer, `add_special_tokens` and `block_size` reads them instead of tokenizing again (the other arguments do not change the cache) (`overwrite_cache: true` tokenizes again). The first run also converts the raw text to Arrow there, and downloads Hub data under it. Measured on 20,000 FineWeb documents: the raw text column takes 4.6 bytes per token, the tokenized texts 4.0 and the blocks 8.0 (input_ids and labels as int32), so FineWeb's file of 706M tokens takes about 12 GB plus the 2.15 GB download. Tokenizing it takes about 5 minutes in one process on an Apple M-series laptop (6 s for the 13.7M tokens of the sample); `preprocessing_num_workers` spreads it over processes. Put the cache on a node-local or scratch disk, not on a shared disk that other jobs fill:

```bash
export HF_DATASETS_CACHE=/local/scratch/$USER/hf_datasets
```

On a node without internet access, either point `train_file` and `validation_file` at local copies of the files, or fill `HF_DATASETS_CACHE` on a node with internet access (one run, or `datasets.load_dataset(name, config)`) and set `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` on the offline node. The static model (`static_model_name_or_path`, its table and tokenizer, and `output_static_model_name_or_path` when it is set) comes from the Hub cache (`HF_HOME`) the same way: download it with the same `HF_HOME` first, for example `hf download minishlab/potion-base-8M` (add `--revision` when the run pins `static_model_revision`). `streaming: true` reads and tokenizes the text while training or scoring and writes no cache; training then reads the blocks in file order, needs `max_steps`, and every run tokenizes again. `config/eval/lm_fineweb.yaml` uses it to score the first 4,033 blocks of a held-out file without converting the whole file.

The `.bin` files of the old `staticlm-prepare` cannot be read anymore. To get the same data, give the corpus they came from: `dataset_name: Salesforce/wikitext`, `dataset_config_name: wikitext-103-raw-v1` and `add_special_tokens: false` for `wikitext103_potion8m`, or `train_file` and `validation_file` of the two FineWeb parquet files for `fineweb_potion8m` (see `config/train/lm_baseline_fineweb.yaml`). Only the leading blocks are the old windows; after the first batch of 1,000 texts, the remainders above shift every block against them. Validation numbers measured on the old `.bin` windows are therefore not bit-comparable with numbers measured on the new blocks: re-measure every model of a comparison with one pipeline. `staticlm-eval` gives the same numbers only for the same blocks. The arguments name files and splits, not ranges of documents: `max_eval_samples: 4033` of `config/eval/lm_fineweb.yaml` takes the old `valid` split (the first 3,000 documents of the validation file), but the old `test` split (documents 3,000 to 6,000) has no equivalent.

### Packing

`packing: true` packs whole texts into rows instead of cutting their concatenation into blocks, and lets each token attend only to the tokens of its own text. It needs trl 1.19 or later (`pip install 'staticlm[packing]'`) and a `static_lm` model whose Transformer attends to the whole sequence in every layer, such as GPT-2 or BERT. `rescan` and `span_lm` refuse it, and so does a Transformer with windowed layers (ModernBERT's `local_attention`, a `sliding_window`), before any text is tokenized: set `packing: false`, or for ModernBERT `global_attn_every_n_layers: 1` in `text_config`. A `sliding_window` is refused even when it is no shorter than `block_size`, where it would change nothing. Both objectives take it:

```{image} /_static/brand/diagrams/packing-light.svg
:alt: Three texts of 6, 5 and 4 tokens and one padding token are packed into one row of 16 tokens. document_ids gives each token's text (-1 for the padding), and position_ids restart at 0 with each text. The attention masks are block diagonal: under a causal Transformer (GPT-2) each block is lower triangular, under a bidirectional one (BERT) each block is full, and no token attends across a text boundary.
:class: only-light
```

```{image} /_static/brand/diagrams/packing-dark.svg
:alt: Three texts of 6, 5 and 4 tokens and one padding token are packed into one row of 16 tokens. document_ids gives each token's text (-1 for the padding), and position_ids restart at 0 with each text. The attention masks are block diagonal: under a causal Transformer (GPT-2) each block is lower triangular, under a bidirectional one (BERT) each block is full, and no token attends across a text boundary.
:class: only-dark
```

```bash
staticlm-train config/train/lm_baseline_fineweb_packed.yaml   # causal language model on FineWeb
staticlm-train config/train/mlm_static_fineweb_packed.yaml    # masked language model on FineWeb
staticlm-train config/train/lm_baseline.yaml --packing true
```

1. The texts are tokenized as in step 2 above. `trl.data_utils.pack_dataset` then packs the texts of each batch of 1,000 into rows of at most `block_size` tokens, best fit decreasing, in place of step 3. Each row holds `input_ids` and `seq_lengths`, the lengths of its texts. A text is one row of the data: a FineWeb document, but one line (a paragraph or a heading) of WikiText. Best fit decreasing places the longest texts first, so `max_train_samples` and `max_eval_samples` keep the first rows, which hold the longest texts of the first batches, not the first texts.
2. `packing_strategy: bfd_split` (the default) cuts a text longer than `block_size` into pieces of `block_size` tokens and a shorter last piece, and packs each piece as a text of its own: it starts again at position 0, does not see the pieces before it, and only the first piece starts with `[CLS]` (only the last ends with `[SEP]`). With `packing_mask_document_starts`, the first token of every piece is left out of the causal loss. `bfd` keeps the first piece and drops the rest. trl's third strategy, `wrapped`, cuts the concatenation as `group_texts` does, so `packing: false` is that. Each run logs how many tokens were cut and how full the rows are. Measured at `block_size: 512` on the first 20,000 documents of the FineWeb training file (with `[CLS]` and `[SEP]`): `bfd` cuts 48.1% of the tokens (6.58M of 13.70M) and fills the rows to 99.2%; `bfd_split` keeps every token in 26,821 rows filled to 99.7%, against 26,737 blocks without packing. On wikitext-2's validation split (`add_special_tokens: false`) no line exceeds 512 tokens, so neither cuts anything, and the rows are 99.6% full.
3. The collators pad each batch to its longest row and hand the model `document_ids`, a `(B, T)` integer tensor with each token's text within its row (-1 at the padding). `StaticLMModel.forward` turns them, on the model's device and in the dtype of the Transformer's input, into positions that start at 0 with each text and a `(B, 1, T, T)` additive attention mask: 0 where a token may attend, the dtype's minimum elsewhere. A token attends to its own text only, in the direction the Transformer attends to that text alone: in both directions when `text_config` sets `is_causal: false` (transformers then builds a bidirectional mask, whatever the attention modules declare) or when no attention module declares `is_causal: true` (BERT), causally otherwise (GPT-2). A text is a run of one id: an id that comes back later in the row starts another text. The padding is a text of its own. transformers passes a 4D mask to the attention as it is. Tests check, for GPT-2 and BERT under `sdpa` and `eager`, in float32, under bfloat16 autocast and with bfloat16 weights, that a packed text's logits do not change when the other text of its row changes and equal those of the text alone (within 1e-5 in float32).
4. A causal language model's labels are the `input_ids`, with -100 at the padding and, with `packing_mask_document_starts: true` (the default), at the first token of each text, which the last token of the text before would otherwise be scored on predicting. The loss is the mean over the scored tokens of the batch, so it weighs each text by its scored tokens (a test checks this against the texts alone). A masked language model's tokens are masked as without packing (see [Masked language model](#masked-language-model)); padding is a special token and never chosen.

The boundaries go to the model as `document_ids`, which only `StaticLMModel` reads; it refuses them together with `attention_mask` or `position_ids`, and with a key and value cache (`generate` refuses them as unused). A transformers Transformer given `document_ids` itself would drop the unknown keyword without a word and let the texts see each other, so the packed collators are for `static_lm` models. MIREI, which this packing is adapted from (https://github.com/iamtatsuki05/MIREI, MIT License), passes a decoder the restarting `position_ids` alone and turns off the key and value cache, so that transformers derives the packed mask from them. transformers skips that derivation whenever the model holds a cache: with `use_cache` left on, GPT-2 builds one even in training, and the texts see each other. An encoder never derives it. staticlm therefore gives the boundaries explicitly, independent of the cache settings.

Per batch the collators hand over `B x T` ids (1.5 MiB for 128 rows of 512, made in 9 ms on one CPU thread for the causal model; 74 ms and 130 MiB when they made the 4D mask themselves), and the model builds the `B x T x T` mask on its device at every forward. The training dataset keeps its `seq_lengths` column for the collator, so `staticlm-train` sets `remove_unused_columns: false`. The token count of the logs takes the mean row length (see [Token counts](#token-counts)).

With packing, `eval_loss` and `staticlm-eval`'s `ce` score each token within its own text, from position 0 of that text. Their numbers do not continue those of blocks, where a block's tokens see the text before them and cross text boundaries; compare packed models with packed models. `staticlm-eval` with `packing: true` takes each row's mean cross-entropy over the tokens its labels score, and reports the mean of those row means with its interval, not a mean weighted by tokens. A row without a scored token (one made only of one-token texts or pieces) has no mean and is left out of the metrics and of `num_blocks`. The result also holds `packing_strategy` and `packing_mask_document_starts`. Generation, which continues one text from a block, is refused. `staticlm-eval` cannot stream packed rows, so it tokenizes the whole validation file: `--packing true --streaming false` with `config/eval/lm_fineweb.yaml`.

`streaming` is an error with packing, which needs the whole dataset to pack. The speed and memory on a GPU, DDP and DeepSpeed have not been measured with packing.

## Masked language model

`mlm: true` trains the config's masked language model, `StaticLMForMaskedLM` for `static_lm` (see [architecture.md](architecture.md#masked-language-model)), instead of the causal language model. The argument names are those of transformers' `run_mlm.py`:

```bash
staticlm-train config/train/mlm_static.yaml
staticlm-train config/train/mlm_static.yaml --mlm_probability 0.3 --text_config_overrides num_hidden_layers=4
```

The blocks are the same as for the language model, without `labels`. transformers' `DataCollatorForLanguageModeling(tokenizer, mlm=True, mlm_probability=...)` masks each batch: it chooses `mlm_probability` (default 0.15) of the tokens, replaces 80% of the chosen ones with `[MASK]` and 10% with a random token, leaves 10% as they are, and sets the label of every other position to -100. The blocks carry no `special_tokens_mask`, so the collator asks the tokenizer which ids are special and never chooses `[CLS]`, `[SEP]`, `[PAD]`, `[UNK]` or `[MASK]`. `run_mlm.py` keeps the tokenizer's `special_tokens_mask` instead, which marks only the `[CLS]` and `[SEP]` the tokenizer adds, so it can mask an `[UNK]` (107 of the 243,578 tokens of wikitext-2's validation split) or a `[MASK]` written in the text. The masks are drawn again each time a block is read, evaluation included, so two evaluations of one checkpoint differ slightly. The logged `perplexity` is the exponential of the masked-token loss, not a language model's perplexity, and `staticlm-eval`, which scores causal language models, refuses a masked language model checkpoint before computing any metric. A `mlm_probability` other than 0.15 without `mlm: true` is an error, and so is `mlm: true` with `rescan` or `span_lm`, which have no masked language model.

`config/train/mlm_static.yaml` trains one BERT layer of width 256 (`config/model/mlm_static.json`) on the static input, with the width, blocks, token budget and schedule of `lm_static.yaml`. Its BERT config states `hidden_dropout_prob` and `attention_probs_dropout_prob` as 0.0, like the language models (BERT's default is 0.1), and `type_vocab_size: 1`: staticlm does not read `token_type_ids`, so BERT adds its first token-type row at every position and a second row would never be trained.

### Use as a sentence encoder

The body of a trained masked language model is a sentence encoder for [sentence-transformers](https://sbert.net). `staticlm-train` saves the tokenizer next to the weights, and sentence-transformers' `Transformer` module loads the body through `AutoModel`, so it needs `import staticlm` and no `trust_remote_code`:

```python
import staticlm  # registers static_lm with the Auto classes
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

body = Transformer('outputs/mlm_static/final')  # loads the trained StaticLMModel through AutoModel
encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')])
embeddings = encoder.encode(['the cat sat on the mat', 'a dog barked'])  # (2, 256)
encoder.save('outputs/mlm_static/sentence_encoder')  # SentenceTransformer(that directory) loads it again
```

When it loads the body, transformers reports the masked language model's head (`transform.*`, `lm_head.*`) as unexpected weights; the body itself loads in full. Mean pooling skips padding, and a bidirectional Transformer does not attend to it, so a sentence gets the same embedding alone and in a padded batch. sentence-transformers is not a dependency of staticlm; install it yourself. The tests that check this snippet's modules and the padding run only where it is installed (checked with 6.3.0), so the test suite skips them otherwise. staticlm does not yet train the encoder further with a contrastive loss.

### Export the token rows to model2vec

`to_static_model(tokenizer, normalize=False)` turns the token rows of any `static_lm` model (`StaticLMModel`, `StaticLMForCausalLM` or `StaticLMForMaskedLM`) into a [model2vec](https://github.com/MinishLab/model2vec) `StaticModel`. It embeds a text as the mean of its tokens' rows, without the Transformer. It needs the `model2vec` extra (`pip install 'staticlm[model2vec]'`):

```python
import staticlm  # registers static_lm with the Auto classes
from model2vec import StaticModel
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained('outputs/lm_baseline/final')
tokenizer = AutoTokenizer.from_pretrained('outputs/lm_baseline/final')
model.to_static_model(tokenizer, normalize=True).save_pretrained('outputs/lm_baseline/model2vec')
static_model = StaticModel.from_pretrained('outputs/lm_baseline/model2vec')
embeddings = static_model.encode(['the cat sat on the mat'])  # (1, 256)
```

Only the input side is exported: the output layer, including a separate `output_static_table`, is not part of the `StaticModel`. Save it in a directory of its own: model2vec writes its own `config.json`, which would replace the model's. sentence-transformers loads the same directory as a `StaticEmbedding` module, followed by `Normalize` when `normalize=True` (checked with sentence-transformers 6.3.0 and model2vec 0.11.0).

The `StaticModel` has `vocab_size` rows, one per token id of the tokenizer. The row of token `x` is the vector `x` contributes to the Transformer's input: the input embedding's output for `x` alone (see the table in [architecture.md](architecture.md#language-model)). Its width is the Transformer's `hidden_size` for every `input_embedding`. For `learned` the row is the learned row `W_e[x]`. For the other modes it is a trained projection: `P E[x]` for `static`, `P [E[x]; S[x]]` for `static_small` and `P E'[x]` for `static_init` (the trained copy, then `P`). So even `static` exports something trained, not the static table it was built from.

The Transformer adds the position embeddings (GPT-2) or the position and token-type embeddings and LayerNorm (BERT) after the input embedding, so the rows hold no position. This exports rows only. It is not model2vec's distillation, which embeds each token with the whole Transformer: model2vec's `distill` extra (0.11.0) requires transformers older than 5.4, which staticlm cannot use.

## Learning-rate schedules

Set `lr_scheduler_type`. The shipped default is WSD (warmup, stable, decay):

```yaml
lr_scheduler_type: warmup_stable_decay
warmup_steps: 0.03            # a value below 1 is a fraction of max_steps
lr_scheduler_kwargs:
  num_decay_steps: 3000       # 30% of 10,000 steps; the stable phase is the remainder
  decay_type: linear
  min_lr_ratio: 0.0
```

The decay is linear: the rate falls in a straight line from the peak to `min_lr_ratio` times the peak at the last step. Every shipped config that uses WSD sets `decay_type: linear`. For a cosine decay, set `decay_type: cosine` (or pass `--lr_scheduler_kwargs '{"num_decay_steps": 3000, "decay_type": "cosine", "min_lr_ratio": 0.0}'`); `1-sqrt` is the third shape transformers offers. Do not leave `decay_type` out: transformers then decays with a cosine.

Earlier versions of the shipped configs decayed with a cosine (see the [changelog](https://github.com/iamtatsuki05/staticlm/blob/main/CHANGELOG.md)). Models trained with those configs, and the measured WSD results in [distributed.md](distributed.md#measurements) and [reproduce.md](reproduce.md#results), used the cosine decay.

To switch to transformers' `cosine` schedule, which has no stable phase, change one line and drop the WSD-only arguments:

```yaml
lr_scheduler_type: cosine
lr_scheduler_kwargs: {}
```

or on the command line: `--lr_scheduler_type cosine --lr_scheduler_kwargs '{}'`. `linear`, `constant_with_warmup`, `cosine_with_min_lr` and the other transformers schedules work the same way.

`custom_lr_scheduler: prelim_cosine` reproduces the preliminary experiment: the factor at step `s` is `min(1, (s+1)/warmup) * 0.5 * (1 + cos(pi * s / max_steps))`. Unlike transformers' `cosine`, the cosine starts at step 0 instead of after warmup. `custom_lr_scheduler` replaces `lr_scheduler_type`, so leave `lr_scheduler_type` and `lr_scheduler_kwargs` unset; a non-default `lr_scheduler_type` or a non-empty `lr_scheduler_kwargs` raises an error. To go back to a transformers schedule from `prelim_repro.yaml`, remove its `custom_lr_scheduler` line. A flag cannot set it back to `null`: `--custom_lr_scheduler None` passes the string `None`, which is an error.

## Optimizer

The default is the Trainer's AdamW, which skips weight decay on biases and LayerNorm weights. `config/train/prelim_repro.yaml` matches the preliminary experiment instead: `optim: adamw_torch`, betas (0.9, 0.95), `weight_decay: 0.01` on every parameter (`decay_all_parameters: true`), gradient clipping at 1.0.

`use_muon: true` trains with two optimizers. [Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html) (`torch.optim.Muon`) updates the weight of every `nn.Linear`, and of every `Conv1D` of a GPT-2 Transformer, except the projection to the vocabulary: the attention and MLP matrices, the input projection and the map `lm_head.proj` of every `output_embedding` but `learned`. The optimizer named by `optim` updates the rest: embedding tables, the vocabulary projection, the vocabulary-sized tables of the output layers (`lm_head.small`, `lm_head.rows_table`), recurrent weights, biases and LayerNorm weights. `muon_learning_rate` (default 0.02) and `muon_momentum` (default 0.95) are Muon's; `weight_decay` applies to Muon's matrices and to the other optimizer's decayed parameters. Muon decays a matrix by `1 - muon_learning_rate x weight_decay` per step, so the same `weight_decay` is `muon_learning_rate / learning_rate` times stronger on Muon's matrices than under the other optimizer (20 times with 0.02 and 1e-3). torch scales Muon's rate per matrix by `sqrt(max(1, rows / columns))` of the stored weight; `muon_learning_rate` and the logged value are the rate before that scaling. GPT-2's `Conv1D` stores its matrix transposed (input by output), so its factors differ from those of the research models' `nn.Linear` blocks of the same shape: 1 for the attention's `c_attn` (`sqrt(3)` for `qkv`), 1 for the MLP's first matrix and 2 for its second (2 and 1 for `nn.Linear`). `optim` must be `adamw_torch`, `adamw_torch_fused`, `adafactor` or `sgd`. One schedule scales both learning rates (`reduce_lr_on_plateau` works, but `muon_learning_rate` is then not logged), and checkpoints save and restore both states. It is an error together with `deepspeed`, and a checkpoint cannot be resumed with a different `use_muon` setting.

## Steps that wait for the GPU

The CPU queues the GPU work of the next step while the GPU still runs the current one, unless a step reads a value from the GPU. Two Trainer options read one at every step, so staticlm turns both off:

- `logging_nan_inf_filter` checks every loss for NaN or inf. staticlm sets its default to `false` (the Trainer's is `true`). Training then stops at the next log after a NaN or infinite loss (see [A NaN or infinite loss stops training](#a-nan-or-infinite-loss-stops-training)).
- `include_num_input_tokens_seen` counts the tokens of every batch with `.item()`. The Trainer's default is `no`, and the shipped configs no longer set it. staticlm counts the tokens from the step instead, under the same names. It counts every batch as full, so the partial last batch of each epoch makes the count slightly too large; `dataloader_drop_last: true` makes it exact (see [Token counts](#token-counts)).

Measured on an RTX 3090 with the Trainer, three alternating runs each: 442.5k tokens per second with both on, 450.6k with both off (+1.8%). Losses and weights stay bit-identical. To get the Trainer's behavior back, set `logging_nan_inf_filter: true` or `include_num_input_tokens_seen: true` in the config or as a flag.

## Batch size and memory

The first two settings are the Trainer's own; staticlm only makes the model support checkpointing. The third is staticlm's.

- `gradient_accumulation_steps: k` runs `k` micro-batches of `per_device_train_batch_size` blocks before each optimizer step. The model's loss is a mean over equally long blocks, and the Trainer divides each micro-batch loss by `k`, so accumulating 4 micro-batches of `B/4` gives the same gradient as one batch of `B`. A test checks this on the same blocks with SGD (weights within 1e-7). `max_steps`, `logging_steps`, `save_steps` and the schedule count optimizer steps, not micro-batches.
- `activation_checkpointing: true` (the transformers 5 name; `gradient_checkpointing` is its deprecated alias) recomputes each Transformer layer in the backward pass instead of keeping its activations. The loss and the gradients are the same as without it (a test checks both). The research models need at least one Transformer layer: their `gru` and `lstm` backbones and `num_hidden_layers: 0` raise an error.

- `global_batch_size: N` (a staticlm argument, in place of `per_device_train_batch_size`) fixes the blocks per optimizer step over all processes and sets `per_device_train_batch_size = N / (data-parallel processes x gradient_accumulation_steps)`. It is an error when that does not divide, and when `per_device_train_batch_size` is set to anything but its default (8). See [distributed.md](distributed.md).

Tokens per optimizer step = `per_device_train_batch_size x data-parallel processes x gradient_accumulation_steps x block_size`, which is `global_batch_size x block_size` when `global_batch_size` is set. The data-parallel processes are the processes that read different batches: the world size (1 for a plain `staticlm-train` run, the process count under `torchrun` or `accelerate launch`), divided by `tensor_parallel.autotp_size` under DeepSpeed AutoTP, whose ranks share a batch (AutoTP spans all processes, so that is 1). To keep the shipped 32,768 tokens with less memory on one GPU, use `per_device_train_batch_size: 256` with `gradient_accumulation_steps: 4`, or `global_batch_size: 1024` with `gradient_accumulation_steps: 4`.

## Precision

With `bf16: true` the forward pass runs under bf16 autocast; weights and optimizer state stay float32, and the loss is computed from float32 logits. The `gru` and `lstm` backbones switch autocast off and run in float32. Under `deepspeed` with the shipped `ds_config` files, DeepSpeed's own bf16 mode applies instead and casts the whole model to bfloat16; see [distributed.md](distributed.md#deepspeed).

## Logged metrics

At every `logging_steps`, `StaticLMTrainer.log` adds these to the Trainer's `loss`, `grad_norm` and `learning_rate`. They are added before the Trainer copies the values into `log_history` and passes them to the `report_to` integrations, so every destination gets the same names.

| Name | Meaning |
|---|---|
| `perplexity` | `exp(loss)` |
| `param_norm` | L2 norm of all trained parameters (the frozen static table is left out) |
| `batch_size` | Blocks per optimizer step over all data-parallel processes (the Trainer's total train batch size) |
| `consumed_samples` | Blocks trained on so far: `global_step x batch_size`. Wrong after a resume that changes the batch size, the accumulation steps or the number of processes |
| `optimizer/{variance,variance_sqrt,momentum,weight}_{l2,l1,abs_max}` | Twelve values over every parameter the optimizer holds Adam state for: the L2 norm, the L1 norm and the largest absolute entry of the second-moment estimate (`exp_avg_sq`), its square root, the first-moment estimate (`exp_avg`) and the weights. These are the values llm-jp Megatron-LM logs as `optimizer/...`; W&B shows them as `train/optimizer/...`. Left out for parameters without these states. Under DeepSpeed ZeRO and AutoTP they cover only the part of the parameters this process holds |
| `optimizer/muon_{momentum,weight}_{l2,l1,abs_max}` | With `use_muon`: the same three norms of Muon's momentum buffer and of the matrices Muon updates. The `variance`, `momentum` and `weight` values above then cover only the parameters of the other optimizer |
| `muon_learning_rate` | With `use_muon`: Muon's learning rate at the step of the Trainer's `learning_rate`, which is the other optimizer's. It is the rate before torch's per-matrix scaling by `sqrt(max(1, rows / columns))` |
| `seconds_per_step` | Wall time per optimizer step over the logging interval. Data loading counts; evaluation and checkpoint saving do not. The clock starts at the first step of each launch, so start-up and, on a resume, skipping the batches read before the checkpoint do not count (nor does the data loading of that first step) |
| `samples_per_second` | Blocks per second over the interval, all processes together: the Trainer's total batch (`per_device_train_batch_size x data-parallel processes x gradient_accumulation_steps`) / `seconds_per_step`. AutoTP ranks share a batch, so they count once |
| `tokens_per_second` | Input tokens per second over the interval, all processes together, AutoTP ranks counted once: `samples_per_second x block_size` |
| `num_input_tokens_seen` | Input tokens trained on so far, in every log (evaluation and the final log included). See [Token counts](#token-counts) |
| `max_memory_allocated_gib` | Peak `torch.cuda.max_memory_allocated` on this process's GPU since the previous log. Absent on CPU |
| `eval_perplexity` | `exp(eval_loss)`, logged with each evaluation |

`samples_per_second` and `tokens_per_second` are per interval, unlike the Trainer's `train_tokens_per_second`, which averages from the start of the launch.

### Token counts

Every training block has the same length, `block_size`, so staticlm counts tokens from the step: `num_input_tokens_seen = global_step x batch_size x block_size`. It reads `block_size` from the training dataset's `input_ids` feature, which declares one length for every block (`List(Value('int32'), length=block_size)`, as `staticlm.data.language_modeling` builds it, `streaming` included); a dataset without one length is an error that points to `include_num_input_tokens_seen`. `batch_size` is the Trainer's total train batch size (`per_device_train_batch_size x gradient_accumulation_steps x data-parallel processes`). No step reads the batch or waits for the GPU. staticlm writes this count to `state.num_input_tokens_seen`, so the logs and `trainer_state.json` show the same number. Gradient accumulation and DDP change `batch_size`, not the formula. On a resume the count starts again from the checkpoint's step. Like `consumed_samples`, the count assumes that every launch of a run used the same `batch_size`. `global_batch_size` keeps it fixed when the number of GPUs changes. Under DeepSpeed AutoTP the ranks share one batch, and the count includes that batch once. `accelerator_config.split_batches: true` is an error with this count, because the Trainer's total train batch size then counts each process's share as a whole batch.

The count assumes that every batch is full. The last batch of an epoch holds the blocks left over, fewer than `batch_size`, but is counted as a full one, so the count runs ahead by less than one batch per epoch: under 0.03% with the shipped configs (estimated: they start at most 3 epochs in 10,000 steps or more), but 20% for 40 blocks in batches of 16 trained for 6 steps. For an exact count, set `dataloader_drop_last: true`, which skips that last batch (a test checks the count against the Trainer's), or use the Trainer's own count.

Packed rows (`packing: true`, see [Packing](#packing)) differ in length, so staticlm counts them at their mean: `num_input_tokens_seen = round(global_step x batch_size x mean row length)`, where the mean row length is the tokens of the training rows, padding left out, over their number, computed once when training starts. No step reads the batch. The count of a step is an estimate, since a batch holds rows of other lengths than the mean; over an epoch the errors cancel, apart from the last batch as above. A resume counts from the checkpoint's step again. `include_num_input_tokens_seen: true` counts the padding of each batch too; `non_padding` counts the ids that are not `[PAD]`, since the packed batches hold no `attention_mask`: the tokens of the rows less any `[PAD]` written in the text, which the potion tokenizers also give id 0 (a test checks it over one epoch on a text without one).

staticlm does not use the Trainer's own count because it calls `.item()` after every micro-batch, which makes the CPU wait for the GPU (see [Steps that wait for the GPU](#steps-that-wait-for-the-gpu)). To use the Trainer's count, set `include_num_input_tokens_seen: true` (or `non_padding`). staticlm then does not count, and the Trainer's number fills `num_input_tokens_seen` in the logs and `trainer_state.json`. `tokens_per_second` is then the Trainer's count per second over the interval, and every training log also gets the Trainer's `train_runtime` and `train_tokens_per_second`. Under AutoTP the Trainer's `num_input_tokens_seen` and `train_tokens_per_second` add up the batch of every rank, so they are `autotp_size` times the tokens trained on. staticlm's `tokens_per_second` divides that out.

### A NaN or infinite loss stops training

staticlm sets `logging_nan_inf_filter: false` (the Trainer's default is `true`). A NaN or infinite loss at any step then makes the logged `loss` of that interval NaN or infinite. `StaticLMTrainer.log` passes that log to `log_history` and the trackers, and then raises `RuntimeError`. When checkpoints are saved at logging steps, as in the shipped configs, the run stops before the checkpoint of that step is saved, so `save_total_limit` does not delete the last good checkpoint. A checkpoint saved between two logs can hold NaN weights: with a `save_steps` that is not a multiple of `logging_steps`, or at the last step when `max_steps` is not a multiple of `logging_steps`. A NaN after the last log makes the final `train_loss` NaN, and training stops at that log, before `staticlm-train` saves `final/`. Without fp16's loss scaler, one such step makes the weights NaN, and training could not recover. Resume from the last checkpoint, for example with a lower `learning_rate`.

The check reads the loss that the Trainer already averages at each `logging_steps`, so it adds no wait. It does not catch a loss that grows but stays finite. Watch `loss`, `grad_norm` and the `optimizer/*` norms for that.

With `logging_nan_inf_filter: true`, the Trainer replaces a NaN or infinite step loss with the mean of the earlier steps of the interval, training goes on until `max_steps`, and evaluation leaves NaN or infinite blocks out of `eval_loss`. Once the weights are NaN, every step is NaN, and the logged `loss` is `0.0` (`perplexity` 1.0) while `grad_norm` is NaN. Set it to `true` with fp16 if you want the loss scaler to skip such steps and keep training.

## Saving at chosen steps

With `save_strategy: steps`, the Trainer saves every `save_steps` steps. To save at other steps, such as log-spaced ones early in training, set `control.should_save` in a `TrainerCallback` of your own. Callbacks you add run after the Trainer's rule, so yours decides. The shipped configs keep one checkpoint (`save_total_limit: 1`), so raise the limit to keep the early ones:

```python
from transformers import TrainerCallback

from staticlm.train.arguments import parse_arguments
from staticlm.train.run import build_trainer


class SaveAtSteps(TrainerCallback):
    def __init__(self, steps):
        self.steps = set(steps)

    def on_step_end(self, args, state, control, **kwargs):
        control.should_save = state.global_step in self.steps or state.global_step == state.max_steps


trainer = build_trainer(parse_arguments(['config/train/default.yaml', '--save_total_limit', '100']))
trainer.add_callback(SaveAtSteps([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]))
trainer.train()
```

## Evaluation

`staticlm-eval` scores the first `max_eval_samples` blocks of the validation split (4,000 blocks of 32 tokens of WikiText-103's validation split in the shipped config; all blocks when unset). It cuts the blocks as `staticlm-train` does (see [Data](#data)), with the tokenizer saved with the model. staticlm does not save the training `block_size` and `add_special_tokens` with the model, so state in the evaluation config the values the model was trained with: `add_special_tokens` always (the shipped evaluation configs do), and `block_size` when training set one (both default to the model's `max_position_embeddings`). For example, score with `config/eval/default.yaml` for `config/train/default.yaml`, `config/eval/lm.yaml` for `config/train/lm_baseline.yaml` and `config/eval/lm_fineweb.yaml` for `config/train/lm_baseline_fineweb.yaml`. Every metric is computed per block, and the reported value is the mean over blocks with a 95% bootstrap interval that resamples blocks. The interval comes from `scipy.stats.bootstrap` (percentile method, `bootstrap_samples` resamples, a NumPy generator seeded with `seed`). It draws the same resamples and takes the same percentiles as the prototype's `boot`; a test checks this.

| Metric | Meaning |
|---|---|
| `ce` | Mean token cross-entropy (nats) |
| `ce_q0` ... `ce_q3` | Cross-entropy of the first to last quarter of the positions |
| `ce_noise0.2`, `ce_noise0.5` | Cross-entropy when a random direction of 20% / 50% of the sentence vector's length is added to it |
| `gen_bag_overlap` | Greedy decoding from the true sentence vector: fraction of reference tokens produced, counting repeats |
| `gen_bigram_overlap` | Same for adjacent token pairs |

A language model gets `ce`, from blocks of `block_size` tokens (by default the model's `max_position_embeddings`). For `static_lm`, `logits[:, t]` predicts token `t + 1`, so the first token of each block is not scored. A two-stage model (`span_lm`) whose planner is regressed (`plan: joint` or `detach`, and `planner_only`) also gets the preliminary experiment's plan metrics: `cos_c` and `cos_o`, the cosine between the predicted and the true content and order vectors (mean over spans), and `first_tok_acc`, how often the token whose unit row is closest to the predicted order vector is the span's first token. With `planner_only` there is no `ce`. `config/eval/lm.yaml` scores the blocks of 512 tokens of WikiText-103's validation split in batches of 16 with `max_eval_samples: 480`, as the preliminary experiment did (the split holds 465 such blocks, the old `valid.bin` 466 windows, so all are scored), leaving `noise_ratios` and `greedy` off (both are decoder options and an error for a language model).

For `span_lm` with `plan: joint` or `detach`, the training `loss` (and the logged `perplexity`, which is `exp(loss)`) includes the weighted regression loss, so it is not a cross-entropy; use `staticlm-eval` for `ce`. With `plan: flow` it is the cross-entropy plus the weighted flow-matching loss, and `staticlm-eval`'s `ce` is the cross-entropy given the true span vectors.

### Generation quality

With `evaluator_name_or_path` set, `staticlm-eval` also continues each block and scores the new tokens, as the preliminary experiment's `flow.py` did. The first `prefix_length` tokens are the prompt, the model appends `max_new_tokens` tokens, and the evaluator (a separately trained `static_lm`, 8 layers in the prototype) scores them. `config/eval/lm_generation.yaml` uses 256 blocks, a 256-token prompt and 64 new tokens.

| Metric | Meaning |
|---|---|
| `<label>/nll` | Mean cross-entropy of the new tokens under the evaluator. Lower is not always better: repetitive text scores low |
| `<label>/distinct` | Fraction of distinct tokens among the new tokens; read it next to `nll` |
| `<label>/match_gold` | Fraction of new tokens equal to the reference at the same position |
| `flow<N>/cos_to_gold_code` | Cosine between each sampled span vector and the true vector of the reference span |
| `flow<N>/recode_cos_c`, `recode_cos_o` | Cosine between each sampled vector and the vectors of the span decoded from it (content and order parts) |

The labels are `gold` (the reference continuation; `nll` and `distinct` only), `sample_t<T>` for a `static_lm` sampled at each of `temperatures`, and for a `span_lm` with `plan: flow`, `flow<N>` (span vectors sampled with `N` Euler steps for each of `flow_steps`, each span decoded greedily) and `oracle` (the true span vectors of the reference decoded the same way). While a span is decoded, earlier spans keep the vectors of their own tokens, as in the prototype. The evaluator scores in float32 even with `bf16: true`, as in the prototype. Differences from the prototype: the prototype's labels `flow` and `flow8` are `flow32` and `flow8` here; `distinct` gets a per-block interval (the prototype averaged it per batch of 64), and `cos_to_gold_code` is averaged over spans per block before the bootstrap (the prototype resampled (window, span) pairs; the mean is the same, the interval differs); with `target: content` there is no `recode_cos_o` (the prototype still reported one, computed from the reference's order vector). `temperatures` and `flow_steps` must be distinct, positive values.

### Result schema

```json
{
  "model_name_or_path": "outputs/default/final",
  "dataset_name": "Salesforce/wikitext",
  "dataset_config_name": "wikitext-103-raw-v1",
  "validation_file": null,
  "num_blocks": 4000,
  "block_size": 32,
  "device": "NVIDIA A100-SXM4-40GB",
  "metrics": {
    "ce": {"mean": 2.33, "ci_low": 2.31, "ci_high": 2.35},
    "ce_q0": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
  }
}
```

Every entry in `metrics` has the same three fields. The numbers above only show the shape.
