# Training and evaluation

## Training loop

StaticLMs runs training through `transformers.Trainer` without a custom training loop: checkpointing, resumption, tracker logging (`report_to`), seeding, evaluation intervals, and bf16 mixed precision come from the Trainer. Setting `report_to: wandb` or `report_to: tensorboard` requires the `tracking` extra (`pip install 'staticlms[tracking]'`); see [tracking.md](tracking.md). `StaticLMTrainer` extends `Trainer` in one place:

- `log` adds throughput, input token counts, parameter norms, perplexity, and GPU memory to every log entry, and raises `RuntimeError` if the logged training loss is NaN or infinite. See [Logged metrics](#logged-metrics).

Each optimizer step processes `per_device_train_batch_size x data-parallel processes x gradient_accumulation_steps x block_size` tokens (32,768 tokens with the shipped configs on one GPU; see [Batch size and memory](#batch-size-and-memory)). On multiple GPUs, each process reads its own share of every batch; see [distributed.md](distributed.md).

## Data

`staticlms train` and `staticlms eval` prepare text with the same steps and argument names as `transformers`' `run_clm.py` and `run_mlm.py` (v4.55.0) example scripts (see [configuration.md](configuration.md#where-each-argument-is-described)):

1. `datasets.load_dataset` reads the text from `dataset_name` (and `dataset_config_name`), which can be a Hugging Face Hub ID or a local directory, or from `train_file` and `validation_file` (`.txt` with one text per line; `.csv`, `.json`, `.jsonl`, or `.parquet` reading the `text` column or else the first column). Both local paths and `hf://` paths work. If no validation split is provided, StaticLMs holds out the first `validation_split_percentage` percent (default 5) of the training split for validation.
2. `AutoTokenizer` from `static_model_name_or_path` tokenizes each text and, with `add_special_tokens: true` (the default), adds the tokenizer template's special tokens just like `tokenizer(text)`: `[CLS]` (id 2) before and `[SEP]` (id 3) after each text for `potion` tokenizers, BOS before each text for Llama tokenizers, and none for GPT-2. Setting `append_eos_token: true` also appends the tokenizer's EOS token after every text (see [Where a text ends](#where-a-text-ends)).
3. `group_texts` concatenates tokens within each batch of 1,000 texts and splits them into fixed-length blocks of `block_size` tokens (defaulting to, and capped at, the Transformer's `max_position_embeddings`). A block can span across text boundaries, and any trailing tokens shorter than `block_size` at the end of a 1,000-text batch are dropped.
4. Each epoch, the Trainer reads blocks in a fresh random order determined by `seed`. `num_train_epochs` sets the epoch count; setting `max_steps` overrides `num_train_epochs`, starting a new epoch whenever blocks run out. `max_train_samples` and `max_eval_samples` truncate to the first N blocks.

Stored blocks contain `input_ids` alone. Data collators build `labels` per batch: for causal language models, a copy of `input_ids` (shifted inside the model); for masked language models, the original IDs at masked positions (see [Masked language model](#masked-language-model)).

StaticLMs differs from `run_clm.py` and `run_mlm.py` in several details:

- Empty and whitespace-only texts are skipped. `run_clm.py` tokenizes blank lines as `[CLS] [SEP]` (in WikiText-2's validation split, 1,299 of 3,760 lines are blank).
- `add_special_tokens: false` keeps only the text tokens without inserting boundary tokens such as `[CLS]` and `[SEP]`; the shipped WikiText-103 configs use this setting.
- Stored blocks omit `attention_mask` and `token_type_ids`: every block is full (so `attention_mask` would be all ones), and passing `token_type_ids` to GPT-2 adds a token-type embedding. Unlike `run_clm.py`, which stores `labels` alongside `input_ids` in the cache, StaticLMs creates `labels` in the batch collator so the dataset cache stores each block once.
- `block_size` defaults to the Transformer's `max_position_embeddings` (512 for the shipped language models) and cannot exceed it, whereas `run_clm.py` uses `tokenizer.model_max_length` capped at 1,024.
- Input files may be `.parquet` (such as FineWeb), and combining `dataset_name` with `train_file` or `validation_file` raises an error instead of ignoring the file. `train_file` and `validation_file` load independently, so a training run without evaluation never reads `validation_file`.
- `streaming` requires an explicit validation split (`validation_file` or a dataset with a validation split) and raises an error otherwise. In `run_clm.py`, streaming validation rows are sliced by row index, which each DataLoader worker counts from 0 on its own shard, causing training and standalone evaluation to hold out different rows.
- StaticLMs tokenizes only the splits a run uses: the training split, plus the validation split when `eval_strategy` runs evaluation. `run_clm.py` tokenizes every split in the dataset.
- Blocks are stored as lists of `block_size` `int32` token IDs.

How many trailing tokens are dropped depends on how texts fall into 1,000-text batches (and on `preprocessing_num_workers`, which divides the dataset into contiguous worker shards). On average, each batch drops half a block. Across a FineWeb file of 1,048,581 documents (about 706M tokens), 1,049 batches drop roughly `1,049 x 256 = 270k` tokens, or 0.04% of the file (in a 20,000-document sample, batches dropped an average of 320 tokens).

Earlier versions of StaticLMs concatenated the entire file before splitting (dropping fewer than 512 tokens total) and offered `train_windows: random` to sample windows at uniform random offsets with replacement. Current versions split within 1,000-text batches at multiples of `block_size`, visit each block once per epoch, and no longer accept `train_windows: random`.

### Where a text ends

A causal language model learns when to stop generating only if every training text ends with an explicit end token. `staticlms train` detects that token by inspecting what the tokenizer places around a sample text rather than trusting special-token attribute names, which vary across tokenizers: BERT WordPiece tokenizers have no `eos_token` and end texts with `[SEP]`, GPT-2 defines an `eos_token` without appending it during tokenization, and Llama tokenizers append `eos_token` only when built with `add_eos_token=True`. Mutating `tokenizer.add_eos_token = True` on a Llama tokenizer loaded from `tokenizer.json` rebuilds its post-processor from `add_bos_token` (which defaults to `False` there) and drops the leading BOS token.

| Tokenizer | Tokenized form | End token learned |
|---|---|---|
| BERT WordPiece (`potion`) | `[CLS] text [SEP]` | `[SEP]` |
| Llama built with `add_eos_token=True`, T5 | `<s> text </s>`, `text </s>` | `</s>` |
| Default GPT-2 or Llama | `text`, `<s> text` | none (rejected; see below) |
| GPT-2 or Llama with `append_eos_token: true` | `text <eos>`, `<s> text </s>` | tokenizer EOS |

When `add_special_tokens: true` is active and tokenized texts end without a boundary token, `staticlms train` stops before reading data and lists the valid options: set `append_eos_token: true` to append the tokenizer's EOS after every text; for tokenizers where setting `tokenizer.add_eos_token = True` preserves any start token (such as GPT-2), re-save the tokenizer with that flag enabled; or set `add_special_tokens: false` to train without an end token (generation will then run until `max_new_tokens`). StaticLMs rejects `append_eos_token: true` when the tokenizer defines no EOS token (`potion` tokenizers) or when `add_special_tokens: true` already appends a trailing token. When `append_eos_token: true` is set, StaticLMs records it in `token_blocks.json` (for token block directories) and in `train_sources` metadata; when `false`, the field is omitted so directories stay compatible with earlier versions.

### Cache and offline nodes

Both `datasets.map` stages (tokenization and block grouping) write Arrow files into `HF_DATASETS_CACHE` (default `~/.cache/huggingface/datasets`). Subsequent runs with the same input data, tokenizer, `add_special_tokens`, and `block_size` reuse the cached blocks instead of re-tokenizing unless you pass `overwrite_cache: true`. The first run also caches raw-to-Arrow conversions and Hub dataset downloads there. Measured on 20,000 FineWeb documents, the raw text column uses 4.6 bytes/token, tokenized texts use 4.0 bytes/token, and grouped `int32` blocks use 4.0 bytes/token; a 706M-token FineWeb shard therefore requires about 9 GB of cache space on top of the 2.15 GB Parquet download. Single-process tokenization of that shard takes about 5 minutes on an Apple M-series laptop (6 s on the 13.7M-token sample), and `preprocessing_num_workers` parallelizes across CPU cores. Point `HF_DATASETS_CACHE` at node-local or scratch storage rather than a shared filesystem:

```bash
export HF_DATASETS_CACHE=/local/scratch/$USER/hf_datasets
```

On compute nodes without internet access, either point `train_file` and `validation_file` at local files, or populate `HF_DATASETS_CACHE` on a login node with internet access (via one run or `datasets.load_dataset(name, config)`) and export `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` on the compute node. Static embedding models (`static_model_name_or_path` and, if set, `output_static_model_name_or_path`) load from the Hugging Face Hub cache (`HF_HOME`) the same way: pre-download them into the same `HF_HOME` with `hf download minishlab/potion-base-8M` (adding `--revision` if `static_model_revision` is pinned). Setting `streaming: true` tokenizes text on the fly without writing to `HF_DATASETS_CACHE`; training then reads blocks in file order, requires `max_steps`, and re-tokenizes on every run. `examples/config/eval/lm_fineweb.yaml` uses `streaming: true` to score the first 4,033 blocks of a held-out file without caching the full shard.

StaticLMs no longer reads `.bin` token files produced by the removed `staticlm-prepare` tool from earlier versions. Pass the original corpus instead: `dataset_name: Salesforce/wikitext`, `dataset_config_name: wikitext-103-raw-v1`, and `add_special_tokens: false` in place of `wikitext103_potion8m`, or `train_file` and `validation_file` pointing to the FineWeb Parquet files in place of `fineweb_potion8m` (see `examples/config/train/lm_baseline_fineweb.yaml`). Only the first 1,000-text batch produces identical block boundaries; later blocks shift because each 1,000-text batch drops its trailing remainder. Validation scores measured on legacy `.bin` files are therefore not bit-identical to scores on the current pipeline, so evaluate all models in a comparison with the same pipeline. Because CLI data arguments select files and splits rather than document index ranges, `max_eval_samples: 4033` in `examples/config/eval/lm_fineweb.yaml` matches the legacy `valid` split (first 3,000 validation documents), whereas the legacy `test` slice (documents 3,000 to 6,000) has no direct CLI flag.

### Token block directories

`staticlms tokenize` pre-tokenizes a text file into fixed-length blocks once and writes a directory that `staticlms train` and `staticlms eval` can memory-map in place of raw text:

```bash
staticlms tokenize examples/config/tokenize/fineweb.yaml        # data/token_blocks/fineweb_000
staticlms tokenize examples/config/tokenize/fineweb.yaml \
  --text_file hf://datasets/HuggingFaceFW/fineweb/sample/10BT/007_00000.parquet \
  --output_dir data/token_blocks/fineweb_007
staticlms train examples/config/train/lm_baseline_fineweb_blocks.yaml
```

The blocks match steps 1 to 3 above over the full file for the same `static_model_name_or_path`, `block_size`, `add_special_tokens`, `append_eos_token`, `keep_linebreaks`, and `preprocessing_num_workers`. Unlike `train_file` without `validation_file` (which holds out 5% for validation), a token block directory always contains the entire input file. `staticlms tokenize` writes an Arrow dataset (`datasets.Dataset.save_to_disk`) with a single `input_ids` column stored in the narrowest unsigned integer type that fits the vocabulary (`uint16` for the 29,528 tokens of `potion` tokenizers), followed by `token_blocks.json` recording the source path, static model, vocabulary size, vocabulary SHA-256 hash, tokenization flags, and block count. On the first 19,990 documents of FineWeb's `000_00000.parquet` (26,726 blocks of 512 tokens, 13.7M tokens), the output directory uses 2.0 bytes/token compared with 12.6 bytes/token left in `HF_DATASETS_CACHE` when training from raw text.

Intermediate `datasets` Arrow files (14.6 bytes/token on that sample) plus tokenizer and `hf://` file downloads (`cache_dir/hub`) go into `cache_dir` (pre-populate `cache_dir/hub` before running on an offline node). `staticlms tokenize` never writes to `HF_DATASETS_CACHE` or `HF_HOME`, leaving only the final dataset in `output_dir` (which must be empty or nonexistent). Place `cache_dir` on fast local scratch storage and delete it once tokenization finishes.

`train_blocks` and `validation_blocks` accept one or more directories, memory-mapping and concatenating them in order. Token IDs decode back to standard Python ints, producing identical batches to raw-text training. `max_train_samples` and `max_eval_samples` slice the leading blocks of the concatenated dataset, and `staticlms eval` records `validation_blocks` in its output JSON.

- Raw-text and packing arguments (`dataset_name`, `dataset_config_name`, `train_file`, `validation_file`, `validation_split_percentage`, `keep_linebreaks`, `streaming`, `preprocessing_num_workers`, `overwrite_cache`, and `packing`) are rejected alongside `train_blocks` or `validation_blocks`: packing requires unsplit documents, and streaming would redundantly re-read memory-mapped data.
- Training with `train_blocks` and in-training evaluation (`eval_strategy`) requires `validation_blocks`.
- Startup validation stops before training or scoring if `token_blocks.json` is missing, if the stored row count disagrees with `token_blocks.json`, or if the vocabulary tokens, `block_size`, `add_special_tokens`, or `append_eos_token` differ from the current run. Because vocabulary matching checks token strings rather than post-processor templates, rebuild the directory if you change template behavior (such as saving a tokenizer with `add_eos_token=True`). Leaving `block_size` unset defaults to `max_position_embeddings`, so pass `block_size` explicitly when reading shorter blocks.
- Startup validation also checks that no read block contains an out-of-range token ID (covering the slice kept by `max_train_samples` when unverified).
- Scanning every block on startup is slow over network storage: across 74 directories totaling 45.2B tokens at `block_size: 512` (84 GiB on a network volume), scanning took 286 s cold and 10 s cached, on top of 152 s cold and 8 s cached to open the Arrow files. To avoid startup scans, `staticlms tokenize` scans the written blocks once and records the maximum token ID alongside each Arrow file's byte size and nanosecond mtime in `token_blocks_verified.json`. Subsequent runs validate all blocks in the directory instantly from that file. If any Arrow file's size or mtime changes, or if `token_blocks_verified.json` is unreadable, startup stops and prints the command to re-verify: copies that preserve nanosecond mtimes (`cp -a`, or `rsync -a` 3.1+) keep verification valid, whereas `cp -r` invalidates it. For directories created by earlier versions, call `staticlms.data.verify_token_blocks(directory)` to generate `token_blocks_verified.json`; without it, StaticLMs falls back to scanning blocks at startup.
- Opening an Arrow dataset reads the header of every record batch. `save_to_disk` defaults to 1,000-row batches (1,392 batches for a 1.39M-block FineWeb shard), taking 2.55 s cold per directory over network storage versus 0.05 s with 100,000-row batches. `staticlms tokenize` therefore rewrites Arrow files into 100,000-row batches (`BATCH_ROWS`) before writing `token_blocks_verified.json`. For directories from earlier versions, `staticlms.data.compact_token_blocks(directory)` performs the same rewrite without changing rows, renaming old files to `<name>.uncompacted` and returning their paths (on NFS, overwriting via rename unlinks open files on other nodes, so delete `.uncompacted` files only after active readers finish). Compaction updates `token_blocks_verified.json` per file when valid, or verifies the directory at the end otherwise.

Setting `join_token_blocks: true` lets `train_blocks` and `validation_blocks` assemble longer blocks on the fly without re-tokenizing (`train_sources` always splits raw text at `block_size` and rejects joined directories). When `block_size` is an integer multiple `k` of the stored block length (for example `block_size: 2048` over 512-token directories), StaticLMs concatenates `k` consecutive stored blocks from the memory map on demand. A directory of `n` stored blocks yields `n // k` joined blocks without crossing directory boundaries, and `max_train_samples` / `max_eval_samples` count joined blocks. Startup stops if `block_size` is not a multiple of the stored block size or if directories mix block sizes; without `join_token_blocks: true`, shorter directories are rejected with an error stating the required multiplier `k`.

Joined blocks match contiguous token spans except where a joined block straddles the end of a 1,000-text tokenization batch (or `preprocessing_num_workers` shard). Within the first 1,000-text batch, joined blocks match blocks cut directly at `block_size`. Later batches shift because splitting directly at `block_size` drops up to `block_size - 1` trailing tokens per batch, whereas pre-tokenized blocks dropped fewer than one stored block (retaining up to `k - 1` extra stored blocks per batch). Where pre-tokenization dropped the tail of a batch's final text (including `[SEP]`), a joined block spanning that batch boundary transitions from a truncated text straight into `[CLS]` of the next batch's first text. At most one joined block per 1,000-text batch crosses such a boundary: on FineWeb (about 1,300 blocks of 512 per batch), at most 1 in ~330 joined 2,048-token blocks is affected. Because of this boundary difference, do not mix joined-block runs and directly tokenized `block_size` runs in a comparison. Both `Trainer` and `evaluate_language_model` accept joined blocks; the `span_lm` model in `research/` rejects them.

Tokenizing multiple files separately also differs slightly from tokenizing all files in a single run, because each file drops its own final batch remainder and `preprocessing_num_workers` shards within each file rather than across the combined corpus. Keep one preparation method across compared runs.

### Reading sources while training

`train_sources` streams and mixes training data on the fly without storing pre-tokenized datasets in full. Each entry `NAME=PATH[,PATH...]` lists local or remote Parquet files (such as `hf://datasets/HuggingFaceFW/fineweb/sample/100BT/*.parquet`, with globs expanded in sorted order) and/or token block directories, read sequentially. Background worker processes (`source_workers`, defaulting to usable CPUs minus 1) tokenize 1,000-row units using steps 1 to 3 above, producing identical blocks to `staticlms tokenize` on files without blank rows. A prefetch thread assembles blocks into a bounded queue ahead of the training loop while downloading up to two remote files ahead into `source_cache_dir` (a temporary directory by default) and deleting each file after reading it.

```yaml
train_sources:
  - web=hf://datasets/HuggingFaceFW/fineweb/sample/100BT/*.parquet
  - books=data/token_blocks/books
train_source_weights: [3, 1]      # 3 blocks of web, then 1 of books, in every 4
max_train_samples: 1000000        # blocks; max_steps follows from it
dataloader_num_workers: 0         # the sources run processes of their own
```

- Shuffling order: StaticLMs shuffles blocks across windows of 16 consecutive units (1,000 Parquet rows or 1,024 directory blocks per unit) using `data_seed` (or `seed` if unset). Setting `max_train_samples` reads the exact prefix of blocks required from each source, matching the block set read by `max_train_samples` on pre-tokenized directories (and ensuring a larger budget is a superset of a smaller one), though in windowed-shuffle order rather than a global shuffle.
- Source mixing: sources interleave deterministically in cycles of `sum(train_source_weights)` blocks containing `train_source_weights[i]` blocks from source `i`. Every training log records `source_tokens/<name>` (cumulative tokens read per source). `source_exhausted` controls what happens when a source runs dry: `error` (default) stops training, while `repeat` restarts the source with a fresh permutation.
- Checkpoint resumption: resuming jumps directly to the block after the checkpoint step without re-reading earlier blocks (setting the Trainer's `ignore_data_skip`) and restores RNG state after prefetching the initial batches, matching the Trainer's own data-skipping RNG order. StaticLMs saves per-unit block counts and `data_sources.json` under `<output_dir>/data_sources`, rejecting resumes whose sources or settings changed.
- Network resilience: failed downloads retry for up to one hour, logging each attempt; if the training loop waits five minutes for data, it logs a warning every five minutes. Because `data_sources.json` records paths rather than file hashes, pin commit hashes in remote `hf://` URLs (`hf://datasets/<repo>@<commit>/...`) so resumed runs read identical files.
- Scaling to many sources: setting `source_download: false` streams Parquet row groups directly over the network per unit without local disk downloads, allowing mixtures of ~100 sources without scratch space. Each worker keeps only the parsed Parquet footer of each source's active file (~10 MB for a FineWeb shard), so RAM scales with the number of sources rather than file count. Because each source prefetches two windows ahead, set `source_window_units: 1` for large mixtures (startup latency and memory scale with `sources x window`). Network read failures also retry for up to an hour. In `research/tools/`, `fineweb_crawls.py` generates size-weighted FineWeb crawl configs and `research/tools/stream_rate.py` benchmarks CPU-only streaming throughput.
- Excluding held-out documents: `source_exclude_ids` points to a text file of document IDs (one per line) to filter out matching Parquet `id` rows before tokenization (token block directories have no `id` column and are read in full). StaticLMs stores a hash of the ID list to reject mismatched resumes, logs cumulative matched IDs as `source_excluded/<name>` (including prefetched units, giving an upper bound on excluded documents encountered), and writes matched IDs to `<output_dir>/data_sources/<name>.excluded.txt`. Parquet `id` values must be strings matching the exact format in the file (for example `<urn:uuid:...>` in FineWeb); if `source_excluded/<name>` stays 0, check the ID format.
- Multi-GPU: only rank 0 reads `train_sources` and dispatches slices to other ranks via `accelerate`'s `dispatch_batches: true` (default); `dispatch_batches: false` and DeepSpeed AutoTP are rejected.

Every training log on any data path also reports `data_wait_share`, the fraction of step wall time that the Python loop spent waiting for the next batch. Because CUDA kernels queued from earlier steps can continue executing during a host wait, `data_wait_share` is an upper bound on GPU idle time: a high value with high GPU utilization is benign, whereas a high value alongside low GPU utilization indicates a data bottleneck.

### Packing

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/packing-dark.svg">
    <img alt="Three texts of 6, 5, and 4 tokens plus 1 padding token packed into one 16-token row. document_ids identifies each token's text (-1 for padding), and position_ids restarts at 0 for each text. Block-diagonal attention masks keep tokens from attending across text boundaries, with lower-triangular blocks for a causal Transformer (GPT-2) and full blocks for a bidirectional Transformer (BERT)." src="../../_static/brand/diagrams/packing-light.svg" width="830">
  </picture>
</p>

Setting `packing: true` packs complete documents into rows up to `block_size` and restricts attention so tokens never attend across document boundaries. Packing requires `trl` 1.19 or later (`pip install 'staticlms[packing]'`) and a `static_lm` model whose Transformer uses full-sequence attention in every layer (such as GPT-2 or BERT). Models with local or sliding-window attention (such as ModernBERT's `local_attention` or `sliding_window`, even when `sliding_window >= block_size`) are rejected before tokenization; disable packing or set `global_attn_every_n_layers: 1` in ModernBERT's `text_config`. Both causal and masked language modeling support packing:

```bash
staticlms train examples/config/train/lm_baseline_fineweb_packed.yaml   # causal language model on FineWeb
staticlms train examples/config/train/mlm_static_fineweb_packed.yaml    # masked language model on FineWeb
staticlms train examples/config/train/lm_baseline.yaml --packing true
```

1. After step 2 tokenizes each text, `trl.data_utils.pack_dataset` replaces step 3 by packing each 1,000-text batch into rows of at most `block_size` tokens using best-fit decreasing (BFD). Each packed row stores `input_ids` and `seq_lengths` (the length of each packed text). One input row counts as one text (a full document in FineWeb, or a single paragraph/heading line in WikiText). Because BFD places longer texts first, `max_train_samples` and `max_eval_samples` select rows containing the longest texts from the initial batches rather than documents in corpus order.
2. `packing_strategy: bfd_split` (default) splits any text longer than `block_size` into `block_size`-token chunks plus a trailing remainder and packs each chunk as an independent segment: positions reset to 0, chunks do not attend to earlier chunks, only the first chunk carries `[CLS]`, and only the final chunk carries `[SEP]`. With `packing_mask_document_starts: true`, the first token of every chunk is masked out of the causal loss. By contrast, `bfd` keeps only the first chunk and discards the rest (`trl`'s `wrapped` strategy matches `packing: false`). Each run logs dropped-token counts and row fill ratios. At `block_size: 512` on the first 20,000 FineWeb training documents (with `[CLS]` and `[SEP]`), `bfd` drops 48.1% of tokens (6.58M of 13.70M) at 99.2% fill, whereas `bfd_split` retains 100% of tokens across 26,821 rows at 99.7% fill (compared with 26,737 un-packed blocks). On WikiText-2 validation (`add_special_tokens: false`), where no line exceeds 512 tokens, neither strategy drops tokens and fill reaches 99.6%.
3. Batch collators pad rows to the longest row in the batch and pass `document_ids`, a `(B, T)` integer tensor marking each token's segment index within its row (`-1` on padding). Inside `StaticLMModel.forward`, StaticLMs builds per-segment `position_ids` restarting at 0 and a `(B, 1, T, T)` additive attention mask on the target device (`0` for allowed positions, dtype minimum elsewhere). Tokens attend only within their own segment: bidirectionally when `text_config` sets `is_causal: false` or when no attention module sets `is_causal: true` (such as BERT), and causally otherwise (such as GPT-2). Contiguous runs of one ID form one segment (if the same ID reappears non-contiguously, it starts a new segment, and padding forms its own isolated segment). `transformers` forwards the 4D mask directly to attention. Unit tests verify on GPT-2 and BERT under both `sdpa` and `eager` (in float32, bf16 autocast, and bf16 weights) that a packed text's logits are invariant to neighboring texts in the same row and match standalone evaluation within `1e-5` in float32.
4. For causal language models, `labels` copy `input_ids` with `-100` at padding positions and, when `packing_mask_document_starts: true` (default), at the first token of every segment so the preceding segment's final token is never trained to predict the start of an unrelated document. Batch loss averages over all unmasked target tokens, weighting each segment by its scored token count (verified by tests against standalone evaluation). For masked language models, masking works as in unpacked training (see [Masked language model](#masked-language-model)), and padding is never selected for masking.

Document boundaries pass through `document_ids`, which only `StaticLMModel` accepts (rejecting calls that combine `document_ids` with `attention_mask`, `position_ids`, or KV caching; `generate` rejects `document_ids` as unused). Passing `document_ids` directly to a raw `transformers` backbone would drop the unrecognized keyword without warning and allow cross-document attention, so StaticLMs' packed collators require `static_lm` models. StaticLMs' design adapts [MIREI](https://github.com/iamtatsuki05/MIREI) (MIT License), which passes resetting `position_ids` with KV caching disabled so `transformers` decoders infer a block-diagonal mask; however, `transformers` encoders never infer masks from `position_ids`, and decoders skip that inference whenever `use_cache` is left on (as GPT-2 does by default during training). Explicit `document_ids` avoid relying on cache flags.

Per batch, the collator transfers only `B x T` integer IDs (1.5 MiB in 9 ms on one CPU thread for 128 rows of 512 tokens, vs. 130 MiB and 74 ms when constructing 4D masks on CPU) and builds the `B x T x T` mask on the accelerator during `forward`. `staticlms train` sets `remove_unused_columns: false` so `seq_lengths` reaches the collator, and logged token counts use actual non-padding row lengths (see [Token counts](#token-counts)).

Because packed `eval_loss` and `staticlms eval` `ce` score every document from position 0 without cross-document context, their values are not directly comparable to fixed-block `ce` (where tokens attend across document boundaries); compare packed runs only against other packed runs. With `packing: true`, `staticlms eval` computes each row's mean cross-entropy over scored tokens and reports the unweighted mean and bootstrap interval across rows (rows containing only single-token segments have no scored tokens and are excluded from metrics and `num_blocks`). Output JSON includes `packing_strategy` and `packing_mask_document_starts`. Continuation generation (`evaluator_name_or_path`) and `streaming` are both rejected with packing; pass `--packing true --streaming false` when evaluating with `examples/config/eval/lm_fineweb.yaml`.

GPU throughput, memory usage, DDP, and DeepSpeed have not yet been benchmarked with `packing: true`.

## Masked language model

Setting `mlm: true` trains a masked language model (`StaticLMForMaskedLM` for `static_lm`; see [architecture.md](../conceptual/architecture.md#masked-language-model)) instead of a causal language model, using the argument names of `transformers`' `run_mlm.py`:

```bash
staticlms train examples/config/train/mlm_static.yaml
staticlms train examples/config/train/mlm_static.yaml --mlm_probability 0.3 --text_config_overrides num_hidden_layers=4
```

Data blocks are prepared the same way as for causal language modeling. Per batch, `DataCollatorForLanguageModeling(tokenizer, mlm=True, mlm_probability=...)` selects `mlm_probability` (default 0.15) of non-special tokens, replaces 80% of selected positions with `[MASK]`, replaces 10% with a random token, leaves 10% unchanged, and sets `labels` at unselected positions to `-100`. Because blocks omit `special_tokens_mask`, the collator queries the tokenizer's special-token IDs directly and never masks `[CLS]`, `[SEP]`, `[PAD]`, `[UNK]`, or `[MASK]`. By contrast, `run_mlm.py` reuses the tokenizer's `special_tokens_mask`, which only marks template-inserted `[CLS]` and `[SEP]` and can mask literal `[UNK]` tokens (107 of 243,578 tokens in WikiText-2 validation) or `[MASK]` strings in the text. Because masks are resampled dynamically on every pass (including evaluation), evaluating the same checkpoint twice produces slight variations. During training, `StaticLMTrainer` generates masks from a per-micro-batch RNG seeded by `(seed, global_step, micro_batch, dp_rank)` so resumed runs draw identical masks even when DataLoader workers prefetch batches. Masked language model checkpoints saved by earlier StaticLMs versions without deterministic mask seeding are rejected on resume. Logged `perplexity` is `exp(loss)` over masked positions rather than autoregressive perplexity, and `staticlms eval` (which scores causal language models) rejects masked language model checkpoints at startup. Setting `mlm_probability` to any value other than 0.15 without `mlm: true` raises an error.

`examples/config/train/mlm_static.yaml` trains a 1-layer BERT backbone of width 256 (`examples/config/model/mlm_static.json`) on the frozen static table (`input_embedding: static`) with the same width, block length, token budget, and LR schedule as `lm_static.yaml`. Its BERT config sets `hidden_dropout_prob: 0.0`, `attention_probs_dropout_prob: 0.0` (matching the causal LM configs rather than BERT's 0.1 default), and `type_vocab_size: 1` (since StaticLMs omits `token_type_ids`, BERT always uses row 0 of its token-type table and a second row would never receive gradients).

Setting `score_masked_only: true` in the model config (or `--config_overrides score_masked_only=true`) runs the MLM head transform and vocabulary projection only on masked positions during training: loss and gradients are unchanged, while the vocabulary projection (often the largest cost in small models) runs on `mlm_probability` of tokens instead of every token. In training mode with `labels`, forward returns `(N, V)` masked-position logits rather than `(B, T, V)`; in eval mode (`Trainer.predict` or evaluation) or without `labels`, it returns full `(B, T, V)` logits.

### Use as a sentence encoder

The trained encoder body of `StaticLMForMaskedLM` works directly as a [sentence-transformers](https://sbert.net) backbone. Because `staticlms train` saves the tokenizer alongside the checkpoint and sentence-transformers' `Transformer` module loads via `AutoModel`, you only need `import staticlms` (without `trust_remote_code`):

```python
import staticlms  # registers static_lm with the Auto classes
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

# Loads the trained StaticLMModel through AutoModel. max_seq_length is the max_position_embeddings of
# examples/config/model/mlm_static.json: sentence-transformers reads its limit from the tokenizer, not the model.
body = Transformer('outputs/mlm_static', max_seq_length=512)
encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')])
embeddings = encoder.encode(['the cat sat on the mat', 'a dog barked'])  # (2, 256)
encoder.save('outputs/mlm_static/sentence_encoder')  # SentenceTransformer(that directory) loads it again
```

When `AutoModel` loads the encoder body from an MLM checkpoint, `transformers` logs the MLM prediction head weights (`transform.*`, `lm_head.*`) as unexpected keys while loading the body in full. Mean pooling excludes padding tokens and bidirectional attention masks out padding, so sentences get identical embeddings alone and in padded batches. Install `sentence-transformers` separately (verified with 6.3.0; tests skip when it is not installed). StaticLMs does not include contrastive fine-tuning built-ins yet.

See [examples/train_masked_lm.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/train_masked_lm.py) for end-to-end MLM training plus encoder export, and [examples/evaluate_embeddings.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/evaluate_embeddings.py) for STS-B evaluation.

### Fine-tune on a classification task

`StaticLMForSequenceClassification` attaches a classification/regression head to a trained encoder body: mean pooling over non-padding tokens (`classifier_pooling: mean`, default) or first-token pooling (`cls`), dropout (`classifier_dropout`, default 0.0), and a single linear projection. Setting `num_labels=1` runs regression with MSE loss (as on STS-B); `num_labels > 1` runs multi-class cross-entropy. `AutoModelForSequenceClassification` loads the pretrained body from an MLM directory and initializes the classifier head at random (`transformers` reports `transform.*` and `lm_head.*` as unexpected keys and the classifier as newly initialized). Pass sentence pairs concatenated by the tokenizer (`[CLS] A [SEP] B [SEP]`); StaticLMs ignores `token_type_ids`.

```python
import staticlms  # registers static_lm with the Auto classes
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained('outputs/mlm_static', num_labels=2, classifier_dropout=0.1)
tokenizer = AutoTokenizer.from_pretrained('outputs/mlm_static')
batch = tokenizer(['a fine film', 'a dull film'], padding=True, return_tensors='pt')
logits = model(**batch).logits  # (2, 2); train it with transformers.Trainer like any classifier
```

### Export the token rows to model2vec

`to_static_model(tokenizer, normalize=False)` exports the token-level input representations of any `static_lm` model (`StaticLMModel`, `StaticLMForCausalLM`, or `StaticLMForMaskedLM`) as a [model2vec](https://github.com/MinishLab/model2vec) `StaticModel`, which embeds text by averaging token rows without running a Transformer. Install the `model2vec` extra first (`pip install 'staticlms[model2vec]'`):

```python
import staticlms  # registers static_lm with the Auto classes
from model2vec import StaticModel
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained('outputs/lm_baseline')
tokenizer = AutoTokenizer.from_pretrained('outputs/lm_baseline')
model.to_static_model(tokenizer, normalize=True).save_pretrained('outputs/lm_baseline/model2vec')
static_model = StaticModel.from_pretrained('outputs/lm_baseline/model2vec')
embeddings = static_model.encode(['the cat sat on the mat'])  # (1, 256)
```

See [examples/export_model2vec.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/export_model2vec.py) for a standalone export script.

Export includes only the input embedding module; output-head parameters (including `output_static_table`) are omitted. Always save into a dedicated subdirectory because `model2vec` writes its own `config.json`, which would overwrite the StaticLM checkpoint's `config.json`. `sentence-transformers` can also load the exported directory as a `StaticEmbedding` module (followed by `Normalize` when `normalize=True`; verified with `sentence-transformers` 6.3.0 and `model2vec` 0.11.0).

The exported `StaticModel` has `vocab_size` rows of width `hidden_size`, one per tokenizer ID. Row `x` equals the input embedding module's output vector for token `x` (see [architecture.md](../conceptual/architecture.md#language-model)): `W_e[x]` for `learned`, `P E[x]` for `static`, `P [E[x]; S[x]]` for `static_small`, and `P E'[x]` for `static_init`. Even under `input_embedding: static`, the exported table reflects the learned projection `P` rather than the raw frozen table `E`.

Because the Transformer adds positional embeddings (GPT-2) or positional/token-type embeddings plus LayerNorm (BERT) after the input embedding module, exported rows contain no positional component. This method exports input rows directly rather than running `model2vec` distillation through the full Transformer (`model2vec[distill]` 0.11.0 pins `transformers < 5.4`, which conflicts with StaticLMs).

## Learning-rate schedules

Configure the schedule with `lr_scheduler_type`. StaticLMs defaults to `warmup_stable_decay` (WSD) instead of the Trainer's `linear` schedule. When `lr_scheduler_kwargs` is omitted, StaticLMs warms up over `warmup_steps` (default 0), holds the peak rate constant, and decays linearly to 0 over the final 30% of training steps. The shipped configs specify the full schedule explicitly:

```yaml
lr_scheduler_type: warmup_stable_decay
warmup_steps: 0.03            # a value below 1 is a fraction of max_steps
lr_scheduler_kwargs:
  num_decay_steps: 3000       # 30% of 10,000 steps (0.3 says the same); the stable phase is the remainder
  decay_type: linear
  min_lr_ratio: 0.0
```

`num_decay_steps` accepts either an integer step count or a float below 1 representing a fraction of total training steps. Under `decay_type: linear`, the learning rate decreases linearly from the peak to `min_lr_ratio * learning_rate` at the final step. If `lr_scheduler_kwargs` omits `num_decay_steps` or `decay_type`, StaticLMs supplies `num_decay_steps: 0.3` and `decay_type: linear` (upstream `transformers` requires `num_decay_steps` and defaults to `cosine`). For cosine or `1 - sqrt(progress)` decay, set `decay_type: cosine` or `decay_type: 1-sqrt` (for example `--lr_scheduler_kwargs '{"num_decay_steps": 3000, "decay_type": "cosine", "min_lr_ratio": 0.0}'`).

Earlier versions of the shipped configs used `decay_type: cosine` (see [CHANGELOG.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/CHANGELOG.md)), including the WSD benchmarks recorded in [research/README.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README.md).

To switch to a standard `transformers` schedule without WSD's stable phase (such as `cosine`, `linear`, `constant_with_warmup`, or `cosine_with_min_lr`), clear the WSD-specific `lr_scheduler_kwargs`:

```yaml
lr_scheduler_type: cosine
lr_scheduler_kwargs: {}
```

On the command line, pass `--lr_scheduler_type cosine --lr_scheduler_kwargs '{}'`.

## Optimizer

By default, StaticLMs uses the Trainer's AdamW optimizer, which excludes biases and LayerNorm weights from weight decay. To apply weight decay to every parameter instead, use `decay_all_parameters` in the `research/` training script (see [research/README.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README.md#configuration)).

Setting `use_muon: true` pairs two optimizers. [Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html) (`torch.optim.Muon`) updates all 2D `nn.Linear` weights and GPT-2 `Conv1D` weights except vocabulary-sized projections: specifically, attention and MLP matrices, the input projection, and `lm_head.proj` under every `output_embedding` mode other than `learned` and `tied`. The secondary optimizer selected by `optim` (`adamw_torch`, `adamw_torch_fused`, `adafactor`, or `sgd`) updates everything else: embedding tables, vocabulary projections, vocabulary-sized output tables (`lm_head.small`, `lm_head.rows_table`), recurrent weights, biases, and LayerNorm parameters. `muon_learning_rate` (default `1e-3`) and `muon_momentum` (default `0.95`) configure Muon using PyTorch's defaults, while `weight_decay` applies to both Muon matrices and decayed secondary-optimizer parameters. Because Muon multiplies weights by `1 - muon_learning_rate * weight_decay` each step, the effective decay per step on Muon matrices is `muon_learning_rate / learning_rate` times stronger than under the secondary optimizer (20x stronger when `muon_learning_rate: 0.02` and `learning_rate: 1e-3`). PyTorch scales Muon's update per matrix by `sqrt(max(1, out_features / in_features))`; both `muon_learning_rate` and the logged metric report the base unscaled rate. Because GPT-2's `Conv1D` stores weights transposed (`in_features x out_features`), StaticLMs applies the equivalent `nn.Linear` scaling factors (`sqrt(3)` for `c_attn`, `1` for attention `c_proj`, `2` for MLP `c_fc`, and `1` for MLP `c_proj` at the default 4x expansion). One LR schedule scales both optimizers (`reduce_lr_on_plateau` is supported, though `muon_learning_rate` is then omitted from logs), and checkpoints save and restore both optimizer states. Combining `use_muon` with `deepspeed` or changing `use_muon` when resuming from a checkpoint raises an error.

### Learning rate per component

`learning_rate_multipliers` scales the learning rate of named model components relative to the base schedule: `learning_rate_multipliers: {input: 3}` in YAML or `--learning_rate_multipliers '{"input": 3}'` on the CLI. Every `static_lm` model defines `input` (`model.input_embedding`), `body` (`model.text_model`), and `output` (`lm_head`, plus `transform` on `StaticLMForMaskedLM`, or `classifier` on `StaticLMForSequenceClassification`). When output weights are tied to the input layer, the shared table lives in `input`, leaving only any output bias in `output`. If the backbone config specifies per-layer block types, StaticLMs also exposes `<body.kind>` sub-components (such as `body.conv` and `body.full_attention` on `lfm2`), covering each block's norms and MLP while leaving the final model norm under `body` alone. Each parameter matches the most specific key provided, so `{body: 0.5, body.conv: 2}` trains `conv` blocks at 2x and remaining `body` parameters at 0.5x. Unknown component names raise an error listing valid names when building the Trainer.

Multipliers scale parameter-group peak rates directly, composing with all schedules (including `cosine_with_min_lr` floors and `warmup_stable_decay` decay phases), weight-decay splitting, and `use_muon` (scaling a component's Muon matrices by `muon_learning_rate * multiplier`). Logged `learning_rate` and `muon_learning_rate` report unscaled base rates. Because group ordering depends only on the model and multipliers, checkpoint resumption preserves parameter groups and restores saved group rates. `optim` must be one of `adamw_torch`, `adamw_torch_fused`, `adafactor`, or `sgd`.

Model classes declare component prefixes in their `components` mapping, and backbones expose layer kinds via `BODY_LAYER_KINDS` in `staticlms.models.static_lm.modeling_static_lm`, the backbone class's `layer_kinds_attr` (for example `MixerBody.layer_kinds_attr = 'mixers'`), or `config.layer_types`.

## Steps that wait for the GPU

During normal training, the CPU enqueues upcoming CUDA kernels asynchronously while the GPU executes the current step, unless host code reads a tensor value back from the GPU. Two `Trainer` options trigger host-device synchronization on every step, so the shipped training configs disable both:

- `logging_nan_inf_filter` checks every step's loss for NaN or infinity. It defaults to `true` (matching `Trainer`), while the shipped training configs set `false` so NaN/infinite losses are caught at `logging_steps` instead (see [A NaN or infinite loss stops training](#a-nan-or-infinite-loss-stops-training)).
- `include_num_input_tokens_seen` calls `.item()` on every batch to count tokens. It defaults to `no`; StaticLMs instead accumulates token counts in a device tensor and reads the total only on logging or checkpoint steps under the same metric names (see [Token counts](#token-counts)).

On an RTX 3090 (three interleaved runs per setting), disabling both raised throughput from 442.5k to 450.6k tokens/s (+1.8%) with bit-identical losses and weights. Set `logging_nan_inf_filter: true` or `include_num_input_tokens_seen: true` if you want the upstream `Trainer` behavior.

## Batch size and memory

The first two options below come from `transformers.Trainer` (with model-level checkpointing support in StaticLMs); the third is specific to StaticLMs:

- `gradient_accumulation_steps: k` accumulates gradients across `k` micro-batches of `per_device_train_batch_size` blocks per optimizer step. Because block losses average over equal-length blocks and the Trainer divides each micro-batch loss by `k`, accumulating 4 micro-batches of `B/4` produces the same gradient as a single batch of `B` (verified within `1e-7` under SGD). `max_steps`, `logging_steps`, `save_steps`, and LR schedules count optimizer steps rather than micro-batches.
- `activation_checkpointing: true` (the `transformers` 5 name; `gradient_checkpointing` is its deprecated alias) recomputes Transformer layer activations during the backward pass instead of storing them, preserving identical losses and gradients. Passing `activation_checkpointing_kwargs: {every_n_layers: 2}` checkpoints every second layer, saving roughly 55% of the activation memory saved by full checkpointing (measured on CPU at `4 x 256` and `8 x 512`). Activation checkpointing applies only to Transformer layers; in small models, peak backward memory is often dominated by the vocabulary cross-entropy logits (`~4 bytes x tokens x vocab_size`, or 484 MB for `8 x 512` tokens across 29,528 tokens), which activation checkpointing does not shrink.
- `global_batch_size: N` replaces `per_device_train_batch_size`, fixing total blocks per optimizer step across all processes via `per_device_train_batch_size = N / (data-parallel processes x gradient_accumulation_steps)`. StaticLMs raises an error if `N` is not divisible or if `per_device_train_batch_size` is changed from its default of 8 (see [distributed.md](distributed.md)). `accelerator_config.split_batches: true` is rejected under all batch settings because `global_batch_size`, `batch_size`, `consumed_samples`, and `samples_per_second` treat `per_device_train_batch_size` as the per-process batch size.

Tokens per optimizer step equal `per_device_train_batch_size x data-parallel processes x gradient_accumulation_steps x block_size` (or `global_batch_size x block_size` when `global_batch_size` is set), where data-parallel processes equal `WORLD_SIZE` (1 without a launcher, or the process count under `torchrun` / `accelerate launch`). To keep the shipped 32,768-token step budget on one GPU with lower memory, set `per_device_train_batch_size: 16` (or `global_batch_size: 64`) with `gradient_accumulation_steps: 4`.

## Precision

With `bf16: true`, forward runs under `bfloat16` autocast while master weights, optimizer states, and cross-entropy loss computation stay in `float32`. During training, the model omits logits from its return value (`return_logits=False`) so `accelerate` does not upcast the full `(B, T, V)` logit tensor to `float32`; evaluation and generation still return logits. When using `deepspeed` with the shipped `ds_config` JSONs, DeepSpeed's native `bf16` mode casts the entire model to `bfloat16` instead; see [distributed.md](distributed.md#deepspeed).

## Attention kernel

PyTorch's `scaled_dot_product_attention` (SDPA) dispatches to its FlashAttention kernel on GPU in `bf16` only when no explicit attention mask tensor is passed. Fixed-length un-packed blocks have no padding and no KV cache, so causal decoders only need `is_causal=True` and bidirectional encoders need no mask at all. When a Transformer uses the default `sdpa` implementation, StaticLMs substitutes `staticlms_sdpa`, which omits the explicit mask on un-padded, un-packed batches without a cache. By contrast, upstream `sdpa` under `torch_compile: true` constructs a causal mask tensor (because `transformers` cannot inspect traced `position_ids` to rule out packed sequences), forcing SDPA onto its slower memory-efficient kernel; for the same reason, `BlockMaskedLMCollator` drops the all-ones `attention_mask` on MLM blocks. Batches with padding, packed `document_ids`, a KV cache, or sliding-window / hybrid layer types (`sliding_window`, or `layer_types` outside `full_attention` and `conv`) retain their masks. Outputs and gradients match masked SDPA (verified by unit tests; within `1e-6` over 50 `float32` steps, and drifting by a few thousandths in `bf16` over 200 steps due to kernel rounding). On an RTX PRO 6000 Blackwell (`bf16`, `torch_compile: true`, 128 blocks of 512 tokens, median of three interleaved runs), `staticlms_sdpa` reduced step time by 4.6%, 9.7%, and 13.1% on Llama-style backbones of widths 128/320/768 (2/5/12 layers) and by 2.4%, 7.8%, and 5.7% on LFM2 backbones, within 0.06 GiB of peak memory. Startup logs `attention: {'attn_implementation': ..., 'full_blocks_without_mask': ...}` (and records `staticlm_attention` in W&B config). To verify kernel dispatch with `torch.profiler`, look for `aten::_scaled_dot_product_flash_attention` vs. `aten::_scaled_dot_product_efficient_attention`.

### FlashAttention 2

PyTorch's SDPA flash kernel bundles FlashAttention 2 (`torch/include/ATen/native/transformers/cuda/flash_attn/flash_api.h` in torch 2.15; `pytorch_flash::flash_fwd_kernel` in CUDA profiles), so the default `sdpa` setting already runs FlashAttention 2 on full blocks without extra dependencies. Setting `attn_implementation: flash_attention_2` (in a `staticlms train` config or `from_pretrained(..., attn_implementation='flash_attention_2')`) uses the standalone `flash-attn` package via `transformers` instead. StaticLMs raises an error rather than falling back to another kernel if `flash-attn` is not installed (the error names the package and the `flash-attn` extra), if the backbone class lacks `flash_attention_2` support (such as custom recurrent or mixer backbones in `research/`), or if packed rows or 4D attention masks are used (use `sdpa` or `eager` for those). Llama, LFM2, GPT-2, EuroBERT, ModernBERT, and BERT backbones support `flash_attention_2` in `bf16` or `fp16` (`bf16: true`). Because prebuilt `flash-attn` wheels do not cover every PyTorch and CUDA combination, `pip install 'staticlms[flash-attn]' --no-build-isolation` compiles from source using `nvcc` (on PyTorch 2.15 + CUDA 13.2, `flash-attn` 2.8.3.post2 required C++20 and 27 minutes on 4 cores for head dim 64 alone). At context length 2,048 (32 sequences/step, Llama widths 128/320/768, `bf16`, `torch_compile: true`, median of three interleaved runs), `flash_attention_2` was 0.9%, 0.5%, and 1.8% faster than `sdpa` on an A100 PCIe 40GB and 0.2%, 0.5%, and 0.6% faster on an RTX PRO 6000 Blackwell at identical peak memory, running the same underlying FA2 tile kernels with 0.002 to 0.003 average loss drift over 200 steps, no more than splitting each batch into two accumulated halves changes the loss. `flash-attn` does not run in float32, so the two cannot be compared in float32. Because the standalone package saves under 2% and requires CUDA source builds, `sdpa` remains the default.

## Logged metrics

At every `logging_steps`, `StaticLMTrainer.log` appends the metrics below to the Trainer's `loss`, `grad_norm`, and `learning_rate` before writing `log_history` and dispatching to `report_to` trackers:

| Name | Meaning |
|---|---|
| `perplexity` | `exp(loss)` |
| `param_norm` | L2 norm across all trainable parameters (excluding frozen static tables) |
| `batch_size` | Total blocks per optimizer step across all data-parallel processes |
| `consumed_samples` | Cumulative blocks trained (`global_step x batch_size`); inaccurate if resumed with a different batch size, accumulation count, or process count |
| `optimizer/{variance,variance_sqrt,momentum,weight}_{l2,l1,abs_max}` | Twelve norms (L2, L1, max abs) over Adam second-moment (`exp_avg_sq`), its square root, first-moment (`exp_avg`), and parameter weights, matching llm-jp Megatron-LM's `optimizer/...` convention (shown as `train/optimizer/...` in W&B). Parameters without Adam state are excluded; under DeepSpeed ZeRO, norms cover only rank-local shards |
| `optimizer/muon_{momentum,weight}_{l2,l1,abs_max}` | With `use_muon`: L2, L1, and max-abs norms of Muon momentum buffers and Muon-updated matrices (the Adam norms above then cover only the secondary optimizer's parameters) |
| `muon_learning_rate` | With `use_muon`: unscaled base Muon learning rate at the current step (before per-layer `sqrt(max(1, out / in))` scaling) |
| `seconds_per_step` | Wall time per optimizer step over the logging interval, including data loading and excluding evaluation, checkpointing, startup (including the first step's data load), and initial resume batch-skipping |
| `samples_per_second` | Total blocks/s across all processes over the interval (`batch_size / seconds_per_step`) |
| `tokens_per_second` | Total non-padding input tokens/s across all processes over the interval |
| `num_input_tokens_seen` | Cumulative non-padding input tokens trained so far, included on training, evaluation, and final logs (see [Token counts](#token-counts)) |
| `max_memory_allocated_gib` | Peak `torch.cuda.max_memory_allocated` on the local GPU since the previous log (omitted on CPU) |
| `eval_perplexity` | `exp(eval_loss)`, logged at each evaluation |

Unlike the Trainer's `train_tokens_per_second` (which averages from the start of the launch), `samples_per_second` and `tokens_per_second` measure the most recent logging interval.

### Token counts

StaticLMs counts non-padding input tokens per batch: excluding tokens masked out by `attention_mask` or trailing pad positions in packed rows (`packing: true`; see [Packing](#packing)), and counting all tokens on full unmasked blocks. Full block steps therefore add `batch_size x block_size` tokens per step, partial final epoch batches count actual blocks, and arbitrary variable-length `datasets` datasets are supported.

Each micro-batch increments a device-resident counter tensor without host synchronization. StaticLMs reads and zeroes the counter only when logging or saving a checkpoint, adding the delta into `state.num_input_tokens_seen` so logs, `trainer_state.json`, and resumed runs stay aligned. Under DDP or DeepSpeed ZeRO, an all-reduce sums per-process counts across ranks and divides by tensor-, context-, and sequence-parallel group sizes (matching `transformers`). Tokens from an in-progress step are counted once `optimizer.step()` completes, so mid-step JIT checkpoints (`enable_jit_checkpoint`) exclude the unfinished step and count it upon replay. Because reading the counter performs a collective all-reduce, custom code calling `trainer.log` must invoke it on all ranks simultaneously.

Setting `include_num_input_tokens_seen: true` switches back to the Trainer's per-step `.item()` counter (which includes padding; `non_padding` counts token IDs unequal to `pad_token_id`, subtracting any literal `[PAD]` tokens in the text on packed batches where `attention_mask` is absent). When enabled, StaticLMs disables its own counter and logs the Trainer's `num_input_tokens_seen`, `train_runtime`, and `train_tokens_per_second`, while computing interval `tokens_per_second` from the Trainer's count.

### A NaN or infinite loss stops training

With `logging_nan_inf_filter: false` (used in all shipped training configs; upstream default is `true`), any NaN or infinite step loss makes the interval average `loss` NaN or infinite. `StaticLMTrainer.log` records that entry in `log_history` and trackers before raising `RuntimeError`. When `save_steps` is a multiple of `logging_steps` (as in the shipped configs), `RuntimeError` aborts before saving a corrupted checkpoint, preserving the last good checkpoint under `save_total_limit`. Checkpoints written between logs (when `save_steps` is not a multiple of `logging_steps`, or at the final step when `max_steps` is not a multiple of `logging_steps`) can contain NaN weights, while a NaN after the last `logging_steps` interval aborts at the final training log before saving the final model. Without fp16 dynamic loss scaling, a single NaN update corrupts model weights permanently; resume from the latest valid checkpoint with a lower `learning_rate`.

Because this check inspects the interval loss already synchronized at `logging_steps`, it adds zero per-step GPU waits. Finite loss spikes must still be monitored via `loss`, `grad_norm`, and `optimizer/*` norms.

With `logging_nan_inf_filter: true` (the default), the Trainer replaces NaN/infinite step losses with the mean of earlier steps in the window (logging `0.0` loss and `1.0` perplexity once every step turns NaN while `grad_norm` stays NaN) and continues to `max_steps`, while filtering NaN/infinite blocks out of `eval_loss`. Keep `logging_nan_inf_filter: true` when using `fp16` so GradScaler can skip overflowed steps without aborting.

## Saving and sharing

`staticlms train` saves the final model at the root of `output_dir` alongside `checkpoint-*` subdirectories: `config.json`, `generation_config.json`, `model.safetensors`, the tokenizer, and a `README.md` model card. Setting `push_to_hub: true` uploads `output_dir` to `hub_model_id` when training finishes.

- Training writes the tokenizer's `pad_token_id` (`[PAD]`, id 0 for `potion`) into both `config.json` and `generation_config.json` so `generate` and `pipeline` pick it up without alignment warnings. For causal language models whose training texts end with a boundary token ([Where a text ends](#where-a-text-ends)), `staticlms train` sets `generation_config.eos_token_id` to that token (`[SEP]`, id 3 for `potion`) so `generate` stops at text boundaries; with `add_special_tokens: false` and no `append_eos_token`, StaticLMs leaves it unset (though `Trainer` still copies `tokenizer.eos_token_id` if defined).
- Calling `save_pretrained` writes a basic `README.md` model card (except inside `checkpoint-*` directories), while `StaticLMTrainer.create_model_card` (called by `staticlms train` and `Trainer.push_to_hub`) writes an enriched card containing training hyperparameters (`learning_rate`, batch size, steps, optimizer, LR schedule, `bf16`) and final training/evaluation losses (or best-checkpoint evaluation loss under `load_best_model_at_end`). Auto-generated cards begin with an identifying HTML comment; deleting that comment or writing your own `README.md` prevents local `save_pretrained` (with `push_to_hub=False`) and `Trainer` (including resumed runs) from overwriting it. Re-saving a loaded model into the same directory via `model.save_pretrained` overwrites an auto-generated Trainer card with the basic card.
- Card code snippets use `hub_model_id` if configured or `<hub id or directory>` otherwise, and title the card after the final path component of the target directory. Local filesystem paths are never written to card metadata: local datasets and static models are omitted from YAML frontmatter, and local static tables are recorded by SHA-256 hash alone.
- YAML metadata sets `library_name: staticlms`, `pipeline_tag` (`text-generation`, `fill-mask`, `text-classification`, or `feature-extraction`), and `base_model` (when the static table came from the Hub), and reports both trainable parameter count (`num_parameters()`) and total stored tensor elements (including frozen static tables, matching the Hub's size badge).
- Setting `library_name: staticlms` affects Hugging Face Hub behavior in three ways: the Hub web UI hides its default "Use this model" widget until `staticlms` is registered in the Hub's library list; calling `pipeline(model=id)` without a task name fails with `"This model is meant to be used with staticlms"` whereas `pipeline('text-generation', model=id)` works; and `AutoModel` requires `import staticlms` beforehand. Generated cards therefore open with `pip install` and `import staticlms`. Hub download counts track `config.json` fetches as usual.
- Trainer Hub pushes (both final `push_to_hub` and mid-training `hub_strategy` modes `every_save`, `checkpoint`, and `all_checkpoints`) upload `output_dir` while excluding `checkpoint-*`, `_`-prefixed names, `runs/`, `wandb/` (and `.wandb/`), and `training_args.bin`, which remain on local disk. Uploaded checkpoints also omit `training_args.bin` and can be resumed directly. `runs/` (default TensorBoard log path, containing machine hostnames in filenames) and `wandb/` (created inside `output_dir` when `WANDB_DIR` or CWD points there; see [Experiment tracking](tracking.md)) are skipped unless redirected elsewhere (such as a custom `TENSORBOARD_LOGGING_DIR` inside `output_dir`). `training_args.bin` is excluded because it serializes raw `output_dir` paths and any CLI `--hub_token`. Under `checkpoint` or `all_checkpoints`, `trainer_state.json` records `best_model_checkpoint` using `output_dir` as written when `metric_for_best_model` is set, so pass a relative `output_dir` and supply tokens via `HF_TOKEN` (verified on `transformers` 5.24 that remaining root files expose no hostname, username, or home path). To publish logs or `training_args.bin` intentionally, call `HfApi().upload_folder(repo_id=..., folder_path='out/runs', path_in_repo='runs')`.
- Because Hub pushes only add or overwrite files, any `runs/`, `wandb/`, or `training_args.bin` uploaded by older StaticLMs versions remain in the repo until removed from the default branch's latest revision (including uploaded checkpoints; pass `revision` for another branch) with `HfApi().delete_files(repo_id=..., delete_patterns=['runs/*', 'wandb/*', '.wandb/*', '*training_args.bin'])` (and remain in git history unless squashed via `HfApi().super_squash_history(repo_id=...)`, which is irreversible).
- `model.push_to_hub(repo_id)` and `model.save_pretrained(directory, push_to_hub=True, repo_id=...)` upload `save_pretrained`'s basic card only if the repository's default branch has no `README.md` (even when pushing to another `revision`); if any card already exists (Trainer-generated or hand-written), `transformers` preserves it and only merges `model_tags` (`staticlms` plus custom `tags`). After `save_pretrained(directory, push_to_hub=True, ...)`, `directory/README.md` is always replaced with the uploaded or remote card, overwriting any custom local `README.md`. Delete the remote `README.md` first if you want a fresh basic card.
- Trainer pushes upload the Trainer card when the remote repository's default branch has no card or has an auto-generated StaticLMs card (upgrading a basic card or refreshing results from an earlier run), re-checking the default branch before every push that would upload a card, and skip `README.md` with a single log message whenever the remote card lacks the StaticLMs HTML comment (or with a warning if offline). Across both push paths, hand-edited remote cards without the HTML comment are never overwritten, and StaticLMs cards are only replaced by richer Trainer cards.

## Saving at chosen steps

Under `save_strategy: steps`, the Trainer checkpoints every `save_steps` steps. To checkpoint on an arbitrary schedule (such as log-spaced early steps), set `control.should_save` in a custom `TrainerCallback` (user callbacks run after the Trainer's default step rule and override it), and raise `save_total_limit` above the shipped default of `1`:

```python
from transformers import TrainerCallback

from staticlms.cli.arguments import parse_arguments
from staticlms.cli.train import build_trainer


class SaveAtSteps(TrainerCallback):
    def __init__(self, steps):
        self.steps = set(steps)

    def on_step_end(self, args, state, control, **kwargs):
        control.should_save = state.global_step in self.steps or state.global_step == state.max_steps


trainer = build_trainer(parse_arguments(['examples/config/train/lm_static.yaml', '--save_total_limit', '100']))
trainer.add_callback(SaveAtSteps([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]))
trainer.train()
```

## Evaluation

`staticlms eval` scores the first `max_eval_samples` blocks of the validation split (up to 480 blocks of 512 tokens on WikiText-103 validation in `examples/config/eval/lm.yaml`, or the entire split when unset), tokenizing and grouping blocks with the saved tokenizer just like `staticlms train` (see [Data](#data)). Because `config.json` does not record training `block_size` or `add_special_tokens`, specify the training values in your evaluation config (`add_special_tokens` always, as in the shipped eval configs, and `block_size` whenever training overrode `max_position_embeddings`); for example, pair `examples/config/eval/lm.yaml` with `examples/config/train/lm_baseline.yaml` and `examples/config/eval/lm_fineweb.yaml` with `examples/config/train/lm_baseline_fineweb.yaml`. Every metric is evaluated per block and reported as the block mean with a 95% bootstrap confidence interval (`2.5`th and `97.5`th `numpy.percentile` across `bootstrap_samples` block resamples drawn from a NumPy RNG seeded with `seed`).

| Metric | Meaning |
|---|---|
| `ce` | Mean token cross-entropy in nats |

Causal language models report `ce` over blocks of `block_size` tokens (default `max_position_embeddings`). Because `logits[:, t]` predicts token `t + 1`, token 0 of each block is not scored. `examples/config/eval/lm.yaml` evaluates 512-token blocks of WikiText-103 validation in batches of 16 with `max_eval_samples: 480` (scoring all 465 blocks in the split). Metrics for the experimental models in `research/` are documented in [research/README.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README.md#configuration).

### Generation quality

When `evaluator_name_or_path` points to a separately trained reference `static_lm` checkpoint, `staticlms eval` also generates continuations from each block and scores the generated tokens with that evaluator. For each block, the first `prefix_length` tokens serve as the prompt and the evaluated model generates `max_new_tokens` tokens. Sampling ignores `eos_token_id` (such as `[SEP]` when trained with `add_special_tokens: true`) because the ground-truth continuation in a fixed-length block can continue across text boundaries; every sample has `max_new_tokens` tokens. `examples/config/eval/lm_generation.yaml` evaluates 256 blocks with a 256-token prompt and 64 generated tokens.

| Metric | Meaning |
|---|---|
| `<label>/nll` | Mean cross-entropy of generated tokens under the evaluator (read alongside `distinct`, as repetitive loops can score low) |
| `<label>/distinct` | Share of unique token IDs among generated tokens |
| `<label>/match_gold` | Share of generated tokens matching the reference continuation at the same position |

`<label>` is `gold` for the ground-truth block continuation (`nll` and `distinct` only) and `sample_t<T>` for continuations sampled at each temperature `T` in `temperatures`. The evaluator always runs in `float32` even when `bf16: true` is set, and `distinct` reports a block-level bootstrap interval like the other metrics. Values in `temperatures` must be distinct and positive.

### Through a generation backend

Setting `backend: torch` or `backend: onnx` scores blocks step by step on CPU through `StaticLMGenerator` with KV caching and adds `decode_step_ms` (mean and bootstrap interval across batches for one decode step) alongside `ce`. ONNX runtime options can be passed on the CLI or config as well; see [Measure a backend from the command line](generation.md#measure-a-backend-from-the-command-line).

### Result schema

```json
{
  "model_name_or_path": "outputs/lm_baseline",
  "dataset_name": "Salesforce/wikitext",
  "dataset_config_name": "wikitext-103-raw-v1",
  "validation_file": null,
  "num_blocks": 465,
  "block_size": 512,
  "device": "NVIDIA A100-SXM4-40GB",
  "staticlm_version": "0.1.0",
  "metrics": {
    "ce": {"mean": 2.33, "ci_low": 2.31, "ci_high": 2.35}
  }
}
```

Every metric entry contains `mean`, `ci_low`, and `ci_high` (values above are illustrative). Passing `validation_blocks` adds `validation_blocks` after `validation_file`, and passing `backend` adds `backend`, `backend_settings`, `backend_batch_size`, and `backend_num_threads` after `metrics`. The Pydantic schema is `staticlms.evaluation.EvaluationResult` (`EvaluationResult.model_json_schema()`).

### From Python

`staticlms.evaluation.evaluate_language_model(model, blocks)` evaluates a loaded model on rows containing `input_ids` (a list of dicts or a `datasets.Dataset`) and returns an `EvaluationResult` (omitting CLI-only dataset path fields `dataset_name`, `dataset_config_name`, `validation_file`, `validation_blocks`, and `packing_strategy`). The snippet below reproduces `examples/config/eval/lm.yaml`:

```python
from itertools import chain

from transformers import AutoTokenizer

from staticlms import StaticLMForCausalLM
from staticlms.data import DataArguments, first_blocks, load_raw_dataset, tokenize_into_blocks
from staticlms.data_collator import PackedCausalLMCollator
from staticlms.evaluation import causal_lm_metrics, distinct_ratio, evaluate_language_model

model = StaticLMForCausalLM.from_pretrained('outputs/lm_baseline')
tokenizer = AutoTokenizer.from_pretrained('outputs/lm_baseline')
data_args = DataArguments(
    dataset_name='Salesforce/wikitext', dataset_config_name='wikitext-103-raw-v1', add_special_tokens=False
)
raw = load_raw_dataset(data_args, 'validation')
blocks = first_blocks(tokenize_into_blocks(raw, tokenizer, 512, data_args), 480)
result = evaluate_language_model(model, blocks)
print(result.metrics['ce'])  # {'mean': ..., 'ci_low': ..., 'ci_high': ...}


# Further metrics, here next to the cross-entropy: yield (name, one value per block) pairs.
def ce_and_distinct(input_ids):
    return chain(causal_lm_metrics(model, input_ids), [('distinct', distinct_ratio(input_ids))])


result = evaluate_language_model(model, blocks, metrics=ce_and_distinct)

# Packed rows need the collator that marks each row's texts.
packed_args = DataArguments(
    dataset_name='Salesforce/wikitext',
    dataset_config_name='wikitext-103-raw-v1',
    add_special_tokens=False,
    packing=True,
)
rows = tokenize_into_blocks(load_raw_dataset(packed_args, 'validation'), tokenizer, 512, packed_args)
result = evaluate_language_model(model, rows, data_collator=PackedCausalLMCollator(tokenizer))
```

Unpacked blocks must all share the same length, while packed rows require `data_collator=PackedCausalLMCollator(tokenizer)`. Passing the same `seed` (`seed=42` by default in `staticlms eval`, whereas `evaluate_language_model` defaults to `seed=0`) on the same device matches `staticlms eval` output; wrap the call in `torch.autocast(dtype=torch.bfloat16)` on CUDA to match `bf16: true`. On packed rows, `result.block_size` records the longest evaluated row rather than the configured `block_size`.
