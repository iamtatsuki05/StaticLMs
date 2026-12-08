# Fast generation on a CPU

`StaticLMGenerator` generates token IDs from a saved `StaticLMForCausalLM` checkpoint on a selectable inference backend (`'torch'` or `'onnx'`). On a CPU, the `'onnx'` backend runs an exported ONNX graph in ONNX Runtime, cutting per-token decode time compared with PyTorch while matching PyTorch's greedy token choices on float32 checkpoints.

```python
import numpy as np
from transformers import AutoTokenizer

from staticlms import StaticLMGenerator
from staticlms.special_tokens import prompt_start_ids

tokenizer = AutoTokenizer.from_pretrained('path/to/model')
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx')
# As the training texts began: the start token the model records ([CLS] for potion trained with special tokens,
# none without), then the prompt, without the [SEP] the tokenizer would put after it.
start = prompt_start_ids(generator.config, tokenizer, add_start_token=None)
ids = np.array([[*start, *tokenizer('The weather is', add_special_tokens=False)['input_ids']]])
print(tokenizer.batch_decode(generator.generate(ids, max_new_tokens=64)))
```

`generate` returns a NumPy array containing the prompt followed by the generated token IDs, matching the shape of the tensor returned by `StaticLMForCausalLM.generate`.

[examples/generate_onnx.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/generate_onnx.py) exports a saved checkpoint, runs one prompt through both backends, and prints their latencies and whether their generated tokens match.

## Text in, text out, and your own text processing

Use `StaticLMTextGenerator` when you want string inputs and string outputs instead of token ID arrays. It pairs `StaticLMGenerator` with the tokenizer and supports two optional string hooks: `preprocess(prompt)` transforms each prompt string before tokenization, and `postprocess(prompt, completion)` transforms each decoded completion using the original prompt as context. `staticlms serve` routes HTTP requests through this same class (see [Serving over HTTP](serving.md#process-the-text)).

Because model2vec checkpoints such as `potion` use an uncased WordPiece tokenizer, the tokenizer lower-cases input text and the language model generates lower-case text. The example below wraps each prompt in a template with `preprocess` and capitalizes sentence starts with `postprocess`:

```python
import re

from staticlms import StaticLMTextGenerator


def as_question(prompt: str) -> str:
    """Put the prompt into the template the model reads."""
    return f'question: {prompt} answer:'


def sentence_case(prompt: str, completion: str) -> str:
    """Capitalize the first letter of each sentence of the completion, including one that starts right after the
    prompt."""
    text = re.sub(r'(^|[.!?]\s+)([a-z])', lambda match: match[1] + match[2].upper(), prompt + completion)
    return text[len(prompt) :]


text_generator = StaticLMTextGenerator.from_pretrained(
    'path/to/model', backend='onnx', preprocess=as_question, postprocess=sentence_case
)
print(text_generator(['What is the capital of France?'], max_new_tokens=32))
```

For each prompt, `StaticLMTextGenerator` runs these steps in order:

1. Calls `preprocess(prompt)` if provided, then tokenizes the result without special tokens (applying the tokenizer's normalizer, which lower-cases text on uncased tokenizers).
2. Prepends the start token used during training (`[CLS]` for `potion` trained with `add_special_tokens: true`, BOS for a Llama tokenizer, or nothing for `add_special_tokens: false`), without appending an end token.
3. Generates continuation tokens up to `max_new_tokens` or `eos_token_id`, grouping prompts of equal token length into one batch as on the HTTP server.
4. Decodes the generated tokens (with `skip_special_tokens=True`) as the suffix added to the decoded prompt so WordPiece spacing and subword joins stay intact, then passes `(prompt, completion)` through `postprocess` if provided.

Calling `text_generator(prompts, ...)` returns one completion string per prompt, excluding the prompt itself, and accepts all decoding arguments of `generate` (`do_sample`, `temperature`, `top_k`, `top_p`, `eos_token_id`, `seed`). Without `preprocess` and `postprocess`, the returned strings match the manual `AutoTokenizer` and `StaticLMGenerator.generate` call at the top of this page. Both hooks must take and return `str`; returning any other type raises `TypeError` naming the function.

`staticlms train` records the training start token in `config.json` as `text_start_token_id` (`null` when training texts had no leading special token), and `StaticLMTextGenerator` and `staticlms serve` read it from there. Pass `add_start_token=True` or `False` (`--add_start_token true` or `false` on `staticlms serve`) to override `text_start_token_id`. Checkpoints without `text_start_token_id` (such as models trained before that field existed, with `python -m staticlms_research.train`, or saved directly from `StaticLMTrainer` in Python) raise an error until you pass `add_start_token=True` (for `add_special_tokens: true`, including this project's FineWeb models) or `False` (for `add_special_tokens: false`). Token-ID methods (`StaticLMGenerator.generate` and `model.generate`) consume the IDs you pass without adding a start token.

Keep four scope limits in mind for `preprocess` and `postprocess`:

- The tokenizer's own normalizer and decoder still run unchanged; if `preprocess` adds capital letters, an uncased tokenizer still lower-cases them before the model sees the tokens.
- Truncating a string inside `postprocess` does not stop token generation early; the backend still generates tokens until `eos_token_id` or `max_new_tokens`.
- Checkpoints do not save `preprocess` or `postprocess`; pass them each time you load `StaticLMTextGenerator`.
- `staticlms eval` scores token IDs without decoding text, so text hooks never run there (decoding, postprocessing, and re-tokenizing would lower-case text again and alter the scored token count). Only the research package's external-judge evaluation runs `postprocess` via `python -m staticlms_research.gen_eval score ... --postprocess module:function`, which also accepts `staticlms.truecasing:restore_case` (see `research/README.md`; rule-based `sentence_case` lowered human-reference scores on that judge, and `restore_case` has not been measured with it). Do not compare evaluation scores computed with `postprocess` against scores computed without it.

### Restore capital letters

You can restore capital letters in lower-case completions in two ways, trading memory for proper-noun coverage:

- Rule-based functions like `sentence_case` above (plus a rule mapping standalone `i` to `I`) require no extra packages and add almost zero latency.
- `staticlms.truecasing.restore_case` uses the statistical truecaser from the [truecase](https://pypi.org/project/truecase/) package (`pip install 'staticlms[truecase]'`, verified with `truecase` 0.0.14 and `nltk` 3.10.4) to capitalize names and acronyms in addition to sentence starts. **The first call to `restore_case` (or startup argument validation on `staticlms serve`) loads the statistical model into memory for the life of the process, using about 520 MB of RAM and 0.9 s** (more memory than most language models in this library).

```python
from staticlms.truecasing import restore_case

text_generator = StaticLMTextGenerator.from_pretrained('path/to/model', backend='onnx', postprocess=restore_case)
```

Case-restoration accuracy on 300 documents from FineWeb validation file 007 (about 120,000 words) round-tripped through the `potion-base-8M` tokenizer to match raw model output (lower-case, accents stripped, WordPiece spacing). A word counts as right when its casing matches the original document. Latency is measured per 1,000 words on one thread of an Apple M1 Max:

| Processor | All words | Sentence starts (6,665) | Names and other capitalized words (11,725) | Acronyms (1,293) | "I" (982) | Lower-case words left lower (99,404) | ms per 1,000 words |
|---|---|---|---|---|---|---|---|
| none | 82.9% | 9.2% | 0% | 0% | 0% | 100% | 0 |
| rules: sentence starts and `i` → `I` | 88.0% | 88.3% | 0% | 0% | 100% | 99.98% | 1.5 |
| `restore_case` | 90.9% | 89.6% | 34.0% | 27.1% | 100% | 98.9% | 16.8 |

At 16.8 ms per 1,000 words (with 1.2 to 1.4 tokens per word), `restore_case` adds about 1.2 to 1.7% overhead relative to a 1 ms/token decode step. It modifies letter case only. It capitalizes the first word of each sentence, and capitalizes the first word of a completion only when the prompt is empty or ends a sentence (`.`, `!`, or `?`, excluding the listed abbreviations and decimal points below); otherwise it uses the prompt's trailing word as context for the completion's opening words. `staticlms serve` calls `restore_case` from multiple worker threads in parallel, which is thread-safe (verified under concurrent test calls) because `TrueCaser.get_true_case_from_tokens` performs read-only frequency lookups.

Limitations of `restore_case`:

- Out-of-vocabulary words unseen during truecaser training stay lower-case (even if capitalized in the input), as do proper names that match common lower-case words in context.
- Accents stripped by the tokenizer stay stripped (`zurich`, not `Zürich`).
- Abbreviations read before what they abbreviate (`Mr.`, `Mrs.`, `Ms.`, `Dr.`, `Prof.`, `vs.`, `e.g.`, `i.e.`, including WordPiece-spaced forms such as `e. g.`) and decimal points between digits (`2. 0`) do not start a new sentence. After `etc.`, `U.S.`, `Jr.`, and `Sr.`, the next word is capitalized as a sentence start, also where the abbreviation stands inside a sentence (`the U.S. Economy`), because lower-cased text does not show which is meant. The same holds after the unit `ms` following a number, whose letters may come out as `Ms.`, and after unlisted abbreviations (`fig.`), whose full stop is read as a sentence end.
- `restore_case` receives the raw prompt passed by the caller, before `preprocess`.
- The distribution targets English; non-English text receives English casing statistics or remains unchanged.
- Decoded completions contain no line breaks or Markdown markers, so headings and list items without a preceding period are not treated as sentence starts.

Model provenance and corpus terms: `pip` installs `truecase/data/english.dist` inside the `truecase` package; StaticLMs neither redistributes that file nor downloads anything at runtime. The package metadata declares the MIT License while the wheel's `LICENSE` file contains an unfilled Apache License 2.0 template; both permit code use. However, `truecase` states `"A model trained on NLTK English corpus comes with the package by default"`, and its `Trainer.py` builds the distribution from `nltk.corpus.brown`, `reuters`, `semcor`, `conll2000`, and `state_union`. NLTK's data index lists separate corpus terms: Brown (`"May be used for non-commercial purposes."`), Reuters-21578 (`"Reuters Ltd. and Carnegie Group, Inc. have agreed to allow the free distribution of this data *for research purposes only*."`), SemCor (permitted `"for any purpose"` if the Princeton copyright notice is retained), State of the Union (`"public domain"`), and CoNLL 2000 (no license stated). Review these corpus terms before using `restore_case` outside research.

## Choose a backend

| `backend` | Runtime | Install | When to use |
|---|---|---|---|
| `torch` (default) | PyTorch (`StaticLMForCausalLM.from_pretrained` with a KV or recurrent cache) | nothing extra | Matching `generate` greedy tokens on any device PyTorch supports |
| `onnx` | ONNX Runtime (`onnx/model.onnx`) | `pip install 'staticlms[onnx]'` | Low-latency CPU generation |

Per-token decode latency in ms on an x86 CPU (AMD EPYC 7313P, 4 physical cores) with trained weights (one pass over FineWeb; `static_small` input, 4 GPT-2 layers of width 256), batch size 1, greedy decoding, 16-token prompt, 256 new tokens (excluding prompt prefill), median of 7 runs on `onnxruntime` 1.32.0 and `torch` 2.15.0. Background load kept the host's load average between 5.4 and 6.3, which affects the multi-thread columns. Every variant produced the exact greedy tokens of `generate`:

| Output layer | `generate`, 1 thread | `torch`, 1 thread | `onnx`, 1 thread | `onnx`, 2 threads | `onnx`, 4 threads |
|---|---|---|---|---|---|
| `learned` | 4.00 | 3.78 | 1.71 | 1.11 | 0.81 |
| `small_only`, 128 learned columns | 2.77 | 2.58 | 0.99 | 0.84 | 0.70 |
| `small_only`, 64 learned columns | 1.96 | 1.83 | 0.66 | 0.55 | 0.68 |
| `static`, rows of potion-base-2M scaled to length 1 | 2.02 | 1.89 | 0.66 | 0.52 | 0.66 |

On 1 thread, `onnx` ran 2.3 to 3.1 times as fast as `generate`, and 3.6 to 4.9 times as fast at its best thread count, whereas adding threads did not speed up PyTorch. Benchmark your own checkpoint on your target hardware before relying on specific latency figures. Note that the `onnx` timings here and the int8 token-match counts later on this page were measured with graph format 1 (an earlier export format that copied the entire KV cache at each step and quantized all prompt positions together; see [Export to ONNX](#export-to-onnx)). Current exports use format 2, which updates cache buffers in place and quantizes only the prompt's final position, so int8 token-match counts after a prompt can differ slightly from the format 1 counts.

Both backends share the same token-selection logic: the backend returns next-token logits, and `StaticLMGenerator` selects the next token in NumPy. On `torch`, greedy output matches `StaticLMForCausalLM.generate` except when two top logits tie within floating-point rounding (`torch` evaluates the output layer on the final position only, whereas `generate` evaluates all prompt positions). On `onnx`, greedy output matches `torch` for float32 checkpoints; because ONNX export converts weights to float32 while `torch` keeps the checkpoint's saved dtype, a bfloat16 checkpoint can diverge near ties.

When you omit `do_sample`, `temperature`, `top_k`, or `top_p`, `StaticLMGenerator` reads them from `generation_config.json` and falls back to `transformers` defaults (greedy when `do_sample` is false, `top_k=50` when sampling). During sampling, the generator divides logits by `temperature`, keeps the `top_k` highest logits (`0` keeps all) and the smallest set of tokens whose cumulative probability reaches `top_p`, and draws from `numpy.random.default_rng(seed)`. Tokens tied with the last kept token at the `top_k` or `top_p` cutoff stay in the candidate set (whereas `transformers` keeps whichever tied tokens appear first in sort order). Rows narrowed to `top_k` candidates compute probabilities in float64; rows retaining the full vocabulary (`top_k=0`, `top_k >= vocab_size`, or a tie at the `top_k`-th logit) compute probabilities in float32 like `transformers`, since full-vocabulary float64 softmax takes as long as a decode step. Fixing `seed` gives reproducible output on a given backend; across backends, logits differ by about `1e-6`, so near-tie draws can diverge (and differ from PyTorch's RNG in `generate`).

Each sequence stops at the checkpoint's `eos_token_id` (or an `eos_token_id` override) and pads remaining steps with `pad_token_id` until all rows in the batch finish, matching `generate`.

`StaticLMGenerator` does not support:

- Padded input batches: all prompt rows must have equal length, and passing an `attention_mask` containing `0` raises `ValueError`.
- Sequences where `prompt_length + max_new_tokens - 1` exceeds `max_position_embeddings` (raises `ValueError` up front; the last new token needs no forward pass).
- Extra `GenerationConfig` modifiers listed in `UNSUPPORTED_GENERATION_SETTINGS`: `repetition_penalty`, `no_repeat_ngram_size`, `bad_words_ids`, `sequence_bias`, `min_length`, `min_new_tokens`, `forced_bos_token_id`, `forced_eos_token_id`, `suppress_tokens`, `begin_suppress_tokens`, `exponential_decay_length_penalty`, `remove_invalid_values`, `guidance_scale`, `watermarking_config`, `min_p`, `top_h`, `typical_p`, `epsilon_cutoff`, `eta_cutoff`, beam search and alternative decoding modes, `num_return_sequences`, `max_time`, and `stop_strings`. If a checkpoint's `generation_config.json` sets any of these, `from_pretrained` raises `ValueError`; remove the field from `generation_config.json` or call `StaticLMForCausalLM.generate` instead.
- Masked language models (`StaticLMForMaskedLM`).

## Export to ONNX

Call `export_onnx_model` ahead of time to export a saved checkpoint and write two files under `onnx/` inside the model directory:

```python
from staticlms import export_onnx_model

export_onnx_model('path/to/model')
```

- `onnx/model.onnx`: a single-step float32 ONNX graph (opset 20, exported via `torch.onnx.export(..., dynamo=True)` for ONNX Runtime 1.20+) traced from a GPT-2, Llama, or LFM2 Transformer.
- `onnx/export_config.json`: metadata recording the graph I/O format (`2`), opset version, `torch` / `onnx` / `onnxscript` / `onnxruntime` versions, graph input and output names, and the SHA-256 digest of `model.safetensors`.

`onnx/model.onnx` takes the new token IDs, their `position_ids`, each attention layer's cached keys and values, and two attention bias masks, and returns next-token logits for the final input position along with the new keys and values alone. For LFM2 short-convolution layers, the graph also takes the gated state `B * x` from the preceding `conv_L_cache - 1` positions (`past.<layer>.conv`, shape `(batch, width, conv_L_cache - 1)`) and returns the updated window (`new.<layer>.conv`) for the next step.

`OnnxBackend` pre-allocates KV cache buffers that grow in 64-position increments, writes each step's new keys and values into those buffers in place, and feeds the buffers back on the next call without copying the full history. Attention multiplies queries against transposed keys, which ONNX Runtime fuses into a single matrix product that reads them in place at its default optimization level; lowering `graph_optimization_level` below `ORT_ENABLE_EXTENDED` in `session_options` leaves an explicit transpose copy at every step. Dynamic batch, input-length, and buffer-length axes let the same graph prefill the entire prompt in one call and then decode one token per call.

`export_onnx_model` raises `ValueError` for architectures its step graph does not support (use `backend='torch'` for these):

- Backbones other than GPT-2, Llama, or LFM2 (except RWKV-7 `mixer_body`, covered in [The RWKV-7 body](#the-rwkv-7-body)).
- LFM2 configs without any attention layer (which `transformers` cannot run with a cache during export verification).
- GPT-2 configs with cross-attention.
- Bidirectional (`is_causal: false`) or windowed attention (`sliding_window`, or `layer_types` entries other than `full_attention`; LFM2 may also use `conv`).
- Rotary embeddings with `rope_type: 'dynamic'`, whose frequencies depend on sequence length.

Before saving `onnx/model.onnx`, `export_onnx_model` runs a 62-token prompt plus 4 single-token decode steps through ONNX Runtime and compares logits against PyTorch `forward`. If any logit differs by more than `1e-3 * max(1, max_abs_logit)`, export aborts with `ValueError` so unsupported config options fail loud rather than producing wrong logits. Valid exports match PyTorch within `2e-6` of the largest logit; this check took 0.07 s of a 4.5 s export for the 4-layer model on an Apple M1 Max.

The two attention bias inputs hold `0` where attention is allowed and `-inf` where masked: one over the KV buffer `(batch, buffer_length)` and one among the new tokens `(batch, new_tokens, new_tokens)`. Batch rows can therefore carry histories of different lengths. Calling `OnnxBackend.logits(input_ids, position_ids, attention_mask)` with a `(batch, new_tokens)` mask (`1` for real tokens, `0` for padding) reserves a cache slot for padded positions while masking them out of future steps. Models with short convolutions (LFM2) reject padded masks with `ValueError` because convolutions read adjacent positions regardless of attention masks; score variable-length sequences on LFM2 one row at a time. `StaticLMGenerator` omits `attention_mask` because all its rows share one length.

For algorithms that score multiple candidate positions in a single pass (such as speculative-decoding draft verification or block-masked denoising), export with `export_onnx_model('path/to/model', scores='chosen')`. This overwrites `onnx/model.onnx` with a graph that accepts an extra `score_positions` input of shape `(batch, K)` after `new_bias` and returns `(batch, K, V)` logits; LFM2 short convolutions also return all convolved positions `(batch, width, conv_L_cache - 1 + new_tokens)` so the backend can roll back to any prefix. Drive it with `OnnxBackend.score(input_ids, position_ids, positions=..., new_bias=..., commit=...)`:

- `positions` selects the `K` new-token indices to score.
- `new_bias` supplies a custom `(batch, new_tokens, new_tokens)` mask (causal by default; every new token also attends to all committed cache tokens).
- `commit` keeps the first `commit` new tokens in the cache and discards the rest (`commit=0` leaves the cache unchanged); `score` raises `ValueError` if any kept token attends to a discarded token.

On the default `scores='last'` graph (whose nodes and weights are unchanged from earlier exports), `score` supports scoring only the final token, and on LFM2 supports committing only all or none of the new tokens (`ValueError` otherwise). `logits`, `StaticLMGenerator`, `staticlms serve` (with or without `--continuous_batching`), and `export_dynamic_quantized_onnx_model` all accept either graph.

Format 2 versus format 1 on an AMD EPYC 7313P with 4 CPUs (3 alternating rounds, medians) on the trained 4-layer GPT-2 from the table above: step time dropped by 13 to 24% at 448 to 510 context tokens, while differences at 1 to 64 tokens (-8% to +6%) stayed within run-to-run noise. Generating 256 tokens from a 16-token prompt improved per-token latency from 0.879 to 0.803 ms (1 thread) and 0.656 to 0.531 ms (4 threads) with the int8 output layer, and from 1.761 to 1.642 ms and 1.101 to 0.987 ms in float32. On a 6-layer model, latency moved from 1.283 to 1.173 ms and 1.043 to 0.870 ms (int8), and from 2.104 to 2.065 ms and 1.461 to 1.313 ms (float32), with identical greedy tokens in both float32 and int8.

Pass `export_onnx_model('user/model', push_to_hub=True, create_pr=True)` to export a Hugging Face Hub model and upload `onnx/` to its repository (opening a pull request when `create_pr=True`).

`StaticLMGenerator.from_pretrained(..., backend='onnx')` searches for `model.onnx` at the checkpoint root and then under `onnx/`, matching `sentence-transformers`. If `model.onnx` is absent, it exports in memory, logs a warning, and prints the `export_onnx_model` call to save the file for future loads. Requesting any non-default `file_name` (such as a quantized graph) that does not exist raises `FileNotFoundError` rather than falling back to a float32 export. Checkpoints with 2 GiB or more of weights cannot be exported because StaticLMs does not write external ONNX tensor files.

`StaticLMGenerator` raises `ValueError` (instructing you to re-export or pass `model_kwargs={'export': True}`) when an ONNX file fails consistency checks:

- `export_config.json` is missing alongside the ONNX file, or specifies a different graph format or opset (rejecting pre-format-2 exports).
- `model.safetensors` no longer matches the SHA-256 recorded at export time (for example, after further training into the same directory). Local loads hash `model.safetensors`; Hub loads check the Hub's recorded blob hash without downloading the weights, skipping the check when offline because a cached Hub revision corresponds to a single commit.
- The ONNX graph's input or output names differ from what `export_onnx_model` writes.

On air-gapped or offline machines, set `HF_HUB_OFFLINE=1`; without it, `huggingface_hub` retries network requests before falling back to local cache (adding about 23 seconds to a cached load in one measurement).

The `onnx` extra installs `onnxruntime`, `onnx`, and `onnxscript`. As of 2026-12-02, `onnxruntime` publishes no wheel for Python 3.15; use Python 3.12 to 3.14 with `backend='onnx'`.

### The RWKV-7 body

Checkpoints built on RWKV-7 (`mixer_body`) carry a fixed-size recurrent state instead of a growing KV cache. `export_onnx_model` writes four ONNX graphs plus a shared weight file under `onnx/` instead of `model.onnx`:

- `step.onnx`: advances the recurrent state by 1 token and outputs next-token logits plus the updated state.
- `body_step.onnx`: advances the recurrent state by 1 token without the output projection (retaining the final layer's channel mix), used for prompt tokens prior to the final position.
- `chunk_64.onnx` and `chunk_16.onnx`: advance the chunked recurrence by 64 or 16 tokens in one call and output logits after the chunk's final token.
- `weights.bin`: shared external weights for all four graphs, deduplicated by content and aligned to 4,096-byte boundaries so all four graphs occupy about the disk space of one and ONNX Runtime memory-maps the file in place.
- `export_config.json`: records format `'recurrent-1'`, package versions, and SHA-256 digests of `model.safetensors` and every file above.

`StaticLMGenerator.from_pretrained(path, backend='onnx')` loads RWKV-7 checkpoints on `RecurrentOnnxBackend`, prefilling prompts in chunks of 64, then 16, then single tokens through `body_step.onnx`, running the final prompt token through `step.onnx`, and decoding each new token through `step.onnx`. Export validates prompts exercising all four graphs against PyTorch `forward` and aborts without writing files if any logit differs by more than `1e-3` of the largest logit; load time also verifies every file's SHA-256. RWKV-7 ONNX export supports `scores='last'` only, rejects `staticlms serve --continuous_batching`, and supports `quantize='output'` only (`export_dynamic_quantized_onnx_model(path, layers='output')` writes `*_qint8_output.onnx` backed by `weights_qint8_output.bin`).

## Quantize to int8

Dynamic int8 quantization shrinks ONNX weights and speeds up CPU matrix multiplications using `onnxruntime.quantization.quantize_dynamic` (signed int8 weights with one scale per matrix and runtime activation quantization, leaving embedding lookup tables in float32 because quantizing tables alone left 1-thread `learned` step time at 1.70 ms versus 1.73 ms). Choose between two `layers` / `quantize` scopes:

- `'output'` (default): quantizes only the output projection (`lm_head`, one matrix or two for `static_small`) into `onnx/model_qint8_output.onnx`. Start here for a large speedup on `learned` outputs with small cross-entropy change on most checkpoints.
- `'linear'`: quantizes every linear layer (input projection, Transformer blocks, and output projection) into `onnx/model_qint8_linear.onnx`. Gives the smallest file and lowest latency, at a model-dependent loss increase that you should always measure on held-out text first.

Export the quantized file ahead of time with `export_dynamic_quantized_onnx_model` (which exports `onnx/model.onnx` first if missing) and pass `model_kwargs={'quantize': ...}` when loading:

```python
from staticlms import StaticLMGenerator, export_dynamic_quantized_onnx_model

export_dynamic_quantized_onnx_model('path/to/model')  # writes onnx/model_qint8_output.onnx
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx', model_kwargs={'quantize': 'output'})
```

If `onnx/model_qint8_<quantize>.onnx` is absent at load time, `OnnxBackend` exports (if needed) and quantizes inside a temporary directory without modifying the model directory or Hub cache, logging a warning with the `export_dynamic_quantized_onnx_model` command to persist it. Passing `export=True` forces a fresh export and quantization even when files exist. Combining `quantize` with a custom `file_name` other than `model.onnx` raises `ValueError`; pass `file_name` alone to load a custom-quantized ONNX file. `push_to_hub=True` and `create_pr=True` upload the quantized graph (along with `onnx/model.onnx` and `onnx/export_config.json` if absent on the Hub) like `export_onnx_model`.

Even when cross-entropy changes by less than 0.01, an int8 model will not match all greedy tokens of PyTorch. Benchmark on one x86 CPU (AMD EPYC 7313P, pinned to 4 cores, load average 8 to 12) with `onnxruntime` 1.32.0 on trained weights (one pass over FineWeb; `static_small` input, 4 GPT-2 layers of width 256). Dev cross-entropy change is measured against PyTorch `forward` over 100 blocks of 512 tokens (51,100 scored tokens) at batch size 20. "Same tokens of 200" counts how many of 200 prompts (16 prompt tokens, 64 generated tokens) matched `generate` token-for-token. Step latency is the median of 5 interleaved runs (16-token prompt, 256 steps) at `num_threads` 1 and 4 (the default on a 4-CPU affinity set):

| Output layer | File | MB | Dev cross-entropy change | Same tokens of 200 | Step, 1 thread | Step, 4 threads |
|---|---|---|---|---|---|---|
| `learned` | `model.onnx` | 82.2 | 0.0000 | 200 | 1.73 | 0.88 |
| | `layers='output'` | 59.4 | +0.0043 | 64 | 0.71 | 0.45 |
| | `layers='linear'` | 49.8 | +0.0238 | 26 | 0.46 | 0.40 |
| `small_only`, 128 learned columns | `model.onnx` | 67.2 | 0.0000 | 200 | 1.00 | 0.57 |
| | `layers='output'` | 55.8 | +0.0095 | 49 | 0.61 | 0.43 |
| | `layers='linear'` | 46.0 | +0.0361 | 19 | 0.42 | 0.39 |
| `small_only`, 64 learned columns | `model.onnx` | 59.6 | 0.0000 | 200 | 0.72 | 0.46 |
| | `layers='output'` | 53.8 | +0.0055 | 62 | 0.58 | 0.43 |
| | `layers='linear'` | 44.1 | +0.0261 | 21 | 0.41 | 0.39 |
| `static`, rows of potion-base-2M scaled to length 1 | `model.onnx` | 59.6 | 0.0000 | 200 | 0.71 | 0.46 |
| | `layers='output'` | 53.8 | +0.0005 | 172 | 0.56 | 0.42 |
| | `layers='linear'` | 44.1 | +0.0156 | 80 | 0.40 | 0.39 |

Across those seed-0 runs, `'output'` added 0.0005 to 0.0095 nats and sped up 1-thread decoding by 1.2 to 2.4 times. Six additional training runs across seeds and depths (pinned to one L3 core group) show wider variance on specific configurations:

- `learned` output: `'output'` added 0.004 to 0.006 across all five checkpoints tested (4 layers with seeds 0, 1, and 2; 6 layers; 8 layers), cutting 1-thread step time from 1.68–1.72 to 0.73–0.75 ms (4 layers), 2.13 to 1.26 ms (6 layers), and 2.58 to 1.78 ms (8 layers).
- `small_only` with 64 learned columns: `'output'` added 0.0055 on seed 0, versus +0.058 and +0.045 on seeds 1 and 2, cutting step time from 0.69–0.74 to 0.59 ms.
- `'linear'` added 0.016 to 0.16 across these models, reaching 0.40 to 0.85 ms per step. On the 6-layer model, two matrices inside one attention block accounted for most of the +0.16 jump: quantizing one matrix at a time (on 40 blocks) cost +0.041 and +0.071 on those two matrices versus +0.005 or less on every other matrix, and quantizing all linear layers except those two cost +0.017. Neither the 4-layer nor the 8-layer checkpoint exhibited such outlier matrices.

Always measure held-out cross-entropy on your own checkpoint before deploying int8, both for `'linear'` and for the default `'output'` (which added +0.045 and +0.058 on two `small_only` seeds above).

Quantized cross-entropy also varies with batch size because ONNX Runtime's dynamic quantization computes one activation scale across the entire input tensor, coupling rows within a batch. Comparing batch size 1 (matching single-text generation) against batch size 20 across all ten models (`staticlms eval --backend onnx --quantize ... --per_device_eval_batch_size 1` vs `20`, same 100 blocks, AMD EPYC 7313P, `num_threads` 4; float32 matched PyTorch at both batch sizes):

| Model | `'output'`, batch 1 | `'output'`, batch 20 | `'linear'`, batch 1 | `'linear'`, batch 20 |
|---|---|---|---|---|
| `learned`, 4 layers, seed 0 | +0.0028 | +0.0043 | +0.0773 | +0.0238 |
| `learned`, 4 layers, seed 1 | +0.0050 | +0.0061 | +0.0356 | +0.0391 |
| `learned`, 4 layers, seed 2 | +0.0042 | +0.0046 | +0.0141 | +0.0164 |
| `learned`, 6 layers | +0.0029 | +0.0042 | +0.1657 | +0.1607 |
| `learned`, 8 layers | +0.0051 | +0.0058 | +0.0156 | +0.0179 |
| `small_only`, 128 learned columns | +0.0084 | +0.0095 | +0.0333 | +0.0361 |
| `small_only`, 64 learned columns, seed 0 | +0.0052 | +0.0055 | +0.0206 | +0.0261 |
| `small_only`, 64 learned columns, seed 1 | +0.0548 | +0.0579 | +0.0849 | +0.0929 |
| `small_only`, 64 learned columns, seed 2 | +0.0436 | +0.0451 | +0.0611 | +0.0633 |
| `static`, rows of potion-base-2M scaled to length 1 | +0.0006 | +0.0005 | +0.0140 | +0.0156 |

For `'output'`, batch 1 and batch 20 differed by at most 0.0031, with `learned` losing 0.003 to 0.005 at batch 1. For `'linear'`, nine models differed by at most 0.008, while `learned` 4-layer seed 0 lost three times as much at batch 1 (+0.0773 vs +0.0238); evaluate at the batch size you plan to run in production. Model-specific outliers (`small_only` 64-column seeds 1 and 2, and 6-layer `'linear'`) persisted at batch 1 as well.

Results on other CPU microarchitectures follow the same pattern. On an older x86 Xeon (Intel Xeon E5-2620 v4, dedicated node, pinned to 4 cores), the two seed-0 models tested gave the exact same loss deltas and greedy-match counts, cutting 1-thread step time from 4.40 to 2.07 ms (`learned`) and from 2.08 to 1.43 ms (64 learned columns). On an Apple M1 Max (Arm, unpinned threads under background load, so compare step times as ratios within the run), `'output'` added 0.0043 (`learned`) and 0.0055 (`small_only`, 64 learned columns), moving 1-thread step time from 1.44 to 0.89 ms and from 0.83 to 0.74 ms; `'linear'` added 0.021 and 0.023 at 0.65 and 0.47 ms per step. Per-channel weight quantization (one scale per output column) added 0.76 cross-entropy on one of these checkpoints and is therefore omitted.

Use the script below to compare float32, `'output'`, and `'linear'` cross-entropy one block at a time on held-out text:

```python
import numpy as np

from staticlms import StaticLMGenerator


def cross_entropy(path: str, quantize: str | None, blocks: list[np.ndarray]) -> float:
    """Mean next-token cross-entropy over `blocks`, each a (1, T) int64 array of token ids."""
    backend = StaticLMGenerator.from_pretrained(path, backend='onnx', model_kwargs={'quantize': quantize}).backend
    total, count = 0.0, 0
    for block in blocks:
        backend.reset()
        for t in range(block.shape[1] - 1):
            logits = backend.logits(block[:, t : t + 1], np.array([[t]]))[0].astype(np.float64)
            total += np.logaddexp.reduce(logits) - logits[block[0, t + 1]]
            count += 1
    return total / count


from pathlib import Path

from transformers import AutoTokenizer

from staticlms import export_dynamic_quantized_onnx_model

# Held-out text the model was not trained on: 100 blocks of 512 tokens or more give a stable comparison.
tokenizer = AutoTokenizer.from_pretrained('path/to/model')
ids = tokenizer(Path('held_out.txt').read_text(), add_special_tokens=False, return_tensors='np')['input_ids']
blocks = [ids[:, i : i + 512] for i in range(0, ids.shape[1] - 511, 512)]
export_dynamic_quantized_onnx_model('path/to/model', layers='linear')
for quantize in (None, 'output', 'linear'):
    print(quantize, cross_entropy('path/to/model', quantize, blocks))
```

Quantized ONNX files undergo the same integrity checks as `onnx/model.onnx`. Each quantized file shares the adjacent `export_config.json` and embeds both the source weights' SHA-256 and the graph format in its own ONNX metadata; `StaticLMGenerator` raises `ValueError` if either mismatches (such as after continuing training and re-exporting `onnx/model.onnx` without re-quantizing, or leaving a format 1 int8 file beside a format 2 float32 export).

## Options of the onnx backend

Pass backend options via `model_kwargs` (naming matches `sentence-transformers` where applicable):

| Key | Default | Meaning |
|---|---|---|
| `file_name` | `model.onnx` | ONNX filename searched at the checkpoint root and under `onnx/`; relative subpaths such as `onnx/other.onnx` also work. |
| `quantize` | `None` | `'output'` or `'linear'`: loads `onnx/model_qint8_<quantize>.onnx` (or quantizes in a temporary directory if missing). Cannot be combined with a non-default `file_name`. See [Quantize to int8](#quantize-to-int8). |
| `provider` | `CPUExecutionProvider` | ONNX Runtime execution provider name. |
| `provider_options` | `None` | Dict of execution-provider options forwarded to ONNX Runtime alongside `provider`. |
| `session_options` | `None` | Custom `onnxruntime.SessionOptions` instance controlling all session settings. Cannot be combined with `num_threads` (and bypasses StaticLMs' default thread limit). |
| `export` | `False` | Re-export from PyTorch weights even if an ONNX file already exists. Cannot be combined with a non-default `file_name`. |
| `num_threads` | `min(4, usable CPUs)` | Sets `intra_op_num_threads` on the ONNX Runtime session; pass `0` to use ONNX Runtime's built-in default. See [Thread count](#thread-count). |

```python
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx', model_kwargs={'num_threads': 2})
```

On the `torch` backend, `model_kwargs` forwards keyword arguments (such as `dtype`) to `StaticLMForCausalLM.from_pretrained`.

## Thread count

By default, the `onnx` backend caps `intra_op_num_threads` at the smaller of 4 and the process's usable CPUs (reading OS CPU affinity on Linux, or total logical CPUs elsewhere). Passing `num_threads=0` hands control back to ONNX Runtime's built-in default, which spawns one thread per physical core on the host and pins each thread to a core. Inside CPU-restricted environments (Slurm allocations, cgroup-limited containers, or `taskset`), that built-in default causes severe contention and logs `pthread_setaffinity_np failed` for every core outside the allowed set. Setting an explicit positive `num_threads` disables thread pinning. Note that passing a custom `session_options` object bypasses StaticLMs' thread cap, so set `session_options.intra_op_num_threads` yourself to avoid falling back to ONNX Runtime's host-wide default.

Per-token float32 decode latency in ms at batch size 1 (16-token prompt, 256 new tokens, median of 5 runs on `onnxruntime` 1.32.0, no caller pinning; the AMD rows report the range across two runs):

| Machine | Output layer | ONNX Runtime's default | 1 thread | 4 threads | 8 threads |
|---|---|---|---|---|---|
| AMD EPYC 7313P, 16 of 32 logical CPUs usable | `learned` | 4.53 to 7.65 | 1.72 to 1.74 | 0.79 to 0.90 | 0.78 to 0.84 |
| same | `small_only`, 64 learned columns | 1.12 to 1.31 | 0.76 to 0.77 | 0.56 to 0.70 | 0.75 to 0.78 |
| Intel Xeon E5-2620 v4, all 16 logical CPUs | `learned` | 2.08 | 4.42 | 2.21 | 2.07 |
| same | `small_only`, 64 learned columns | 1.57 | 2.01 | 1.28 | 1.24 |
| Apple M1 Max, all 10 logical CPUs | `learned` | 0.96 | 1.41 | 1.02 | 1.09 |
| same | `small_only`, 64 learned columns | 0.69 | 0.78 | 0.72 | 0.67 |

Relative to the fastest thread setting in each row, ONNX Runtime's default took 1.6 to 9.7 times as long under a restricted CPU set and 1.0 to 1.3 times on an unrestricted machine. StaticLMs' 4-thread default stayed within 1.0 to 1.2 times the optimum across all three machines, whereas 1 thread took up to 2.2 times. At batch size 1, each step performs small matrix-vector products where thread synchronization overhead can outweigh extra cores (for example, 2 threads beat 4 threads for 64-column `small_only` and `static` in the first table on this page). Sweep `num_threads` across `1`, `2`, `4`, `8`, and `0` on your target hardware to find the sweet spot.

## Measure a backend from the command line

Use `staticlms eval --backend` to evaluate cross-entropy and per-step decode latency through the exact cached, token-by-token code path used in generation:

```bash
staticlms eval --model_name_or_path outputs/causal_lm --output_file eval.json --validation_file dev.parquet \
    --backend onnx --num_threads 4 --quantize output --per_device_eval_batch_size 1 --max_eval_samples 100
```

`staticlms eval --backend` loads `StaticLMGenerator.from_pretrained(..., backend=...)` and feeds each validation block one token at a time with teacher forcing (passing the ground-truth next token at each step while updating the KV or recurrent cache). Because token IDs and caches live as host NumPy arrays, `EvaluationResult.device` reports `'cpu'`; if you pass a non-CPU `--provider`, `decode_step_ms` includes host-to-device and device-to-host copies on every step.

CLI flags mirror the `onnx` `model_kwargs` (`--num_threads`, `--quantize`, `--file_name`, `--provider`, `--export`), whereas object-valued `session_options` and `provider_options` require Python. `--backend torch` accepts no backend-specific flags; because PyTorch's thread pool (`torch.set_num_threads`) is process-global, control it via `OMP_NUM_THREADS` in the environment instead. Passing `onnx` flags without `--backend` or with `--backend torch` raises an error unless set to their default values (such as `--export false`). `--packing` and `--evaluator_name_or_path` are incompatible with `--backend` and raise an error; `--bf16` is ignored with `--backend`, as on a CPU.

`eval.json` records `backend`, `backend_settings`, `backend_batch_size`, and `backend_num_threads` (`torch.get_num_threads()` for `torch`, or `intra_op_num_threads` for `onnx`, where `0` denotes ONNX Runtime's default) alongside two metrics:

- `ce`: mean next-token cross-entropy across blocks (excluding each block's first token), matching standard `staticlms eval`. With `--backend torch` on a float32 model, `ce` matches full-sequence `forward` up to float rounding.
- `decode_step_ms`: mean wall-clock latency per backend call across steps `2` through `block_size - 1` of each batch (omitting step 1 on an empty cache). Because teacher forcing runs across full 512-token blocks up to context length 511, `decode_step_ms` is not comparable with the 16-prompt + 256-token timings in the tables earlier on this page. Its mean and bootstrap interval aggregate over batches rather than individual blocks, dropping a smaller trailing batch unless only one batch exists; set `--per_device_eval_batch_size 1` to time single-sequence decoding.

To measure the cross-entropy cost of int8 quantization on your checkpoint, run `staticlms eval` twice on the same blocks and subtract `--backend onnx` `ce` from `--backend onnx --quantize ...` `ce` at your target batch size. On the `learned` 4-layer model above on an Apple M1 Max over 100 blocks of 512 tokens (`--add_special_tokens false`), `--backend onnx` gave `4.2028` (matching full `forward`), while `--quantize output` gave `4.2056` (`+0.0028`) at `--per_device_eval_batch_size 1` and `4.2070` (`+0.0043`) at batch size `20` (reproducing the Apple M1 Max figure reported earlier; batch size 1 reflects single-text generation). Because background load shifts `decode_step_ms`, run comparisons back to back and compare their ratio.

## Add a backend

See [extending.md](extending.md#add-a-generation-backend).
