# Fast generation on a CPU

`StaticLMGenerator` generates text with a saved `StaticLMForCausalLM` on a backend you pick by name. The `onnx` backend runs the model exported to ONNX in ONNX Runtime, which makes a decode step faster on a CPU than PyTorch and, for a float32 checkpoint, gives the same greedy tokens.

```python
from transformers import AutoTokenizer

from staticlm import StaticLMGenerator

tokenizer = AutoTokenizer.from_pretrained('path/to/model')
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx')
# Without [SEP] at the end of the prompt, which the tokenizer adds by default.
ids = tokenizer(['The weather is'], add_special_tokens=False, return_tensors='np')['input_ids']
print(tokenizer.batch_decode(generator.generate(ids, max_new_tokens=64)))
```

`generate` returns a numpy array of the prompt and the new tokens, as `StaticLMForCausalLM.generate` returns a tensor.

[examples/generate_onnx.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/generate_onnx.py) exports a saved model and generates from one prompt on both backends, with their times and whether their tokens are equal.

## Choose a backend

| `backend` | Runs the model in | Install | Use it for |
|---|---|---|---|
| `torch` (default) | PyTorch, through `StaticLMForCausalLM.from_pretrained` and its forward with a cache | nothing extra | the same greedy tokens as `generate`, on any device PyTorch supports |
| `onnx` | ONNX Runtime, from `onnx/model.onnx` | `pip install 'staticlm[onnx]'` | faster generation on a CPU |

Decode step in ms on an x86 CPU (AMD EPYC 7313P, 4 physical cores), with trained weights (one pass over FineWeb; a `static_small` input and 4 GPT-2 layers of width 256), batch 1, greedy, a prompt of 16 tokens, 256 new tokens, the prompt's step excluded, median of 7 runs, onnxruntime 1.32.0 and torch 2.15.0. The machine's load average was 5.4 to 6.3 during the runs, which bears on the results with more threads. Every variant gave the tokens of `generate`.

| Output layer | `generate`, 1 thread | `torch`, 1 thread | `onnx`, 1 thread | `onnx`, 2 threads | `onnx`, 4 threads |
|---|---|---|---|---|---|
| `learned` | 4.00 | 3.78 | 1.71 | 1.11 | 0.81 |
| `small_only`, 128 learned columns | 2.77 | 2.58 | 0.99 | 0.84 | 0.70 |
| `small_only`, 64 learned columns | 1.96 | 1.83 | 0.66 | 0.55 | 0.68 |
| `static`, rows of potion-base-2M scaled to length 1 | 2.02 | 1.89 | 0.66 | 0.52 | 0.66 |

`onnx` was 2.3 to 3.1 times as fast as `generate` on 1 thread, and 3.6 to 4.9 times at its best thread count. More threads did not make PyTorch faster. Measure your own model on your own machine before you rely on a number.

Both backends pick tokens the same way: the backend scores the next token, and `StaticLMGenerator` picks it with numpy. The greedy tokens of `torch` equal those of `StaticLMForCausalLM.generate`. Those of `onnx` equal them for a float32 checkpoint: the export is in float32, while `torch` keeps the dtype the checkpoint was saved in, so a bfloat16 checkpoint can give other tokens.

`do_sample`, `temperature`, `top_k` and `top_p` that you leave out come from the checkpoint's generation config, else from transformers' defaults, as in `generate`: greedy unless sampling, and `top_k=50` when sampling. To sample, the generator divides the scores by `temperature`, keeps the `top_k` highest (0 keeps all) and the fewest tokens whose probabilities sum to at least `top_p`, and draws with `numpy.random.default_rng(seed)`. A token tied with the last one kept is kept too, where transformers keeps the tied tokens its sort puts first. The same seed gives the same tokens on the same backend. Across backends the scores differ by about 1e-6, so a draw near a tie can pick another token; the samples also differ from those `generate` draws with torch.

A row ends at the checkpoint's `eos_token_id`, or the `eos_token_id` you pass. A row that ends is filled with the pad token, as `generate` fills it, until every row has ended.

The generator does not support:

- a padded batch: the rows must have the same length. An `attention_mask` with a 0 raises `ValueError`.
- a prompt and new tokens that need more positions than the Transformer's `max_position_embeddings`: raises `ValueError` before generating.
- the other settings of the generation config that change what `generate` returns: `repetition_penalty`, `no_repeat_ngram_size`, `bad_words_ids`, `sequence_bias`, `min_length`, `min_new_tokens`, `forced_bos_token_id`, `forced_eos_token_id`, `suppress_tokens`, `begin_suppress_tokens`, `exponential_decay_length_penalty`, `remove_invalid_values`, `guidance_scale`, `watermarking_config`, `min_p`, `top_h`, `typical_p`, `epsilon_cutoff`, `eta_cutoff`, beam search and the other decoding modes, `num_return_sequences`, `max_time` and `stop_strings` (the full list is `UNSUPPORTED_GENERATION_SETTINGS`). `from_pretrained` raises `ValueError` for a checkpoint whose `generation_config.json` sets one of them: remove it from the file, or use `StaticLMForCausalLM.generate`.
- masked language models.

## Export to ONNX

`export_onnx_model` exports a saved model and writes two files into its directory:

```python
from staticlm import export_onnx_model

export_onnx_model('path/to/model')
```

- `onnx/model.onnx`: the model's forward, with the past keys and values as inputs and the present ones as outputs. The batch size, the input length and the past length are dynamic, so the same graph takes the whole prompt in one run and then one token per run. It is exported in float32 with the dynamo exporter (`torch.onnx.export(..., dynamo=True)`) at opset 20, which ONNX Runtime 1.20 and later run.
- `onnx/export_config.json`: the opset, the versions of torch, onnx, onnxscript and onnxruntime, the names of the inputs and outputs, and the SHA-256 of the `model.safetensors` it was exported from.

`export_onnx_model('user/model', push_to_hub=True, create_pr=True)` exports a Hugging Face Hub model and uploads `onnx/` to its repository, as a pull request with `create_pr`.

`StaticLMGenerator.from_pretrained(..., backend='onnx')` looks for the ONNX file under the model's root and then under `onnx/`, as sentence-transformers does. When there is none, it exports the model in memory, logs a warning, and asks you to save the export with `export_onnx_model`, so that the next load does not export again. A model of 2 GiB of weights or more cannot be exported: ONNX would need external data, which the export does not write.

An ONNX file is refused with `ValueError`, which says to export again or to pass `model_kwargs={'export': True}`, when:

- it has no `export_config.json` beside it, or the config names another opset.
- the model's `model.safetensors` is not the file it was exported from, as when you train on and save into the same directory. In a local directory the file's SHA-256 is compared. On the Hub, the hash the Hub records for the file is compared, without downloading it. When the Hub cannot be reached (offline, or a machine without internet), nothing is compared: the files of one cached revision come from one commit.
- its inputs and outputs are not those `export_onnx_model` writes.

On a machine without internet, set `HF_HUB_OFFLINE=1`. Without it, huggingface_hub retries its first request to the Hub before it reads the cache: a load of a cached model waited about 23 seconds in one measurement.

The `onnx` extra installs onnxruntime, onnx and onnxscript. On 2026-12-02, onnxruntime had no wheel for Python 3.15; use Python 3.12 to 3.14 for this backend.

## Options of the onnx backend

Pass them as `model_kwargs`, under the names sentence-transformers uses where it has one:

| Key | Default | Meaning |
|---|---|---|
| `file_name` | `model.onnx` | The ONNX file, under the root or `onnx/`; a path such as `onnx/other.onnx` also works. |
| `provider` | `CPUExecutionProvider` | The ONNX Runtime execution provider. |
| `export` | `False` | Export from the PyTorch weights even if the ONNX file exists. |
| `num_threads` | ONNX Runtime's default | ONNX Runtime's `intra_op_num_threads`. |

```python
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx', model_kwargs={'num_threads': 2})
```

For the `torch` backend, `model_kwargs` are the keyword arguments of `StaticLMForCausalLM.from_pretrained`, such as `dtype`.

## Thread count

More threads do not always help at batch 1: each decode step is a few small matrix-vector products, and threads add their own overhead. In the measurement above, 2 threads were fastest for `small_only` with 64 learned columns and for `static` over potion-base-2M, and 4 threads for the `learned` output and `small_only` with 128 learned columns. Start from these and measure on your machine: ONNX Runtime's default uses every physical core, which can be slower than 2 or 4.

## Add a backend

See [extending.md](extending.md#add-a-generation-backend).
