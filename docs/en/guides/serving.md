# Serving over HTTP

`staticlms serve` loads a saved causal language model into `StaticLMGenerator` and exposes an OpenAI-compatible `/v1/completions` HTTP endpoint, playing the same role for StaticLM checkpoints that `transformers serve` plays for Hugging Face models. Install the `serve` extra (FastAPI and Uvicorn) to use it:

```bash
pip install 'staticlms[serve] @ git+https://github.com/iamtatsuki05/StaticLMs.git'
```

Start the server on a trained checkpoint (here using the `onnx` backend with an int8 output layer; see [Fast generation on a CPU](generation.md)) and request a completion:

```bash
staticlms serve outputs/lm_static --backend onnx --quantize output --port 8000
curl localhost:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"prompt": "The history of", "max_tokens": 64}'
```

```json
{
  "id": "cmpl-...",
  "object": "text_completion",
  "created": 1796269260,
  "model": "outputs/lm_static",
  "choices": [{"index": 0, "text": "the world, and the history of ...", "finish_reason": "length", "logprobs": null}],
  "usage": {"prompt_tokens": 3, "completion_tokens": 64, "total_tokens": 67}
}
```

You can query the server from the OpenAI Python client with `base_url='http://localhost:8000/v1'` and any non-empty `api_key`. Run `staticlms serve --help` to see all flags, or pass a YAML, JSON, or TOML config file as with `staticlms train` (`staticlms schema serve` prints the JSON Schema). Backend flags match `staticlms eval --backend`.

## The API

- `POST /v1/completions` generates continuations for one or more prompts. FastAPI serves interactive request and response schemas at `/docs`.
- `GET /v1/models` lists the loaded model under the `model_name_or_path` passed at startup. If a request specifies `model`, it must match that string or the server returns 404.
- `GET /health` returns `{"status": "ok"}`.

The server provides no `/v1/chat/completions` endpoint because StaticLMs trains base language models without chat templates, and it omits token streaming because generating a few hundred tokens takes a fraction of a second.

`POST /v1/completions` accepts these OpenAI completions fields plus `top_k`:

| Field | Default | Meaning |
|---|---|---|
| `prompt` | required | A string or list of strings, each tokenized without special tokens as in [Fast generation on a CPU](generation.md). Token ID arrays are rejected. |
| `max_tokens` | 16 | Maximum number of new tokens to generate. `prompt_tokens + max_tokens - 1` must fit within `max_position_embeddings`; otherwise the server returns 400 with the token counts. |
| `temperature` | unset | `0` selects greedy decoding; `0.01` to `2` enables sampling. Values between `0` and `0.01` return 400 instead of falling back to greedy decoding. |
| `top_p`, `top_k` | unset | Sampling filters matching `StaticLMGenerator.generate`. Passing either without `temperature` enables sampling at the checkpoint's temperature (`1` unless `generation_config.json` sets another value). |
| `seed` | unset | Random seed for sampling. Identical requests with the same seed return the same completion. |
| `n` | 1 | Number of completions to generate per prompt. |

When a request omits `temperature`, `top_p`, and `top_k`, the checkpoint's `generation_config.json` governs decoding as in `generate` (greedy unless `do_sample` is true). Note that OpenAI's own API defaults to sampling at `temperature=1`.

Each choice's `text` contains the substring that the new tokens append to the decoded prompt, excluding special tokens and the end-of-sequence token. Concatenating the decoded prompt and `text` reproduces the decoded full sequence with WordPiece spacing and subword joins intact. `finish_reason` is `stop` when generation hits `generation_config.eos_token_id` and `length` when it reaches `max_tokens`.

After tokenizing a prompt, the server prepends the ID of the start token recorded as `text_start_token_id` in `config.json` (for example `[CLS]` on potion models trained with special tokens). Checkpoints without `text_start_token_id` require `--add_start_token true` or `false` at startup (see [Text in, text out, and your own text processing](generation.md#text-in-text-out-and-your-own-text-processing)). `usage` counts each prompt's tokens once (including the prepended start token) and sums generated tokens across all choices (including any end token). When you pass a list of prompts or `n > 1`, `choices[i * n + j]` holds the `j`-th completion of the `i`-th prompt, and prompts of identical token length run through `generate` as one batch.

The server returns 400 naming any unsupported field rather than ignoring it: `stream`, `logprobs`, `stop`, `echo`, `suffix`, `best_of`, `logit_bias`, `presence_penalty`, `frequency_penalty`, `stream_options`, `user`, and any non-OpenAI field. Clients that send all fields at no-op defaults (`null`, `false`, `0`, `1` for `best_of`, `{}` for `logit_bias`) still succeed. Error responses follow OpenAI's format: `{"error": {"message": ..., "type": ...}}`.

## Process the text

`--preprocess` and `--postprocess` register Python functions that wrap tokenization and decoding, using the same `StaticLMTextGenerator` pipeline available in Python (see [Fast generation on a CPU](generation.md#text-in-text-out-and-your-own-text-processing)). The server runs `preprocess(prompt)` on each prompt before tokenization and `postprocess(prompt, completion)` on each decoded completion alongside the original request prompt. Define your functions in a Python module:

```python
# my_processors.py
import re


def as_question(prompt: str) -> str:
    return f'question: {prompt} answer:'


def sentence_case(prompt: str, completion: str) -> str:
    text = re.sub(r'(^|[.!?]\s+)([a-z])', lambda match: match[1] + match[2].upper(), prompt + completion)
    return text[len(prompt) :]
```

Pass each hook as `module:function` on the command line or in your config file:

```bash
export PYTHONPATH=.
staticlms serve outputs/lm_static --preprocess my_processors:as_question --postprocess my_processors:sentence_case
```

`staticlms serve` imports both functions while parsing arguments, before loading the language model. Startup aborts with an error naming the flag if the spec lacks `module:function` syntax (top-level module attributes only, not class methods), if Python cannot import the module (add its directory to `PYTHONPATH`, since the server does not add the working directory on its own), or if the target attribute is not callable. Because worker threads invoke these hooks in parallel, even at the default `max_running_requests`, both functions must be thread-safe.

Importing a hook executes its module inside the server process with the server's permissions, so point these flags only at trusted code; HTTP clients cannot specify or override them. `usage.prompt_tokens` counts the tokens of the preprocessed prompt plus any prepended start token. If a hook raises an exception or returns a non-`str` value, that request fails with 500 and the server logs the traceback. When omitted, the server runs standard tokenization and decoding.

StaticLMs includes a statistical truecaser hook, `staticlms.truecasing:restore_case`, for uncased tokenizers (see [Restore capital letters](generation.md#restore-capital-letters) for memory cost, latency, and accuracy). Passing it loads the truecase distribution (about 0.9 s and 520 MB) during argument parsing, before loading the language model or accepting requests. If the `truecase` extra is missing, startup exits with an error naming `postprocess` and the install command:

```bash
staticlms serve outputs/lm_static --postprocess staticlms.truecasing:restore_case
```

## Concurrent requests

One model instance serves all traffic. Without `--continuous_batching` (see [Continuous batching](#continuous-batching)), up to `max_running_requests` requests execute in parallel (default 1), each on its own worker thread with an independent KV cache over shared weights. Additional requests wait in arrival order. Once active plus queued requests exceed `max_concurrent_requests` (default 512, matching `text-embeddings-inference`), new requests receive 503. A single request can ask for at most `max_client_batch_size` completions (the number of prompts times `n`, default 32) before receiving 400.

On the `onnx` backend, `num_threads` sets threads per session (default: `min(4, usable CPUs)`). Pick a concurrency mode to match your traffic:

- Single-user or low-concurrency traffic: keep the defaults so each request uses up to 4 threads for lowest single-request latency.
- Multi-user traffic without batching: pass `--num_threads 1 --max_running_requests <cores>` to run one thread per active request, trading single-request latency for higher total throughput.
- High-concurrency traffic on ONNX: pass `--backend onnx --continuous_batching` to decode active requests together in one batch on a single thread (see [Continuous batching](#continuous-batching)).

Throughput in tokens/s across all workers on an Intel Xeon Gold 6226R (4 cores, 8 logical CPUs) driving `StaticLMGenerator` with a trained 4-layer GPT-2 (width 256, int8 output layer), greedy decoding, 256 new tokens per generation:

| | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| One generation at a time, 4 threads | 857 | | | | |
| One generation at a time, 1 thread | 543 | | | | |
| Concurrent generations, each on its own thread and cache over one 1-thread session | | 938 | 1,533 | 2,232 | 2,314 |

Running 8 concurrent generations over a shared 1-thread session reached 2.6 times the total throughput of sequential 4-thread generation. Full HTTP server throughput on an Apple M1 Max (8 performance and 2 efficiency cores) with the same architecture, `--backend onnx --quantize output`, greedy decoding, 64 new tokens per request, and 32 sequential requests per client:

| Clients | Defaults (4 threads, 1 running request) | `--num_threads 1 --max_running_requests 8` |
|---|---|---|
| 1 | 2.9 requests/s, 188 tokens/s | 7.6 requests/s, 485 tokens/s |
| 4 | 3.8 requests/s, 245 tokens/s | 17.6 requests/s, 1,126 tokens/s |
| 16 | 4.2 requests/s, 268 tokens/s | 26.5 requests/s, 1,698 tokens/s |

Background jobs held the machine's load average between 150 and 270 during that HTTP run, causing 4-thread execution to contend for CPU even at 1 client; on an idle machine, the defaults remain fastest for a single client, as in the Xeon table above. With `onnx/model_qint8_output.onnx` pre-exported in the model directory, `/health` responded 8.3 and 12.7 seconds after launch.

ONNX Runtime supports concurrent `run` calls on one session, and each worker thread holds its own KV cache, so concurrent requests produce the exact same tokens as isolated requests. The `torch` backend shares its `nn.Module` in `inference_mode` the same way, but PyTorch sets its intra-op thread count process-wide (`torch.set_num_threads` or `OMP_NUM_THREADS`) rather than via `--num_threads`; set `OMP_NUM_THREADS=1` when raising `max_running_requests` above 1 on `torch`.

### Continuous batching

Passing `--backend onnx --continuous_batching` replaces per-request worker threads with a single engine thread that decodes all active rows together as one batch, advancing one token per step. When a new request arrives, the engine prefills its prompts between decode steps on the same thread, so a long prompt pauses active rows for one prefill. Its rows then join the running batch and leave as soon as they finish, so short completions do not wait behind long ones.

Up to `max_batch_size` rows (default 32, and at least `max_client_batch_size`) decode together; requests whose rows do not fit wait in arrival order. When the batch is empty, an arriving request waits up to `max_batch_wait_ms` (default 0) for additional requests to join. Under `--continuous_batching`, `max_running_requests` must remain 1. Passing `--continuous_batching` with `--backend torch`, or setting `max_batch_size` or `max_batch_wait_ms` without `--continuous_batching`, raises an argument error. KV cache buffers shrink again once long sequences finish, preventing a single long prompt from inflating later decode steps.

Because attention biases isolate each row to its own history and positions, a float32 ONNX graph produces logits identical to unbatched decoding up to floating-point rounding, and chooses identical tokens unless two top candidates tie within rounding error (verified in tests mixing prompt lengths, `n`, and seeded sampling across both in-batch and queued requests). With `--quantize`, ONNX Runtime computes one dynamic activation scale across the entire batch tensor, so a row's logits (and, near ties, its chosen tokens) can vary with the rows decoded alongside it.

Engine benchmark (calling the server's engines in Python without HTTP) on an Apple M1 Max (10 CPUs), using an `lfm2` 4-layer body of width 256, `static_small` input, and `learned` output over 29,528 tokens (random weights, since step latency depends on tensor shapes), float32 graph, 16-token prompts, 32 new tokens, greedy decoding, 96 Poisson-arriving requests per run (12 sequential requests in the first row), `max_batch_size` 32, two alternating rounds per engine (background load average 7 to 100):

| Arrivals per second | Defaults (4 threads, 1 running request) | `--num_threads 1 --max_running_requests 4` | `--continuous_batching` (4 threads) |
|---|---|---|---|
| one at a time | 796 / 1,061 tokens/s, 40 / 30 ms | 684 / 706, 46 / 45 ms | 978 / 1,050, 32 / 30 ms |
| 8 | 229 / 258, 33 / 32 ms | 229 / 258, 48 / 46 ms | 228 / 257, 35 / 34 ms |
| 32 | 955 / 1,045, 85 / 137 ms | 958 / 1,065, 55 / 54 ms | 961 / 1,065, 37 / 38 ms |
| 128 | 1,036 / 947, 1,030 / 1,161 ms | 1,982 / 1,851, 350 / 408 ms | 3,591 / 3,164, 102 / 155 ms |
| 512 | 1,025 / 1,076, 1,359 / 1,314 ms | 1,900 / 1,996, 704 / 665 ms | 4,522 / 4,603, 322 / 345 ms |

Each cell reports total generated tokens/s and median request latency for the two rounds. Every mode kept pace at 8 and 32 arrivals/s, with continuous batching giving the lowest median latency at 32. At 512 arrivals/s, continuous batching delivered 4.3 times the throughput of the defaults and 2.3 times that of 1 thread per request, at 0.24 to 0.52 times their median latency, while adding no latency penalty to isolated requests (`max_batch_wait_ms=0`). Repeating the 512 arrivals/s test with `--quantize output` yielded 4,738 / 5,847 tokens/s for continuous batching versus 1,257 / 1,583 (defaults) and 2,739 / 3,081 (1 thread per request), with isolated requests taking 20 ms versus 21 ms.

## Deployment

`staticlms serve` implements neither authentication nor TLS and binds to `127.0.0.1` by default. Before exposing it over a network, place a reverse proxy in front of it (such as nginx, Caddy, or a cloud load balancer) to terminate TLS and enforce authentication, and bind `--host` to an interface reachable only by that proxy.

When bound to a loopback address, the server accepts only `Host` headers matching `localhost` or a loopback IP such as `127.0.0.1` or `[::1]` (with any port) to block browser DNS-rebinding attacks. Binding to a non-loopback address disables this `Host` check. That includes `--host 0.0.0.0` inside a container whose port is published only on the host's loopback interface, where local browser pages could otherwise reach it via DNS rebinding, so configure your proxy to validate `Host`. Any `POST` whose `Content-Type` is not `application/json` receives 415: browsers can send form-encoded cross-origin POSTs without permission, whereas `application/json` triggers a CORS preflight request that the server declines.

Even behind valid JSON requests, unauthenticated callers can consume CPU and memory:

- Requests larger than `payload_limit` bytes (default 2,000,000, matching `text-embeddings-inference`) receive 413 before JSON parsing, checked via `Content-Length` or while reading the body stream. Because a 2 MB payload can still spend seconds and hundreds of megabytes in tokenization before failing `max_position_embeddings`, lower `--payload_limit` to fit your expected prompt size.
- Per-request compute scales with the number of prompts times `n` times `max_tokens`, bounded by `max_client_batch_size` and `max_position_embeddings`.
- `max_concurrent_requests` caps total active and queued requests in memory. Disconnected client requests still run to completion once started.
