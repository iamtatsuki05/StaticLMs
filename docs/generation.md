# Fast generation on a CPU

`StaticLMGenerator` generates text with a saved `StaticLMForCausalLM` on a backend you pick by name. The `onnx` backend runs the model exported to ONNX in ONNX Runtime, which makes a decode step faster on a CPU than PyTorch and gives the same greedy tokens.

```python
from transformers import AutoTokenizer

from staticlm import StaticLMGenerator

tokenizer = AutoTokenizer.from_pretrained('path/to/model')
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx')
ids = tokenizer(['The weather is'], return_tensors='np')['input_ids']
print(tokenizer.batch_decode(generator.generate(ids, max_new_tokens=64)))
```

`generate` returns a numpy array of the prompt and the new tokens, as `StaticLMForCausalLM.generate` returns a tensor. It is greedy unless `do_sample=True`.

## Choose a backend

| `backend` | Runs the model in | Install | Use it for |
|---|---|---|---|
| `torch` (default) | PyTorch, through `StaticLMForCausalLM.from_pretrained` and its forward with a cache | nothing extra | the same greedy tokens as `generate`, on any device PyTorch supports |
| `onnx` | ONNX Runtime, from `onnx/model.onnx` | `pip install 'staticlm[onnx]'` | faster generation on a CPU |

On an x86 CPU (AMD EPYC 7313P, batch 1, greedy, random weights), a decode step of the model exported this way took 1.6 ms with ONNX Runtime on 1 thread against 4.0 ms with PyTorch's `generate`, for the baseline configuration (`learned` input and output, 4 GPT-2 layers of width 256, 29,528 tokens). Measure your own model with your own thread count before you rely on a number.

Both backends pick tokens the same way: the backend scores the next token, and `StaticLMGenerator` picks it with numpy. The greedy tokens of `torch` equal those of `StaticLMForCausalLM.generate`. With `do_sample=True`, the generator divides the scores by `temperature`, keeps the `top_k` highest and the fewest tokens whose probabilities sum to at least `top_p`, and draws with `numpy.random.default_rng(seed)`. The same seed gives the same tokens on the same backend. Across backends the scores differ by about 1e-6, so a draw near a tie can pick another token; the samples also differ from those `generate` draws with torch.

A row ends at the checkpoint's `eos_token_id`, or the `eos_token_id` you pass. A row that ends is filled with the pad token, as `generate` fills it, until every row has ended.

The generator does not support:

- a padded batch: the rows must have the same length. An `attention_mask` with a 0 raises `ValueError`.
- a prompt and new tokens that need more positions than the Transformer's `max_position_embeddings`: raises `ValueError` before generating.
- beam search, stopping criteria and `repetition_penalty`. The generation config's other settings are not read.
- masked language models.

## Export to ONNX

`export_onnx_model` exports a saved model and writes two files into its directory:

```python
from staticlm import export_onnx_model

export_onnx_model('path/to/model')
```

- `onnx/model.onnx`: the model's forward, with the past keys and values as inputs and the present ones as outputs. The batch size, the input length and the past length are dynamic, so the same graph takes the whole prompt in one run and then one token per run. It is exported in float32 with the dynamo exporter (`torch.onnx.export(..., dynamo=True)`) at opset 20, which ONNX Runtime 1.20 and later run.
- `onnx/export_config.json`: the opset, the versions of torch, onnx, onnxscript and onnxruntime, and the names of the inputs and outputs.

`export_onnx_model('user/model', push_to_hub=True, create_pr=True)` exports a Hugging Face Hub model and uploads `onnx/` to its repository, as a pull request with `create_pr`.

`StaticLMGenerator.from_pretrained(..., backend='onnx')` looks for the ONNX file under the model's root and then under `onnx/`, as sentence-transformers does. When there is none, it exports the model in memory, logs a warning, and asks you to save the export with `export_onnx_model`, so that the next load does not export again. A model of 2 GiB of weights or more cannot be exported: ONNX would need external data, which the export does not write.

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

More threads do not always help at batch 1: each decode step is a few small matrix-vector products, and threads add their own overhead. On the x86 CPU above, with an earlier graph of a fixed one-token step (not the graph `export_onnx_model` writes, whose thread scaling is not measured on x86 yet), the fastest count was 4 threads for the baseline configuration (0.75 ms per step against 1.61 ms on 1 thread) and 2 threads for the smaller output layers, such as `small_only` with 64 learned columns (0.64 ms against 0.76 ms). Start from these and measure on your machine: ONNX Runtime's default uses every physical core, which can be slower than 2 or 4.

## Add a backend

See [extending.md](extending.md#add-a-generation-backend).
