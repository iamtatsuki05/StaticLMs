# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = [
#     "staticlm[onnx] @ git+https://github.com/iamtatsuki05/staticlm",
# ]
# ///
"""Export a saved causal language model to ONNX, and generate from one prompt with PyTorch and with ONNX Runtime.

`export_onnx_model` writes `onnx/model.onnx` into the model's directory. `StaticLMGenerator` then generates greedily
on the `torch` and the `onnx` backend; the script prints the time of each and whether their tokens are equal, which
they are for a float32 model. One run on your machine is not a benchmark: see docs/en/guides/generation.md for measured
decode steps and the thread counts to try. onnxruntime has no wheel for Python 3.15 yet.

    uv run examples/generate_onnx.py outputs/causal_lm
    uv run examples/generate_onnx.py outputs/causal_lm --prompt 'The river' --max_new_tokens 128 --num_threads 2
"""

import argparse
import time

import numpy as np
from transformers import AutoTokenizer

from staticlm import StaticLMGenerator, export_onnx_model

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('model', help='directory of a saved StaticLMForCausalLM, with its tokenizer')
parser.add_argument('--prompt', default='The history of')
parser.add_argument('--max_new_tokens', type=int, default=64)
parser.add_argument(
    '--num_threads',
    type=int,
    help="ONNX Runtime's threads (default: the smaller of 4 and the usable CPUs; 0: its own)",
)
args = parser.parse_args()

export_onnx_model(args.model)
tokenizer = AutoTokenizer.from_pretrained(args.model)
# Without add_special_tokens=False the prompt would end in [SEP], which ends a text.
input_ids = tokenizer([args.prompt], add_special_tokens=False, return_tensors='np')['input_ids']

tokens = {}
for backend, model_kwargs in [('torch', {}), ('onnx', {'num_threads': args.num_threads})]:
    generator = StaticLMGenerator.from_pretrained(args.model, backend=backend, model_kwargs=model_kwargs)
    generator.generate(input_ids, max_new_tokens=4)  # warm up: the first run of each backend is slower
    start = time.perf_counter()
    tokens[backend] = generator.generate(input_ids, max_new_tokens=args.max_new_tokens)
    seconds = time.perf_counter() - start
    new_tokens = tokens[backend].shape[1] - input_ids.shape[1]
    print(f'{backend}: {new_tokens} new tokens in {seconds:.3f} s ({new_tokens / seconds:.1f} tokens/s)')

print(tokenizer.decode(tokens['onnx'][0]))
print(f'equal tokens: {np.array_equal(tokens["torch"], tokens["onnx"])}')
