# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = [
#     "staticlms[onnx] @ git+https://github.com/iamtatsuki05/StaticLMs",
# ]
# ///
"""Export a saved RWKV-7 (`mixer_body`) causal language model to ONNX and run greedy CPU generation.

`export_onnx_model` writes four ONNX graphs sharing `onnx/weights.bin` into the model directory. Passing
`--quantize output` also calls `export_dynamic_quantized_onnx_model(..., layers='output')` to quantize the output
head to int8. On the `onnx` backend, `StaticLMTextGenerator` prefills the prompt in 64- and 16-token chunks and
then decodes one token per step from the recurrent state. The script prints elapsed time, the generated text, and
whether the `torch` and `onnx` outputs match (expected in float32). One run on your machine is not a benchmark.

Pass `--add_start_token true` if the model was trained with `add_special_tokens: true` (which prepends `[CLS]` for
potion tokenizers), or `false` otherwise. This flag is required so the script never guesses how training texts began.

    uv run examples/generate_rwkv7_cpu.py path/to/model --add_start_token true
    uv run examples/generate_rwkv7_cpu.py path/to/model --add_start_token true --quantize output --num_threads 1
"""

import argparse
import time

import numpy as np

from staticlms import StaticLMTextGenerator, export_dynamic_quantized_onnx_model, export_onnx_model

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('model', help='directory of a saved StaticLMForCausalLM with an RWKV-7 body, with its tokenizer')
parser.add_argument('--prompt', default='the history of')
parser.add_argument('--max_new_tokens', type=int, default=64)
parser.add_argument(
    '--add_start_token',
    choices=['true', 'false'],
    required=True,
    help='true if the model was trained with the start token',
)
parser.add_argument('--quantize', choices=['output'], help='run the graphs with the output layer in int8')
parser.add_argument(
    '--num_threads',
    type=int,
    help="ONNX Runtime's threads (default: the smaller of 4 and the usable CPUs; 0: its own)",
)
args = parser.parse_args()
start_token = args.add_start_token == 'true'

export_onnx_model(args.model)
if args.quantize:
    export_dynamic_quantized_onnx_model(args.model, layers=args.quantize)
onnx_kwargs = {'num_threads': args.num_threads} | ({'quantize': args.quantize} if args.quantize else {})

tokens = {}
for backend, model_kwargs in [('torch', {}), ('onnx', onnx_kwargs)]:
    text_generator = StaticLMTextGenerator.from_pretrained(
        args.model, backend=backend, model_kwargs=model_kwargs, add_start_token=start_token
    )
    prompt_ids = np.array(text_generator.encode([args.prompt]))
    text_generator.generator.generate(
        prompt_ids, max_new_tokens=4, do_sample=False
    )  # warm up: the first run is slower
    start = time.perf_counter()
    tokens[backend] = text_generator.generator.generate(
        prompt_ids, max_new_tokens=args.max_new_tokens, do_sample=False
    )
    seconds = time.perf_counter() - start
    new_tokens = tokens[backend].shape[1] - prompt_ids.shape[1]
    print(f'{backend}: {new_tokens} new tokens in {seconds:.3f} s ({new_tokens / seconds:.1f} tokens/s)')

print(args.prompt + text_generator(args.prompt, max_new_tokens=args.max_new_tokens, do_sample=False)[0])
print(f'equal tokens: {np.array_equal(tokens["torch"], tokens["onnx"])}')
