"""Write models of the scaling grid's sizes with random weights, for the analyses of time and memory, which do not
depend on what the weights hold (`staticlms_research.analyses` latency, prefill, throughput, memory, profile).

    python research/tools/ladder_models.py OUT --tokenizer RUN_DIR [--bodies lfm2 llama] [--families static twin]
        [--sizes S0 ... S7]

writes `OUT/<family>_<body>_<size>/`: the model of the grid's config at that size (`Size.lfm2_config`, or
`config/model/lm_llama.json` with the size's overrides), its family's input layer, seed 0, and the tokenizer of
`RUN_DIR`. A directory that holds `model.safetensors` is left as it is.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from staticlms import StaticLMConfig, StaticLMForCausalLM
from staticlms_research.scaling import FAMILIES, GRID_FAMILIES, INPUTS, SIZE, Size

BODIES = ('lfm2', 'llama')
"""The bodies the analyses export to ONNX (`staticlms.export_onnx_model`); not the recipe's `rwkv7`, whose mixer body
the export refuses."""

LLAMA_CONFIG = Path(__file__).parents[1] / 'config' / 'model' / 'lm_llama.json'


def model_config(size: Size, body: str, family: str) -> dict[str, Any]:
    if body == 'lfm2':
        config = size.lfm2_config()
    else:
        config = json.loads(LLAMA_CONFIG.read_text())
        config['text_config'] |= {
            'hidden_size': size.d_model,
            'num_hidden_layers': size.n_layer,
            'num_attention_heads': size.heads,
            'num_key_value_heads': size.heads,
            'intermediate_size': size.intermediate,
        }
    key, value = INPUTS[FAMILIES[family].input].overrides.split('=')
    return config | {key: value}


def write(out: Path, size: Size, body: str, family: str, tokenizer: str) -> Path:
    directory = out / f'{family}_{body}_{size.name}'
    if (directory / 'model.safetensors').exists():
        return directory
    torch.manual_seed(0)
    StaticLMForCausalLM(StaticLMConfig(**model_config(size, body, family))).save_pretrained(directory)
    AutoTokenizer.from_pretrained(tokenizer).save_pretrained(directory)
    return directory


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('out', type=Path)
    parser.add_argument('--tokenizer', required=True, help='A run directory whose tokenizer the models take.')
    parser.add_argument('--bodies', nargs='+', choices=BODIES, default=list(BODIES))
    parser.add_argument('--families', nargs='+', choices=GRID_FAMILIES, default=list(GRID_FAMILIES))
    parser.add_argument('--sizes', nargs='+', choices=list(SIZE), default=list(SIZE))
    args = parser.parse_args(argv)
    for body in args.bodies:
        for family in args.families:
            for size in args.sizes:
                print(write(args.out, SIZE[size], body, family, args.tokenizer))


if __name__ == '__main__':
    main()
