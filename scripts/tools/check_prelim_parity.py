"""Check that `ReScanDecoder` computes the same logits as the preliminary `sd.py` `Span` model.

Builds `Span` (mode span, plan true, target c) for every backbone and conditioning, copies its
weights into a `ReScanDecoder`, and compares logits and cross-entropy on one random batch.
With `output` set, it also writes the inputs, weights and reference logits to an `.npz` file so
that `tests/staticlm/model/test_prelim_parity.py` can repeat the comparison without `sd.py`.

Usage:
    uv run python scripts/tools/check_prelim_parity.py --sd_path /path/to/prelim/sd.py \
        --output tests/staticlm/model/data/prelim_parity.npz
"""

import argparse
import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import fire
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict

from staticlm import ReScanConfig, ReScanDecoder
from staticlm.common.utils.cli_utils import load_cli_config
from staticlm.common.utils.logging_utils import configure_cli_logging

VOCAB_SIZE, STATIC_DIM, HIDDEN_SIZE, LENGTH, BATCH = 37, 12, 16, 8, 4

BACKBONE_CASES = [('transformer', 1), ('transformer', 4), ('transformer', 0), ('gru', 1), ('lstm', 1)]
CONDITIONING_TO_PRELIM = {'raw': ('z', False), 'show_rows': ('z', True), 'residual': ('res', False)}
ARCH_TO_PRELIM = {'transformer': 'tf', 'gru': 'gru', 'lstm': 'lstm'}

# Prelim parameter name -> ReScanDecoder name. Keys not listed (Eu, gk, Wo, log_s, Ecz, and the
# unused position embedding of a zero-layer stack) have no counterpart and are dropped.
KEY_RULES = [
    (r'^Ec$', 'static_table'),
    (r'^tok\.weight$', 'token_embedding.weight'),
    (r'^offs\.weight$', 'offset_embedding.weight'),
    (r'^Wc\.weight$', 'conditioning.sentence_proj.weight'),
    (r'^tok_s\.weight$', 'conditioning.row_proj.weight'),
    (r'^real\.pos\.weight$', 'backbone.position_embedding.weight'),
    (r'^real\.blocks\.(\d+)\.n1\.', r'backbone.layers.\1.norm1.'),
    (r'^real\.blocks\.(\d+)\.n2\.', r'backbone.layers.\1.norm2.'),
    (r'^real\.blocks\.(\d+)\.att\.qkv\.', r'backbone.layers.\1.attn.qkv.'),
    (r'^real\.blocks\.(\d+)\.att\.o\.', r'backbone.layers.\1.attn.out.'),
    (r'^real\.blocks\.(\d+)\.ff\.(\d+)\.', r'backbone.layers.\1.mlp.\2.'),
    (r'^real\.norm\.', 'backbone.norm.'),
    (r'^real\.rnn\.', 'backbone.rnn.'),
    (r'^out\.', 'lm_head.'),
]


class ParityArguments(BaseModel):
    model_config = ConfigDict(extra='forbid')

    sd_path: Path
    output: Path | None = None
    tolerance: float = 1e-5
    seed: int = 0


def load_sd(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location('prelim_sd', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot import {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def convert_state_dict(prelim_state: dict[str, torch.Tensor], target_keys: set[str]) -> dict[str, torch.Tensor]:
    """Rename prelim parameters to `ReScanDecoder` names, keeping only names the target has."""
    converted = {}
    for key, value in prelim_state.items():
        for pattern, replacement in KEY_RULES:
            new_key, n = re.subn(pattern, replacement, key)
            if n and new_key in target_keys:
                converted[new_key] = value
                break
    return converted


def build_case(
    sd: ModuleType, backbone: str, num_layers: int, conditioning: str, table: torch.Tensor, seed: int
) -> dict[str, Any]:
    cond, tok_static = CONDITIONING_TO_PRELIM[conditioning]
    prelim_args = argparse.Namespace(
        mode='span', plan='true', target='c', cond=cond, tok_static=tok_static, arch=ARCH_TO_PRELIM[backbone],
        layers=num_layers, width=HIDDEN_SIZE, K=LENGTH, T=LENGTH, gamma=0.7, noise=0.0, plan_layers=1, lam=1.0,
    )  # fmt: skip
    torch.manual_seed(seed)
    prelim = sd.Span(prelim_args, VOCAB_SIZE, table, torch.nn.functional.normalize(table, dim=1))
    with torch.no_grad():
        for p in prelim.parameters():
            # Default LayerNorm weights are all ones and zeros, which would hide a swapped mapping.
            p.normal_(0.0, 0.3)
    prelim.eval()

    config_fields: dict[str, Any] = {
        'vocab_size': VOCAB_SIZE,
        'static_dim': STATIC_DIM,
        'hidden_size': HIDDEN_SIZE,
        'num_layers': num_layers,
        'max_positions': LENGTH,
        'backbone': backbone,
        'conditioning': conditioning,
    }
    model = ReScanDecoder(ReScanConfig(**config_fields)).eval()
    target_keys = set(model.state_dict())
    state = convert_state_dict(prelim.state_dict(), target_keys)
    missing = target_keys - set(state)
    if missing:
        raise KeyError(f'No prelim weights for {sorted(missing)}')
    model.load_state_dict(state)

    x = torch.randint(0, VOCAB_SIZE, (BATCH, LENGTH), generator=torch.Generator().manual_seed(seed + 1))
    with torch.no_grad():
        prelim_logits = prelim.logits(x)[0]
        prelim_ce = torch.nn.functional.cross_entropy(prelim_logits.reshape(-1, VOCAB_SIZE), x.reshape(-1))
        out = model(x, labels=x)
    assert out.logits is not None and out.loss is not None
    return {
        'name': f'{backbone}{num_layers}_{conditioning}',
        'config': config_fields,
        'state': state,
        'input_ids': x,
        'prelim_logits': prelim_logits,
        'prelim_ce': prelim_ce.item(),
        'logits_diff': (out.logits - prelim_logits).abs().max().item(),
        'ce_diff': abs(out.loss.item() - prelim_ce.item()),
    }


def save_reference(cases: list[dict[str, Any]], path: Path) -> None:
    arrays: dict[str, np.ndarray] = {}
    for case in cases:
        name = case['name']
        arrays[f'{name}/config'] = np.array(json.dumps(case['config']))
        arrays[f'{name}/input_ids'] = case['input_ids'].numpy()
        arrays[f'{name}/prelim_logits'] = case['prelim_logits'].numpy()
        arrays[f'{name}/prelim_ce'] = np.array(case['prelim_ce'])
        for key, value in case['state'].items():
            arrays[f'{name}/state/{key}'] = value.numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)  # type: ignore[arg-type]  # the stubs match **arrays against allow_pickle: bool


def main(config_file_path: str | Path | None = None, **kwargs: Any) -> None:
    args = ParityArguments.model_validate(load_cli_config(config_file_path, **kwargs))
    sd = load_sd(args.sd_path)
    raw = torch.randn(VOCAB_SIZE, STATIC_DIM, generator=torch.Generator().manual_seed(args.seed))
    table = raw / raw.norm(dim=1).median()
    cases = [
        build_case(sd, backbone, num_layers, conditioning, table, args.seed)
        for backbone, num_layers in BACKBONE_CASES
        for conditioning in CONDITIONING_TO_PRELIM
    ]
    worst = 0.0
    for case in cases:
        worst = max(worst, case['logits_diff'], case['ce_diff'])
        print(
            f'{case["name"]:24s} max|dlogits|={case["logits_diff"]:.2e}  |dCE|={case["ce_diff"]:.2e}  CE={case["prelim_ce"]:.4f}'
        )
    print(f'worst={worst:.2e} tolerance={args.tolerance:.0e} -> {"PASS" if worst <= args.tolerance else "FAIL"}')
    if args.output is not None:
        save_reference(cases, args.output)
        print(f'wrote {args.output}')
    if worst > args.tolerance:
        raise SystemExit(1)


if __name__ == '__main__':
    configure_cli_logging()
    fire.Fire(main)
