"""Check that the staticlm models compute the same logits and loss as the preliminary `sd.py` models.

With the same weights and inputs, in float32:

- `ReScanDecoder` against `Span` (mode span, plan true, target c), for every backbone and conditioning.
- `StaticLM` against `Direct`, for every `--in_table` and for 0 and 2 layers.

Every prelim weight is randomized first, then copied into the staticlm model. With `output` / `lm_output` set, the
inputs, weights and reference outputs are written to `.npz` files so that `tests/staticlm/model/test_prelim_parity.py`
can repeat the comparison without `sd.py`.

Usage:
    uv run python scripts/tools/check_prelim_parity.py --sd_path /path/to/prelim/sd.py \
        --output tests/staticlm/model/data/prelim_parity.npz \
        --lm_output tests/staticlm/model/data/prelim_lm_parity.npz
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
from transformers import AutoConfig, AutoModel, PreTrainedModel

import staticlm  # noqa: F401  # registers the models with AutoConfig / AutoModel
from staticlm.common.utils.cli_utils import load_cli_config
from staticlm.common.utils.logging_utils import configure_cli_logging

VOCAB_SIZE, STATIC_DIM, HIDDEN_SIZE, LENGTH, BATCH = 37, 12, 16, 8, 4

BACKBONE_CASES = [('transformer', 1), ('transformer', 4), ('transformer', 0), ('gru', 1), ('lstm', 1)]
CONDITIONING_TO_PRELIM = {'raw': ('z', False), 'show_rows': ('z', True), 'residual': ('res', False)}
ARCH_TO_PRELIM = {'transformer': 'tf', 'gru': 'gru', 'lstm': 'lstm'}
INPUT_EMBEDDINGS = ['learned', 'static', 'static_small', 'static_unit', 'small_only']
LM_LAYERS = [0, 2]

KeyRules = list[tuple[str, str]]


def backbone_rules(prelim: str, target: str) -> KeyRules:
    """Rules for a prelim `Stack` or `Rnn` under the prefix `prelim`, renamed to a backbone under `target`."""
    p = re.escape(prelim)
    return [
        (rf'^{p}pos\.weight$', f'{target}position_embedding.weight'),
        (rf'^{p}blocks\.(\d+)\.n1\.', rf'{target}layers.\1.norm1.'),
        (rf'^{p}blocks\.(\d+)\.n2\.', rf'{target}layers.\1.norm2.'),
        (rf'^{p}blocks\.(\d+)\.att\.qkv\.', rf'{target}layers.\1.attn.qkv.'),
        (rf'^{p}blocks\.(\d+)\.att\.o\.', rf'{target}layers.\1.attn.out.'),
        (rf'^{p}blocks\.(\d+)\.ff\.(\d+)\.', rf'{target}layers.\1.mlp.\2.'),
        (rf'^{p}norm\.', f'{target}norm.'),
        (rf'^{p}rnn\.', f'{target}rnn.'),
    ]


# Prelim parameter name -> staticlm name. Keys not listed (Eu, gk, Wo, log_s, Ecz in `Span`, E in `Direct`, and the
# unused position embedding of a zero-layer stack) have no counterpart and are dropped.
RESCAN_RULES: KeyRules = [
    (r'^Ec$', 'static_table'),
    (r'^tok\.weight$', 'token_embedding.weight'),
    (r'^offs\.weight$', 'offset_embedding.weight'),
    (r'^Wc\.weight$', 'conditioning.sentence_proj.weight'),
    (r'^tok_s\.weight$', 'conditioning.row_proj.weight'),
    *backbone_rules('real.', 'backbone.'),
    (r'^out\.', 'lm_head.'),
]
LM_RULES: KeyRules = [
    (r'^emb\.weight$', 'input_embedding.embedding.weight'),
    (r'^small\.weight$', 'input_embedding.small.weight'),
    (r'^proj\.', 'input_embedding.proj.'),
    (r'^bos$', 'input_embedding.bos'),
    *backbone_rules('stack.', 'backbone.'),
    (r'^out\.', 'lm_head.'),
]


class ParityArguments(BaseModel):
    model_config = ConfigDict(extra='forbid')

    sd_path: Path
    output: Path | None = None
    lm_output: Path | None = None
    tolerance: float = 1e-5
    seed: int = 0


def load_sd(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location('prelim_sd', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot import {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def convert_state_dict(
    prelim_state: dict[str, torch.Tensor], target_keys: set[str], rules: KeyRules
) -> dict[str, torch.Tensor]:
    """Rename prelim parameters to staticlm names, keeping only names the target has."""
    converted = {}
    for key, value in prelim_state.items():
        for pattern, replacement in rules:
            new_key, n = re.subn(pattern, replacement, key)
            if n and new_key in target_keys:
                converted[new_key] = value
                break
    return converted


def randomize(module: torch.nn.Module) -> None:
    with torch.no_grad():
        for p in module.parameters():
            # Default LayerNorm weights are all ones and zeros, which would hide a swapped mapping.
            p.normal_(0.0, 0.3)
    module.eval()


def load_converted(
    config: dict[str, Any], prelim: torch.nn.Module, rules: KeyRules, table: torch.Tensor
) -> tuple[PreTrainedModel, dict[str, torch.Tensor]]:
    """Build the staticlm model described by `config` and load the renamed prelim weights and `table` into it."""
    model = AutoModel.from_config(AutoConfig.for_model(**config)).eval()
    target_keys = set(model.state_dict())
    state = convert_state_dict(prelim.state_dict(), target_keys, rules)
    state['static_table'] = table
    missing = target_keys - set(state)
    if missing:
        raise KeyError(f'No prelim weights for {sorted(missing)}')
    model.load_state_dict(state)
    return model, state


def compare(
    name: str,
    config: dict[str, Any],
    state: dict[str, torch.Tensor],
    model: PreTrainedModel,
    x: torch.Tensor,
    prelim_logits: torch.Tensor,
    prelim_loss: torch.Tensor,
) -> dict[str, Any]:
    with torch.no_grad():
        out = model(x, labels=x)
    return {
        'name': name,
        'config': config,
        'state': state,
        'input_ids': x,
        'prelim_logits': prelim_logits,
        'prelim_loss': prelim_loss.item(),
        'logits_diff': (out.logits - prelim_logits).abs().max().item(),
        'loss_diff': abs(out.loss.item() - prelim_loss.item()),
    }


def batch(seed: int) -> torch.Tensor:
    return torch.randint(0, VOCAB_SIZE, (BATCH, LENGTH), generator=torch.Generator().manual_seed(seed + 1))


def build_rescan_case(
    sd: ModuleType, backbone: str, num_layers: int, conditioning: str, table: torch.Tensor, seed: int
) -> dict[str, Any]:
    cond, tok_static = CONDITIONING_TO_PRELIM[conditioning]
    prelim_args = argparse.Namespace(
        mode='span', plan='true', target='c', cond=cond, tok_static=tok_static, arch=ARCH_TO_PRELIM[backbone],
        layers=num_layers, width=HIDDEN_SIZE, K=LENGTH, T=LENGTH, gamma=0.7, noise=0.0, plan_layers=1, lam=1.0,
    )  # fmt: skip
    torch.manual_seed(seed)
    prelim = sd.Span(prelim_args, VOCAB_SIZE, table, torch.nn.functional.normalize(table, dim=1))
    randomize(prelim)
    config: dict[str, Any] = {
        'model_type': 'rescan',
        'vocab_size': VOCAB_SIZE,
        'static_dim': STATIC_DIM,
        'hidden_size': HIDDEN_SIZE,
        'num_layers': num_layers,
        'max_positions': LENGTH,
        'backbone': backbone,
        'conditioning': conditioning,
    }
    model, state = load_converted(config, prelim, RESCAN_RULES, table)
    x = batch(seed)
    with torch.no_grad():
        prelim_logits = prelim.logits(x)[0]
        prelim_loss = torch.nn.functional.cross_entropy(prelim_logits.reshape(-1, VOCAB_SIZE), x.reshape(-1))
    return compare(f'{backbone}{num_layers}_{conditioning}', config, state, model, x, prelim_logits, prelim_loss)


def build_lm_case(
    sd: ModuleType, input_embedding: str, num_layers: int, table: torch.Tensor, seed: int
) -> dict[str, Any]:
    # The same choice of table and small width as `sd.py` main() for each --in_table.
    unit = torch.nn.functional.normalize(table, dim=1)
    prelim_table = {'learned': None, 'small_only': None, 'static_unit': unit}.get(input_embedding, table)
    small = 64 if input_embedding in ('static_small', 'small_only') else 0
    torch.manual_seed(seed)
    prelim = sd.Direct(VOCAB_SIZE, HIDDEN_SIZE, num_layers, LENGTH, prelim_table, small)
    randomize(prelim)
    config: dict[str, Any] = {
        'model_type': 'static_lm',
        'vocab_size': VOCAB_SIZE,
        'static_dim': STATIC_DIM,
        'hidden_size': HIDDEN_SIZE,
        'num_layers': num_layers,
        'max_positions': LENGTH,
        'input_embedding': input_embedding,
    }
    model, state = load_converted(config, prelim, LM_RULES, table)
    x = batch(seed)
    with torch.no_grad():
        prelim_logits = prelim.logits(x)
        prelim_loss = prelim(x)[0]
    return compare(f'lm{num_layers}_{input_embedding}', config, state, model, x, prelim_logits, prelim_loss)


def save_reference(cases: list[dict[str, Any]], path: Path) -> None:
    arrays: dict[str, np.ndarray] = {}
    for case in cases:
        name = case['name']
        arrays[f'{name}/config'] = np.array(json.dumps(case['config']))
        arrays[f'{name}/input_ids'] = case['input_ids'].numpy()
        arrays[f'{name}/prelim_logits'] = case['prelim_logits'].numpy()
        arrays[f'{name}/prelim_loss'] = np.array(case['prelim_loss'])
        for key, value in case['state'].items():
            arrays[f'{name}/state/{key}'] = value.numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)  # type: ignore[arg-type]  # the stubs match **arrays against allow_pickle: bool


def report(cases: list[dict[str, Any]]) -> float:
    worst = 0.0
    for case in cases:
        worst = max(worst, case['logits_diff'], case['loss_diff'])
        print(
            f'{case["name"]:24s} max|dlogits|={case["logits_diff"]:.2e}  |dloss|={case["loss_diff"]:.2e}  '
            f'loss={case["prelim_loss"]:.4f}'
        )
    return worst


def main(config_file_path: str | Path | None = None, **kwargs: Any) -> None:
    args = ParityArguments.model_validate(load_cli_config(config_file_path, **kwargs))
    sd = load_sd(args.sd_path)
    raw = torch.randn(VOCAB_SIZE, STATIC_DIM, generator=torch.Generator().manual_seed(args.seed))
    table = raw / raw.norm(dim=1).median()
    rescan_cases = [
        build_rescan_case(sd, backbone, num_layers, conditioning, table, args.seed)
        for backbone, num_layers in BACKBONE_CASES
        for conditioning in CONDITIONING_TO_PRELIM
    ]
    lm_cases = [
        build_lm_case(sd, input_embedding, num_layers, table, args.seed)
        for input_embedding in INPUT_EMBEDDINGS
        for num_layers in LM_LAYERS
    ]
    worst = max(report(rescan_cases), report(lm_cases))
    print(f'worst={worst:.2e} tolerance={args.tolerance:.0e} -> {"PASS" if worst <= args.tolerance else "FAIL"}')
    for cases, path in ((rescan_cases, args.output), (lm_cases, args.lm_output)):
        if path is not None:
            save_reference(cases, path)
            print(f'wrote {path}')
    if worst > args.tolerance:
        raise SystemExit(1)


if __name__ == '__main__':
    configure_cli_logging()
    fire.Fire(main)
