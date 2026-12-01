"""Check that the staticlm models compute the same logits and loss as the preliminary `sd.py` models.

With the same weights and inputs, in float32:

- `ReScanDecoder` against `Span` (mode span, plan true, target c), for every backbone and conditioning.
- `StaticLMForCausalLM` against `Direct`, for every `--in_table` and for 0 and 2 layers.
- `SpanLM` against `Span` (mode span and planner), for every `--plan`, `--cond`, `--target`, with training noise on
  the true plan, and with other `--lam`, `--gamma` and realizer depths. Training-noise cases seed both models the
  same way and run them in training mode.
- `SpanLM` with `plan: flow` against `flow.py` (`Span` with `--plan true` as the realizer plus `PlanFlow`): the
  training loss (realizer cross-entropy on the noisy true plan plus the flow-matching loss) in training mode under
  one seed, the standardization statistics, the planner context of every span, and a flow sample under one seed.
  `flow.py` is read from the directory of `sd_path`. These cases are not written to `lm_output`: the flow head's
  1,024-wide MLP would add about 30 MB per case to the reference file.

Every prelim weight is randomized first, then copied into the staticlm model. With `output` / `lm_output` set, the
inputs, weights and reference outputs are written to `.npz` files so that `tests/staticlm/models/test_prelim_parity.py`
can repeat the comparison without `sd.py`.

Usage:
    uv run python scripts/tools/check_prelim_parity.py --sd_path prelim/sd.py \
        --output tests/staticlm/models/data/prelim_parity.npz \
        --lm_output tests/staticlm/models/data/prelim_lm_parity.npz
"""

import argparse
import importlib.util
import json
import re
import sys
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
SPAN_LENGTH, SPAN_WINDOW = 4, 16  # four spans, so the planner's context spans more than one
PLAN_TO_PRELIM = {'joint': 'joint', 'detach': 'detach', 'free': 'free', 'oracle': 'true'}
SPAN_CONDITIONING_TO_PRELIM = {'residual': 'res', 'raw': 'z'}
TARGET_TO_PRELIM = {'content_order': 'co', 'content': 'c'}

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
    (r'^emb\.weight$', 'static_lm.input_embedding.embedding.weight'),
    (r'^small\.weight$', 'static_lm.input_embedding.small.weight'),
    (r'^proj\.', 'static_lm.input_embedding.proj.'),
    (r'^bos$', 'static_lm.input_embedding.bos'),
    *backbone_rules('stack.', 'static_lm.backbone.'),
    (r'^out\.', 'lm_head.'),
]
SPAN_RULES: KeyRules = [
    (r'^small\.weight$', 'planner.small.weight'),
    (r'^sum_in\.', 'planner.sum_in.'),
    (r'^bos_span$', 'planner.bos'),
    *backbone_rules('planner.', 'planner.backbone.'),
    (r'^plan_out\.', 'plan_head.'),
    (r'^tok\.weight$', 'token_embedding.weight'),
    (r'^Wc\.weight$', 'content_conditioning.sentence_proj.weight'),
    (r'^Wo\.weight$', 'order_conditioning.proj.weight'),
    (r'^log_s$', 'order_conditioning.log_scale'),
    (r'^offs\.weight$', 'offset_embedding.weight'),
    *backbone_rules('real.', 'backbone.'),
    (r'^out\.', 'lm_head.'),
]
# `flow.py` PlanFlow: the planner (same layout as in `Span`) and the velocity MLP.
FLOW_RULES: KeyRules = [
    (r'^small\.weight$', 'planner.small.weight'),
    (r'^sum_in\.', 'planner.sum_in.'),
    (r'^bos$', 'planner.bos'),
    *backbone_rules('planner.', 'planner.backbone.'),
    (r'^mu$', 'flow.code_mean'),
    (r'^sd$', 'flow.code_std'),
    (r'^inp\.', 'flow.inp.'),
    (r'^blocks\.', 'flow.blocks.'),
    (r'^out\.', 'flow.out.'),
]
FLOW_STEPS = 4


class ParityArguments(BaseModel):
    model_config = ConfigDict(extra='forbid')

    sd_path: Path
    output: Path | None = None
    lm_output: Path | None = None
    tolerance: float = 1e-5
    seed: int = 0


def load_flow(sd_path: Path) -> ModuleType:
    """Import `flow.py` next to `sd.py`; it imports `sd` by name, so its directory goes on `sys.path`."""
    sys.path.insert(0, str(sd_path.parent))
    return load_sd(sd_path.parent / 'flow.py')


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


def randomize(module: torch.nn.Module, by_fan_in: bool = False) -> None:
    """Draw every parameter from normal(0, 0.3). With `by_fan_in`, matrices get 0.3 / sqrt(fan-in) instead, so that
    a wide stack (the flow head's 1,024-wide MLP) keeps outputs of order one."""
    with torch.no_grad():
        for p in module.parameters():
            # Default LayerNorm weights are all ones and zeros, which would hide a swapped mapping.
            p.normal_(0.0, 0.3 / p.shape[-1] ** 0.5 if by_fan_in and p.dim() > 1 else 0.3)
    module.eval()


def load_converted(
    config: dict[str, Any],
    prelim_state: dict[str, torch.Tensor],
    rules: KeyRules,
    table: torch.Tensor,
    table_key: str = 'static_table',
) -> tuple[PreTrainedModel, dict[str, torch.Tensor]]:
    """Build the staticlm model described by `config` and load the renamed prelim weights and `table` into it under
    `table_key`."""
    model = AutoModel.from_config(AutoConfig.for_model(**config)).eval()
    target_keys = set(model.state_dict())
    state = convert_state_dict(prelim_state, target_keys, rules)
    state[table_key] = table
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
    prelim_logits: torch.Tensor | None,
    prelim_loss: torch.Tensor,
    train_seed: int | None = None,
) -> dict[str, Any]:
    """Run `model` on `x` and measure the differences. With `train_seed`, run in training mode after seeding torch
    with it, as the prelim reference was."""
    if train_seed is not None:
        model.train()
        torch.manual_seed(train_seed)
    with torch.no_grad():
        out = model(x, labels=x)
    return {
        'name': name,
        'config': config,
        'state': state,
        'input_ids': x,
        'prelim_logits': prelim_logits,
        'prelim_loss': prelim_loss.item(),
        'train_seed': train_seed,
        'logits_diff': 0.0 if prelim_logits is None else (out.logits - prelim_logits).abs().max().item(),
        'loss_diff': abs(out.loss.item() - prelim_loss.item()),
    }


def batch(seed: int, length: int = LENGTH) -> torch.Tensor:
    return torch.randint(0, VOCAB_SIZE, (BATCH, length), generator=torch.Generator().manual_seed(seed + 1))


def build_rescan_case(
    sd: ModuleType, backbone: str, num_hidden_layers: int, conditioning: str, table: torch.Tensor, seed: int
) -> dict[str, Any]:
    cond, tok_static = CONDITIONING_TO_PRELIM[conditioning]
    prelim_args = argparse.Namespace(
        mode='span', plan='true', target='c', cond=cond, tok_static=tok_static, arch=ARCH_TO_PRELIM[backbone],
        layers=num_hidden_layers, width=HIDDEN_SIZE, K=LENGTH, T=LENGTH, gamma=0.7, noise=0.0, plan_layers=1, lam=1.0,
    )  # fmt: skip
    torch.manual_seed(seed)
    prelim = sd.Span(prelim_args, VOCAB_SIZE, table, torch.nn.functional.normalize(table, dim=1))
    randomize(prelim)
    config: dict[str, Any] = {
        'model_type': 'rescan',
        'vocab_size': VOCAB_SIZE,
        'embedding_size': STATIC_DIM,
        'hidden_size': HIDDEN_SIZE,
        'num_hidden_layers': num_hidden_layers,
        'max_position_embeddings': LENGTH,
        'backbone': backbone,
        'conditioning': conditioning,
    }
    model, state = load_converted(config, prelim.state_dict(), RESCAN_RULES, table)
    x = batch(seed)
    with torch.no_grad():
        prelim_logits = prelim.logits(x)[0]
        prelim_loss = torch.nn.functional.cross_entropy(prelim_logits.reshape(-1, VOCAB_SIZE), x.reshape(-1))
    return compare(
        f'{backbone}{num_hidden_layers}_{conditioning}', config, state, model, x, prelim_logits, prelim_loss
    )


def build_lm_case(
    sd: ModuleType, input_embedding: str, num_hidden_layers: int, table: torch.Tensor, seed: int
) -> dict[str, Any]:
    # The same choice of table and small width as `sd.py` main() for each --in_table.
    unit = torch.nn.functional.normalize(table, dim=1)
    prelim_table = {'learned': None, 'small_only': None, 'static_unit': unit}.get(input_embedding, table)
    small = 64 if input_embedding in ('static_small', 'small_only') else 0
    torch.manual_seed(seed)
    prelim = sd.Direct(VOCAB_SIZE, HIDDEN_SIZE, num_hidden_layers, LENGTH, prelim_table, small)
    randomize(prelim)
    config: dict[str, Any] = {
        'model_type': 'static_lm',
        'vocab_size': VOCAB_SIZE,
        'embedding_size': STATIC_DIM,
        'hidden_size': HIDDEN_SIZE,
        'num_hidden_layers': num_hidden_layers,
        'max_position_embeddings': LENGTH,
        'input_embedding': input_embedding,
    }
    model, state = load_converted(config, prelim.state_dict(), LM_RULES, table, 'static_lm.static_table')
    x = batch(seed)
    with torch.no_grad():
        prelim_logits = prelim.logits(x)
        prelim_loss = prelim(x)[0]
    return compare(f'lm{num_hidden_layers}_{input_embedding}', config, state, model, x, prelim_logits, prelim_loss)


def build_span_case(
    sd: ModuleType,
    table: torch.Tensor,
    seed: int,
    plan: str,
    conditioning: str,
    target: str,
    num_hidden_layers: int = 1,
    planner_only: bool = False,
    plan_noise: float = 0.0,
    plan_loss_weight: float = 1.0,
    gamma: float = 0.7,
) -> dict[str, Any]:
    prelim_args = argparse.Namespace(
        mode='planner' if planner_only else 'span', plan=PLAN_TO_PRELIM[plan],
        cond=SPAN_CONDITIONING_TO_PRELIM[conditioning], target=TARGET_TO_PRELIM[target], K=SPAN_LENGTH,
        T=SPAN_WINDOW, gamma=gamma, width=HIDDEN_SIZE, layers=num_hidden_layers, plan_layers=1, noise=plan_noise,
        lam=plan_loss_weight, arch='tf', tok_static=False,
    )  # fmt: skip
    torch.manual_seed(seed)
    prelim = sd.Span(prelim_args, VOCAB_SIZE, table, torch.nn.functional.normalize(table, dim=1))
    randomize(prelim)
    prelim_state = prelim.state_dict()
    if target == 'content' and 'plan_out.weight' in prelim_state:
        # sd.py always predicts both halves; with --target c the order half is never read or regressed.
        prelim_state['plan_out.weight'] = prelim_state['plan_out.weight'][:STATIC_DIM]
        prelim_state['plan_out.bias'] = prelim_state['plan_out.bias'][:STATIC_DIM]
    config: dict[str, Any] = {
        'model_type': 'span_lm',
        'vocab_size': VOCAB_SIZE,
        'embedding_size': STATIC_DIM,
        'hidden_size': HIDDEN_SIZE,
        'num_hidden_layers': num_hidden_layers,
        'planner_layers': 1,
        'max_position_embeddings': SPAN_WINDOW,
        'span_length': SPAN_LENGTH,
        'conditioning': conditioning,
        'plan': plan,
        'target': target,
        'gamma': gamma,
        'plan_loss_weight': plan_loss_weight,
        'plan_noise': plan_noise,
        'planner_only': planner_only,
    }
    model, state = load_converted(config, prelim_state, SPAN_RULES, table)
    x = batch(seed, SPAN_WINDOW)
    train_seed = seed + 2 if plan_noise else None
    if train_seed is not None:
        prelim.train()
        torch.manual_seed(train_seed)
    with torch.no_grad():
        if planner_only:
            prelim_logits, prelim_loss = None, prelim(x)[0]
        elif train_seed is not None:
            # Draw the noise once: forward() would draw it again. With plan=true the loss is the cross-entropy alone.
            prelim_logits = prelim.logits(x)[0]
            prelim_loss = torch.nn.functional.cross_entropy(prelim_logits.reshape(-1, VOCAB_SIZE), x.reshape(-1))
        else:
            prelim_logits, prelim_loss = prelim.logits(x)[0], prelim(x)[0]
    name = f'span_{plan}_{conditioning}_{target}_r{num_hidden_layers}'
    name += '_planner_only' * planner_only + f'_noise{plan_noise}' * bool(plan_noise)
    name += f'_lam{plan_loss_weight}_gamma{gamma}' * (plan_loss_weight != 1.0 or gamma != 0.7)
    return compare(name, config, state, model, x, prelim_logits, prelim_loss, train_seed)


def span_cases(sd: ModuleType, table: torch.Tensor, seed: int) -> list[dict[str, Any]]:
    targets, conditionings = list(TARGET_TO_PRELIM), list(SPAN_CONDITIONING_TO_PRELIM)
    cases = [
        build_span_case(sd, table, seed, plan, conditioning, target)
        for plan in ('joint', 'detach', 'free', 'oracle')
        for conditioning in conditionings
        for target in targets
    ]
    cases += [build_span_case(sd, table, seed, 'oracle', 'residual', target, plan_noise=0.3) for target in targets]
    cases += [build_span_case(sd, table, seed, 'joint', 'residual', target, planner_only=True) for target in targets]
    cases.append(build_span_case(sd, table, seed, 'joint', 'residual', 'content_order', num_hidden_layers=0))
    cases.append(
        build_span_case(sd, table, seed, 'joint', 'residual', 'content_order', plan_loss_weight=0.5, gamma=0.85)
    )
    return cases


def build_flow_case(
    sd: ModuleType, flow: ModuleType, table: torch.Tensor, seed: int, target: str, unconditional: bool
) -> dict[str, Any]:
    code = TARGET_TO_PRELIM[target]
    unit = torch.nn.functional.normalize(table, dim=1)
    realizer_args = argparse.Namespace(
        mode='span', plan='true', cond='res', target=code, K=SPAN_LENGTH, gamma=0.7, width=HIDDEN_SIZE,
        T=SPAN_WINDOW, layers=1, plan_layers=0, noise=0.3, lam=1.0, arch='tf', tok_static=False,
    )  # fmt: skip
    torch.manual_seed(seed)
    realizer = sd.Span(realizer_args, VOCAB_SIZE, table, unit)
    head = flow.PlanFlow(
        VOCAB_SIZE, table, unit, SPAN_LENGTH, 0.7, HIDDEN_SIZE, 1, SPAN_WINDOW, code == 'c', unconditional
    )
    randomize(realizer)
    randomize(head, by_fan_in=True)
    with torch.no_grad():
        # At this scale the 16 context columns of `inp` move the flow loss by only about 1e-3, so a miswired context
        # would hide inside the loss comparison. Scaled up 30 times, the context changes the loss by about 0.2.
        head.inp.weight[:, head.dz : head.dz + HIDDEN_SIZE] *= 30
    x = batch(seed, SPAN_WINDOW)
    with torch.no_grad():  # flow.py's standardization, from these windows instead of 256 random training windows
        z = head.code(x.view(BATCH, -1, SPAN_LENGTH)).reshape(-1, head.dz)
        head.mu.copy_(z.mean(0))
        head.sd.copy_(z.std(0).clamp_min(1e-4))
    config: dict[str, Any] = {
        'model_type': 'span_lm',
        'vocab_size': VOCAB_SIZE,
        'embedding_size': STATIC_DIM,
        'hidden_size': HIDDEN_SIZE,
        'num_hidden_layers': 1,
        'planner_layers': 1,
        'max_position_embeddings': SPAN_WINDOW,
        'span_length': SPAN_LENGTH,
        'conditioning': 'residual',
        'plan': 'flow',
        'target': target,
        'plan_noise': 0.3,
        'flow_unconditional': unconditional,
    }
    model = AutoModel.from_config(AutoConfig.for_model(**config)).eval()
    target_keys = set(model.state_dict())
    state = convert_state_dict(realizer.state_dict(), target_keys, SPAN_RULES)
    state |= convert_state_dict(head.state_dict(), target_keys, FLOW_RULES)
    state['static_table'] = table
    missing = target_keys - set(state)
    if missing:
        raise KeyError(f'No prelim weights for {sorted(missing)}')
    model.load_state_dict(state)
    fitted = AutoModel.from_config(AutoConfig.for_model(**config))
    fitted.load_state_dict(state)
    fitted.fit_to_data(x)
    stats_diff = max(
        (fitted.flow.code_mean - head.mu).abs().max().item(), (fitted.flow.code_std - head.sd).abs().max().item()
    )

    # One training step of flow.py: real(x) draws the plan noise, then pf.loss(x) draws t and the path noise.
    train_seed = seed + 2
    realizer.train()
    head.train()
    torch.manual_seed(train_seed)
    with torch.no_grad():
        prelim_logits = realizer.logits(x)[0]
        prelim_ce = torch.nn.functional.cross_entropy(prelim_logits.reshape(-1, VOCAB_SIZE), x.reshape(-1))
        prelim_loss = prelim_ce + head.loss(x)
    name = f'flow_{target}' + '_unconditional' * unconditional
    case = compare(name, config, state, model, x, prelim_logits, prelim_loss, train_seed)

    # The context the flow head reads, compared on its own as well, then one draw of the sampler for the last span
    # from the same context and seed.
    model.eval()
    head.eval()
    spans = x.view(BATCH, -1, SPAN_LENGTH)
    with torch.no_grad():
        prelim_context = head.context(spans)
        context = model.plan_context(spans, model.span_codes(spans))
        torch.manual_seed(train_seed)
        prelim_sample = head.sample(prelim_context[:, -1], FLOW_STEPS)
        torch.manual_seed(train_seed)
        sample = model.flow.sample(context[:, -1], FLOW_STEPS)
    case['context_diff'] = (context - prelim_context).abs().max().item()
    case['prelim_sample'] = prelim_sample
    case['sample_diff'] = (sample - prelim_sample).abs().max().item()
    case['stats_diff'] = stats_diff
    return case


def save_reference(cases: list[dict[str, Any]], path: Path) -> None:
    arrays: dict[str, np.ndarray] = {}
    for case in cases:
        name = case['name']
        arrays[f'{name}/config'] = np.array(json.dumps(case['config']))
        arrays[f'{name}/input_ids'] = case['input_ids'].numpy()
        if case['prelim_logits'] is not None:
            arrays[f'{name}/prelim_logits'] = case['prelim_logits'].numpy()
        arrays[f'{name}/prelim_loss'] = np.array(case['prelim_loss'])
        if case['train_seed'] is not None:
            arrays[f'{name}/train_seed'] = np.array(case['train_seed'])
        for key, value in case['state'].items():
            arrays[f'{name}/state/{key}'] = value.numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)  # type: ignore[arg-type]  # the stubs match **arrays against allow_pickle: bool


def report(cases: list[dict[str, Any]]) -> float:
    worst = 0.0
    for case in cases:
        extra = {key: case[key] for key in ('context_diff', 'sample_diff', 'stats_diff') if key in case}
        worst = max(worst, case['logits_diff'], case['loss_diff'], *extra.values())
        print(
            f'{case["name"]:50s} max|dlogits|={case["logits_diff"]:.2e}  |dloss|={case["loss_diff"]:.2e}  '
            f'loss={case["prelim_loss"]:.4f}' + ''.join(f'  {key}={value:.2e}' for key, value in extra.items())
        )
    return worst


def main(config_file_path: str | Path | None = None, **kwargs: Any) -> None:
    args = ParityArguments.model_validate(load_cli_config(config_file_path, **kwargs))
    sd = load_sd(args.sd_path)
    raw = torch.randn(VOCAB_SIZE, STATIC_DIM, generator=torch.Generator().manual_seed(args.seed))
    table = raw / raw.norm(dim=1).median()
    rescan_cases = [
        build_rescan_case(sd, backbone, num_hidden_layers, conditioning, table, args.seed)
        for backbone, num_hidden_layers in BACKBONE_CASES
        for conditioning in CONDITIONING_TO_PRELIM
    ]
    lm_cases = [
        build_lm_case(sd, input_embedding, num_hidden_layers, table, args.seed)
        for input_embedding in INPUT_EMBEDDINGS
        if input_embedding != 'static_init'  # not in the preliminary script
        for num_hidden_layers in LM_LAYERS
    ]
    lm_cases += span_cases(sd, table, args.seed)
    flow = load_flow(args.sd_path)
    lm_cases += [
        build_flow_case(sd, flow, table, args.seed, target, unconditional)
        for target in TARGET_TO_PRELIM
        for unconditional in (False, True)
    ]
    worst = max(report(rescan_cases), report(lm_cases))
    print(f'worst={worst:.2e} tolerance={args.tolerance:.0e} -> {"PASS" if worst <= args.tolerance else "FAIL"}')
    stored_lm_cases = [case for case in lm_cases if 'prelim_sample' not in case]
    for cases, path in ((rescan_cases, args.output), (stored_lm_cases, args.lm_output)):
        if path is not None:
            save_reference(cases, path)
            print(f'wrote {path}')
    if worst > args.tolerance:
        raise SystemExit(1)


if __name__ == '__main__':
    configure_cli_logging()
    fire.Fire(main)
