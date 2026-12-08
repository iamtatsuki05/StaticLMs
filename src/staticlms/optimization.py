from collections.abc import Callable, Mapping, MutableMapping, Sequence
from typing import Any

import torch
from torch import nn
from transformers.pytorch_utils import Conv1D

ADAM = 'adam'
MUON = 'muon'


class ChainedOptimizer(torch.optim.Optimizer):
    """Several optimizers stepped together, each over its own parameters.

    `param_groups` holds the member optimizers' own group dicts, so a learning-rate scheduler built on this
    optimizer scales every member's learning rate by the same factor.

    Args:
        optimizers: Member optimizers by name. The first one's first group is the one the Trainer reports as
            `learning_rate`.
    """

    def __init__(self, optimizers: dict[str, torch.optim.Optimizer]) -> None:
        self.optimizers = optimizers
        # Some schedules read `defaults['lr']`; it is the rate the Trainer reports as `learning_rate`.
        super().__init__(self._member_groups(), {'lr': self._member_groups()[0]['lr']})
        self.param_groups = self._member_groups()

    def _member_groups(self) -> list[dict[str, Any]]:
        return [group for optimizer in self.optimizers.values() for group in optimizer.param_groups]

    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for optimizer in self.optimizers.values():
            optimizer.step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.keys() != self.optimizers.keys():
            raise ValueError(
                f'the saved optimizer state is for {sorted(state_dict)}, this run uses {sorted(self.optimizers)}; '
                'a checkpoint cannot be resumed with a different use_muon setting'
            )
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state_dict[name])
        # Loading replaces the members' group dicts (accelerate reloads the state when it wraps the optimizer),
        # and a scheduler must keep writing `lr` into the dicts the members read.
        self.param_groups = self._member_groups()


class LinearOrientedMuon(torch.optim.Muon):
    """`torch.optim.Muon` subclass that transposes `(in, out)` weights (such as GPT-2 `Conv1D`) to `(out, in)` views.

    Muon scales updates by `sqrt(max(1, rows / cols))`, so transposing `(in, out)` views matches `nn.Linear` scaling.

    Args:
        params: Trainable 2D weight matrices.
        transposed: Subset of `params` stored in `(in, out)` layout.
        lr: Peak learning rate.
        momentum: Momentum coefficient.
        weight_decay: Decoupled weight decay.
    """

    def __init__(
        self,
        params: Sequence[torch.Tensor],
        transposed: Sequence[torch.Tensor],
        lr: float,
        momentum: float,
        weight_decay: float,
    ) -> None:
        super().__init__(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
        self.transposed = {id(p) for p in transposed}

    def _init_group(
        self,
        group: MutableMapping[str, Any],
        params_with_grad: list[torch.Tensor],
        grads: list[torch.Tensor],
        muon_momentum_bufs: list[torch.Tensor],
    ) -> bool:
        has_complex = super()._init_group(group, params_with_grad, grads, muon_momentum_bufs)
        for i, p in enumerate(params_with_grad):
            if id(p) in self.transposed:
                # Views: Muon updates the parameter and its momentum buffer in place.
                params_with_grad[i], grads[i], muon_momentum_bufs[i] = p.T, grads[i].T, muon_momentum_bufs[i].T
        return has_complex


def muon_parameter_names(model: nn.Module) -> list[str]:
    """Names of the trained weight matrices Muon updates: every `nn.Linear` weight, and every `Conv1D` weight of a
    GPT-2 Transformer, except task output heads (`model.lm_head` and `model.classifier`).

    Embedding tables, the vocabulary or classification head (`model.lm_head` or `model.classifier` when it is an
    `nn.Linear`), recurrent weights, biases and normalization weights stay with the Trainer's optimizer, as in the
    Muon reference setups.
    """
    excluded = {getattr(model, 'lm_head', None), getattr(model, 'classifier', None)}
    names = []
    for module_name, module in model.named_modules():
        if not isinstance(module, (nn.Linear, Conv1D)) or module in excluded:
            continue
        if module.weight.requires_grad:
            names.append(f'{module_name}.weight')
    return names


def build_muon_optimizer(
    model: nn.Module,
    other_cls: type[torch.optim.Optimizer],
    other_kwargs: dict[str, Any],
    decay_names: list[str],
    weight_decay: float,
    muon_learning_rate: float,
    muon_momentum: float,
) -> ChainedOptimizer:
    """Muon for the weight matrices of `muon_parameter_names`, `other_cls` for every other trained parameter.

    A `Conv1D` weight gets the update of the same layer written as `nn.Linear` (`LinearOrientedMuon`).

    Args:
        model: Model to train.
        other_cls: Optimizer class for the parameters Muon does not take (the Trainer's `optim`).
        other_kwargs: Its keyword arguments, including the learning rate.
        decay_names: Parameters that get weight decay under `other_cls`.
        weight_decay: Decoupled weight decay, for Muon's matrices and for `decay_names`.
        muon_learning_rate: Peak learning rate of Muon.
        muon_momentum: Momentum of Muon.

    Raises:
        ValueError: The model has no weight matrix for Muon.
    """
    muon_names = set(muon_parameter_names(model))
    if not muon_names:
        raise ValueError('use_muon needs at least one trained nn.Linear weight besides the vocabulary projection')
    trained = {name: p for name, p in model.named_parameters() if p.requires_grad}
    others = {name: p for name, p in trained.items() if name not in muon_names}
    groups = [
        {'params': [p for name, p in others.items() if name in decay_names], 'weight_decay': weight_decay},
        {'params': [p for name, p in others.items() if name not in decay_names], 'weight_decay': 0.0},
    ]
    conv1d = [trained[name] for name in muon_names if isinstance(model.get_submodule(name[: -len('.weight')]), Conv1D)]
    muon = LinearOrientedMuon(
        [trained[name] for name in sorted(muon_names)],
        conv1d,
        lr=muon_learning_rate,
        momentum=muon_momentum,
        weight_decay=weight_decay,
    )
    return ChainedOptimizer({ADAM: other_cls([g for g in groups if g['params']], **other_kwargs), MUON: muon})


def _component_modules(model: nn.Module) -> dict[str, tuple[str, ...]]:
    component_modules: Callable[[], dict[str, tuple[str, ...]]] | None = getattr(model, 'component_modules', None)
    if component_modules is None:
        raise ValueError(
            f'learning_rate_multipliers needs a model that declares its components (a static_lm model), not '
            f'{type(model).__name__}'
        )
    return component_modules()


def parameter_components(model: nn.Module, multipliers: Mapping[str, float]) -> dict[str, str | None]:
    """The name of `multipliers` that sets the rate of each trained parameter of `model`, by parameter name: the
    most specific of those whose modules (`component_modules` of the model) hold it, `body.conv` before `body`;
    `None` for a parameter none of them holds.

    Raises:
        ValueError: The model declares no components (it is not a `static_lm` model), `multipliers` names one it
            does not have or one without trained parameters, or a trained parameter lies in no top-level component
            (a wrapper such as FSDP renamed it).
    """
    modules = _component_modules(model)
    unknown = sorted(multipliers.keys() - modules.keys())
    if unknown:
        raise ValueError(
            f'learning_rate_multipliers: {type(model).__name__} has no component {", ".join(map(repr, unknown))}; '
            f'its components are {", ".join(map(repr, modules))}'
        )
    held = {
        name: {f'{path}.{p}' for path in paths for p, _ in model.get_submodule(path).named_parameters()}
        for name, paths in modules.items()
    }
    trained = [name for name, p in model.named_parameters() if p.requires_grad]
    outside = [p for p in trained if not any(p in held[name] for name in modules if '.' not in name)]
    if outside:
        raise ValueError(f'learning_rate_multipliers: the parameters {outside} lie in no component of the model')
    empty = [name for name in multipliers if not held[name] & set(trained)]
    if empty:
        raise ValueError(f'learning_rate_multipliers: the components {sorted(empty)} have no trained parameter')
    return {
        p: max((name for name in multipliers if p in held[name]), key=lambda name: name.count('.'), default=None)
        for p in trained
    }


def scale_component_rates(
    optimizer: torch.optim.Optimizer, model: nn.Module, multipliers: Mapping[str, float]
) -> None:
    """Train the parameters of each component in `multipliers` at that multiple of the rate of their group; a
    parameter in several (`body` and `body.conv`) takes the most specific one's (`parameter_components`).

    Each group of each member optimizer keeps the parameters at the unscaled rate; after all of them come, for each
    group in order and each named component in the model's order (`component_modules`), a copy of the group with
    that component's parameters and its rate times the multiplier. Empty groups are dropped. A schedule, made after
    this, scales every group from its own starting rate, so the multipliers hold at every step, and the groups and
    their order depend only on the model and `multipliers`, which a resumed run must repeat. Call it before any
    step, when the optimizer holds no state.

    Raises:
        ValueError: See `parameter_components`.
    """
    owner = parameter_components(model, multipliers)
    names = {id(p): name for name, p in model.named_parameters()}
    scaled = [name for name in _component_modules(model) if name in multipliers]
    members = list(optimizer.optimizers.values()) if isinstance(optimizer, ChainedOptimizer) else [optimizer]
    for member in members:
        for group in list(member.param_groups):
            parts = {c: [p for p in group['params'] if owner[names[id(p)]] == c] for c in scaled}
            group['params'] = [p for p in group['params'] if owner[names[id(p)]] is None]
            for component, params in parts.items():
                if params:
                    member.add_param_group({**group, 'params': params, 'lr': group['lr'] * multipliers[component]})
        member.param_groups[:] = [group for group in member.param_groups if group['params']]
    if isinstance(optimizer, ChainedOptimizer):
        optimizer.param_groups = optimizer._member_groups()
