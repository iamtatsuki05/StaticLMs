"""Tensor parallel training of `StaticLMForCausalLM` with transformers' DTensor tensor-parallel plans.

`shard_model` splits the Transformer's attention and feed-forward layers (and an `lfm2` body's short convolutions)
over the processes of one tensor-parallel group, and splits a `learned` output layer and its loss over the
vocabulary. Everything else (the input layer, the norms, the rotary tables) stays whole on every process. The
processes of the group read the same batch, so the result equals a run on one device up to rounding.
"""

import contextlib
from collections.abc import Callable, Iterator
from functools import partial
from typing import Any, cast

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from transformers.distributed import DistributedConfig
from transformers.distributed.parallel_utils import ALL_PARALLEL_STYLES, _AllReduceBackward
from transformers.distributed.tensor_parallel import PackedColwiseParallel, TensorParallelLayer
from transformers.distributed.utils import TransformersDeviceMesh

from staticlms.models.static_lm.modeling_static_lm import LearnedOutput, StaticLMForCausalLM


class _GradSummedParams(TensorParallelLayer):
    """A module whose parameters are whole on every process but see only this process's heads, as the per-head
    norms of an `lfm2` attention do: the gradient is summed over the group inside the backward pass, so that
    gradient accumulation adds up reduced gradients. (transformers' `replicated_with_grad_allreduce` reduces the
    accumulated gradient after every micro-batch, which counts the earlier micro-batches again.)"""

    def context_around_forward(self, module: nn.Module, mesh: Any) -> contextlib.AbstractContextManager[None]:
        return _swapped(module, lambda p: _AllReduceBackward.apply(p, mesh.get_group()))


class _ChannelShard(TensorParallelLayer):
    """A depthwise convolution split over its channels: weight and bias `Shard(0)`. Its owner reads the weight
    directly rather than calling the module, so the owner's style (`_LocalConv`) hands it the local shards."""

    def shard_param(
        self, module: nn.Module, param: str, mesh: Any, *, config: Any = None, mesh_manager: Any = None
    ) -> None:
        value = module._parameters.get(param)
        if value is not None:
            module._parameters[param] = nn.Parameter(
                distribute_tensor(value, mesh, [Shard(0)], src_data_rank=None), requires_grad=value.requires_grad
            )


class _LocalConv(TensorParallelLayer):
    """An `lfm2` short convolution block, whose forward reads `conv.weight` and `conv.bias` itself: they are this
    process's channels during the forward pass, matching the channels of `in_proj`'s local output."""

    def context_around_forward(self, module: nn.Module, mesh: Any) -> contextlib.AbstractContextManager[None]:
        return _swapped(module.get_submodule('conv'), lambda p: p.to_local() if isinstance(p, DTensor) else p)


@contextlib.contextmanager
def _swapped(module: nn.Module, view: Any) -> Iterator[None]:
    originals = dict(module._parameters)
    module._parameters.update({name: view(p) for name, p in originals.items() if p is not None})
    try:
        yield
    finally:
        module._parameters.update(originals)


STYLES: dict[str, TensorParallelLayer] = {
    'staticlms_grad_summed': _GradSummedParams(),
    'staticlms_channel_shard': _ChannelShard(),
    'staticlms_local_conv': _LocalConv(),
    # B, C and x of the short convolution's input projection, each split over the group.
    'staticlms_packed_colwise_3': PackedColwiseParallel(split_factor=3),
}
for _name, _style in STYLES.items():
    # transformers registers its styles, instances like these, under a Callable annotation.
    ALL_PARALLEL_STYLES.register(_name, cast(Callable[..., Any], _style))

_ATTENTION = {
    'layers.*.self_attn.q_proj': 'colwise',
    'layers.*.self_attn.k_proj': 'colwise',
    'layers.*.self_attn.v_proj': 'colwise',
}
BODY_PLANS: dict[str, dict[str, str]] = {
    'llama': _ATTENTION
    | {
        'layers.*.self_attn.o_proj': 'rowwise',
        'layers.*.mlp.gate_proj': 'colwise',
        'layers.*.mlp.up_proj': 'colwise',
        'layers.*.mlp.down_proj': 'rowwise',
    },
    'lfm2': _ATTENTION
    | {
        'layers.*.self_attn.out_proj': 'rowwise',
        'layers.*.self_attn.q_layernorm': 'staticlms_grad_summed',
        'layers.*.self_attn.k_layernorm': 'staticlms_grad_summed',
        'layers.*.feed_forward.w1': 'colwise',
        'layers.*.feed_forward.w3': 'colwise',
        'layers.*.feed_forward.w2': 'rowwise',
        'layers.*.conv': 'staticlms_local_conv',
        'layers.*.conv.in_proj': 'staticlms_packed_colwise_3',
        'layers.*.conv.conv': 'staticlms_channel_shard',
        'layers.*.conv.out_proj': 'rowwise',
    },
}
"""The tensor-parallel plan of each supported Transformer body (`text_config.model_type`), by module name within
the body. Adding a body is one entry, with a test that its loss equals the run on one device."""


def tensor_parallel_plan(model: StaticLMForCausalLM, tp_size: int) -> dict[str, str]:
    """The plan of `model` over `tp_size` processes, by module name within `model`.

    Raises:
        ValueError: The body has no plan, or a split does not come out whole: attention heads, key/value heads, or
            for `lfm2` the hidden size (the short convolution's channels) not divisible by `tp_size`.
    """
    text_config = model.config.get_text_config()
    body = text_config.model_type
    if body not in BODY_PLANS:
        raise ValueError(
            f'tensor parallelism supports the Transformer bodies {sorted(BODY_PLANS)}, not {body!r}; use DDP'
        )
    sizes = {
        'num_attention_heads': text_config.num_attention_heads,
        'num_key_value_heads': text_config.num_key_value_heads,
    }
    if body == 'lfm2':
        sizes['hidden_size'] = text_config.hidden_size
    uneven = [f'{name}={value}' for name, value in sizes.items() if value % tp_size]
    if uneven:
        raise ValueError(f'tensor parallelism over {tp_size} processes needs {", ".join(uneven)} divisible by it')
    plan = {f'model.text_model.{name}': style for name, style in BODY_PLANS[body].items()}
    vocab_size = model.config.vocab_size
    if isinstance(model.lm_head, LearnedOutput) and -(-vocab_size // tp_size) * (tp_size - 1) >= vocab_size:
        raise ValueError(
            f'vocab_size={vocab_size} leaves a process without rows of the output layer at tp_size={tp_size}'
        )
    if isinstance(model.lm_head, LearnedOutput):
        # Each process scores its slice of the vocabulary; `vocab_parallel_loss` reads the slices.
        plan['lm_head'] = 'colwise'
    return plan


class _VocabParallelCrossEntropy(torch.autograd.Function):
    """Token cross-entropy over logits split over the vocabulary, without gathering them (Megatron-LM's
    vocabulary-parallel cross-entropy): the softmax's maximum and normalizer and the label's score are reduced over
    the group, and each process's gradient is its own slice of `softmax - one_hot(label)`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, logits: torch.Tensor, labels: torch.Tensor, start: int, group: dist.ProcessGroup
    ) -> torch.Tensor:
        logits = logits.float()
        top = logits.max(dim=-1).values
        dist.all_reduce(top, op=dist.ReduceOp.MAX, group=group)
        shifted = logits - top.unsqueeze(-1)
        exp = shifted.exp()
        normalizer = exp.sum(dim=-1)
        dist.all_reduce(normalizer, group=group)
        local = labels - start
        here = (local >= 0) & (local < logits.shape[-1])
        index = torch.where(here, local, 0).unsqueeze(-1)
        label_score = torch.where(here, shifted.gather(-1, index).squeeze(-1), 0.0)
        dist.all_reduce(label_score, group=group)
        ctx.save_for_backward(exp / normalizer.unsqueeze(-1), index, here)
        return normalizer.log() - label_score

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:  # type: ignore[override]
        softmax, index, here = ctx.saved_tensors
        gradient = softmax.scatter_add(-1, index, -here.unsqueeze(-1).to(softmax.dtype))
        return gradient * grad.unsqueeze(-1), None, None, None


def vocab_parallel_loss(
    model: StaticLMForCausalLM, logits: torch.Tensor, labels: torch.Tensor, vocab_size: int, **kwargs: Any
) -> torch.Tensor:
    """The mean cross-entropy of `logits[:, t]` against `labels[:, t + 1]`, `-100` ignored, as transformers'
    `ForCausalLMLoss` computes it, from this process's slice of the vocabulary of `logits`."""
    weight = model.lm_head.weight
    assert isinstance(weight, DTensor)
    # DTensor's Shard gives the first processes ceil(V / n) rows each.
    start = weight.device_mesh.get_local_rank() * -(-vocab_size // weight.device_mesh.size())
    targets = nn.functional.pad(labels, (0, 1), value=-100)[:, 1:].to(logits.device)
    kept = targets != -100
    losses = _VocabParallelCrossEntropy.apply(logits[kept], targets[kept], start, weight.device_mesh.get_group())
    return losses.mean()


def shard_model(model: nn.Module, tp_size: int, device: torch.device) -> StaticLMForCausalLM:
    """Move `model` to `device` and split it over the `tp_size` processes of the run, which must be all of them.

    Every process must call it with the same model. The weights and buffers of process 0 are broadcast first, so the
    processes start from one model whatever their random state.

    Raises:
        TypeError: `model` is not a `StaticLMForCausalLM`.
        ValueError: The run has another number of processes, or `tensor_parallel_plan` refuses the body.
    """
    if not isinstance(model, StaticLMForCausalLM):
        raise TypeError(f'tensor parallelism supports StaticLMForCausalLM, not {type(model).__name__}')
    if not dist.is_initialized() or dist.get_world_size() != tp_size:
        world = dist.get_world_size() if dist.is_initialized() else 1
        raise ValueError(
            f'tp_size ({tp_size}) must equal the number of processes ({world}): the processes of one '
            'tensor-parallel group read one batch, and data parallelism beside it is not supported'
        )
    plan = tensor_parallel_plan(model, tp_size)
    nn.Module.to(model, device)
    with torch.no_grad():
        for tensor in [*model.parameters(), *model.buffers()]:
            dist.broadcast(tensor, src=0)
    config = DistributedConfig(tp_size=tp_size, tp_plan=plan)
    # transformers builds its mesh on the machine's accelerator (and refuses MPS); the mesh must be on the device
    # the Trainer trains on, which `use_cpu` makes the CPU. The axes are those transformers names.
    shape = (1, 1, 1, tp_size)
    dense = init_device_mesh(device.type, shape, mesh_dim_names=('pp', 'dp_replicate', 'fsdp', 'tp'))
    experts = init_device_mesh(device.type, shape, mesh_dim_names=('pp', 'dp_replicate', 'efsdp', 'ep'))
    # The model's own plan is the body's, under the names transformers merged in; the given plan replaces it.
    model._tp_plan = {}
    sharded = StaticLMForCausalLM.maybe_distribute_model(model, config, TransformersDeviceMesh(dense, experts))
    if 'lm_head' in plan:
        sharded._loss_function = partial(vocab_parallel_loss, sharded)
    return sharded
