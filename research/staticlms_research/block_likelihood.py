"""Likelihood of a block-diffusion StaticLM (p3-design.md sections 5.1 and 5.3, code step 9): the test bound, and the
bound of a continuation given a context, which `BlockHarnessModel` gives lm-evaluation-harness as a log-likelihood.

    python -m staticlms_research.block_likelihood bound MODEL BLOCKS_DIR --start -40000 --count 40000 --draws 64 \
        --bytes_per_token 4.6 > bound.json

Both are the NELBO of `block_diffusion.draw_bound_masks` (the U[0, 1] schedule's bound in its uniform-k form), a mean
over `draws` mask draws from a seeded generator. A bound is not a likelihood: it is reported beside the next-token
models' cross-entropy, never as the measure of equal quality. At one token per block it is exact.
"""

import argparse
import json
import math
import sys
from typing import Any

import numpy as np
import torch
from datasets import load_from_disk

from staticlms.models.static_lm.modeling_static_lm import StaticLMForCausalLM
from staticlms_research import input_variants
from staticlms_research.block_diffusion import block_bound, draw_bound_masks, weighted_loss
from staticlms_research.block_sampler import TorchDenoiser, max_probability


def block_diffusion_spec(model: StaticLMForCausalLM) -> tuple[int, int]:
    """The block size and the mask token a block-diffusion run recorded in the model config.

    Raises:
        ValueError: The config records none: the model was not trained with `block_diffusion_size`.
    """
    size = getattr(model.config, 'block_diffusion_size', None)
    mask = getattr(model.config, 'mask_token_id', None)
    if size is None or mask is None:
        raise ValueError('the model config records no block_diffusion_size: not a block-diffusion model')
    return size, mask


def slice_blocks(data: Any, start: int, count: int | None = None) -> tuple[int, np.ndarray]:
    """Resolve `start` (negative from `len(data)`) and slice `count` blocks (or to the end when `count is None`).

    Raises:
        ValueError: `start` or `start + count` lies outside `0..len(data)`, or the slice holds no block.
    """
    total = len(data)
    resolved = start if start >= 0 else total + start
    if count is None:
        if not 0 <= resolved < total:
            raise ValueError(f'start {start} resolves to {resolved}, out of range for {total} blocks')
        return resolved, np.asarray(data[resolved:]['input_ids'])
    if count <= 0 or resolved < 0 or resolved + count > total:
        raise ValueError(
            f'slice [{resolved}:{resolved + count}] (start={start}, count={count}) is out of range for {total} blocks'
        )
    return resolved, np.asarray(data[resolved : resolved + count]['input_ids'])


@torch.no_grad()
def blocks_bound(model: StaticLMForCausalLM, blocks: np.ndarray, draws: int, seed: int = 0) -> np.ndarray:
    """`(N,)` bound in nats per token of each block of `blocks` `(N, T)`, `draws` mask draws each."""
    size, mask = block_diffusion_spec(model)
    generator = torch.Generator(device=model.device).manual_seed(seed)
    rows = torch.from_numpy(blocks).to(model.device)
    return np.array([block_bound(model, row[None], size, mask, generator, draws).item() for row in rows])


@torch.no_grad()
def continuation_nll(
    model: StaticLMForCausalLM, context: list[int], continuation: list[int], draws: int, generator: torch.Generator
) -> float:
    """The bound in nats on -log p(continuation | context), summed over the continuation's tokens: blocks from the
    context's first token, the context known, the sequence padded with mask tokens to whole blocks."""
    size, mask = block_diffusion_spec(model)
    tokens = context + continuation
    padded = tokens + [mask] * (-len(tokens) % size)
    ids = torch.tensor([padded], device=model.device)
    eligible = torch.zeros(ids.shape, dtype=torch.bool, device=model.device)
    eligible[0, len(context) : len(tokens)] = True
    # The draws as rows of one batch.
    ids, eligible = ids.repeat(draws, 1), eligible.repeat(draws, 1)
    masked, weight = draw_bound_masks(ids.shape, size, generator, eligible)
    return (weighted_loss(model, ids, masked, weight, size, mask) * ids.numel() / draws).item()


@torch.no_grad()
def is_greedy(model: StaticLMForCausalLM, context: list[int], continuation: list[int]) -> bool:
    """Whether greedy block decoding continues `context` with `continuation`: `block_sampler.block_generate`'s
    decoding with one position committed per call, the most confident first (its largest probability, as
    `Commit(by='max')`), its most probable token in place of a draw, never the mask token, with partial final blocks
    padded with `[mask]` to whole blocks as `continuation_nll` pads them. At one token per block this is next-token
    greedy decoding."""
    size, mask = block_diffusion_spec(model)
    denoiser = TorchDenoiser(model, size)
    total = len(context) + len(continuation)
    pad = (-total) % size
    tokens = np.array([context + [mask] * (len(continuation) + pad)], dtype=np.int64)
    masked = np.zeros(tokens.shape[1], dtype=bool)
    masked[len(context) : total] = True
    for start in range(len(context) // size * size, total, size):
        end = start + size
        while (where := np.flatnonzero(masked[start:end])).size:
            scores = denoiser(tokens, start, end, where[None])[0]
            scores[:, mask] = -np.inf
            pick = int(np.argmax(max_probability(scores)))
            position, token = start + where[pick], int(scores[pick].argmax())
            if token != continuation[position - len(context)]:
                return False
            tokens[0, position], masked[position] = token, False
    return True


def harness_class() -> type:
    """`BlockHarnessModel`, defined on first use: lm_eval is the downstream extra."""
    from staticlms_research.downstream import StaticLMHarnessModel

    class BlockHarnessModel(StaticLMHarnessModel):
        """`StaticLMHarnessModel` whose log-likelihood of a continuation is minus `continuation_nll`, with
        `draws` mask draws per request from a generator seeded once, and whose greedy flag is `is_greedy`. No
        rolling log-likelihood."""

        def __init__(self, model: StaticLMForCausalLM, tokenizer: Any, draws: int = 128, seed: int = 0) -> None:
            super().__init__(model, tokenizer, batch_size=1)
            self.draws = draws
            self.generator = torch.Generator(device=model.device).manual_seed(seed)

        def loglikelihood(self, requests: list[Any], disable_tqdm: bool = False) -> list[tuple[float, bool]]:
            out = []
            for request in requests:
                context_text, continuation_text = request.args
                if context_text == '':
                    context = [self.prefix_token_id]
                    continuation = self.tok_encode(continuation_text, add_special_tokens=False)
                else:
                    context_enc, continuation = super(StaticLMHarnessModel, self)._encode_pair(
                        context_text, continuation_text
                    )
                    context = [self.prefix_token_id, *context_enc]
                self.pairs += 1
                # Room for the mask tokens that pad the last block: no more positions than training saw.
                keep = self.max_length - len(continuation) - (block_diffusion_spec(self._model)[0] - 1)
                if keep < 0:
                    raise ValueError(
                        f'a continuation of {len(continuation)} tokens and its block padding is longer than the '
                        f'{self.max_length} positions the model was trained on'
                    )
                self.truncated += len(context) > keep
                context = context[max(len(context) - keep, 0) :]
                nll = continuation_nll(self._model, context, continuation, self.draws, self.generator)
                out.append((-nll, is_greedy(self._model, context, continuation)))
            return out

        def loglikelihood_rolling(self, requests: list[Any], disable_tqdm: bool = False) -> list[float]:
            raise NotImplementedError('a block-diffusion model gives no rolling log-likelihood here')

    return BlockHarnessModel


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    bound = commands.add_parser('bound', help='The test bound of a block-diffusion model.')
    bound.add_argument('model')
    bound.add_argument('blocks', help='A token block directory of the test text.')
    bound.add_argument('--start', type=int, default=-40000, help='First block; negative counts from the end.')
    bound.add_argument('--count', type=int, default=40000)
    bound.add_argument('--draws', type=int, default=64)
    bound.add_argument('--bytes_per_token', type=float, help='UTF-8 bytes per token of the text, for bits per byte.')
    bound.add_argument('--seed', type=int, default=0)
    bound.add_argument('--device', default='cpu')
    args = parser.parse_args(argv)
    input_variants.register()
    model = StaticLMForCausalLM.from_pretrained(args.model).eval().to(args.device)
    data = load_from_disk(args.blocks).with_format('numpy')
    _, blocks = slice_blocks(data, args.start, args.count)
    per_block = blocks_bound(model, blocks, args.draws, args.seed)
    nats = float(per_block.mean())
    out = {'blocks': len(blocks), 'draws': args.draws, 'nats_per_token': nats, 'per_block_sd': float(per_block.std())}
    if args.bytes_per_token is not None:
        out['bits_per_byte'] = nats / math.log(2) / args.bytes_per_token
    json.dump(out, sys.stdout)
    print()


if __name__ == '__main__':
    main()
