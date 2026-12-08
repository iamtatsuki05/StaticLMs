"""Block diffusion (BD3-LM, Arriola et al., ICLR 2025) on a `StaticLMForCausalLM` (P3 design, sections 4.2 and 8,
step 3): masked diffusion inside blocks of `block_size` tokens, autoregressive across blocks.

The model is P1's causal language model, unchanged: what makes it a denoiser is the input (the tokenizer's mask token
at the masked positions) and the attention. One forward reads 2N positions, the noisy copy and then the clean copy
(BD3-LM's vectorised training). A noisy block attends to itself both ways and to the clean blocks before it; a clean
block to itself both ways and to the clean blocks before it; the clean copy never reads the noisy one. Position ids
run 0..N-1 in both copies. With `block_size` equal to the sequence length this is MDLM, and the clean copy is left
out (no block reads it).

LFM2's short convolution (kernel k) reads the k - 1 positions before each one, so the noisy copy's convolution reads,
at the start of each block, the clean copy's inputs of the positions before the block, as a cached block-by-block
decoder would (`_block_conv`). A Llama body has no convolution and runs through transformers with the 4D mask.

The logit at a noisy position predicts that position's own token (not the next one). Only masked positions are
scored. Training draws one mask rate t per block from the clipped range BD3-LM reports for the block size
(`MASK_RATES`) and weights the cross-entropy of each masked token by 1 / t, summed and divided by the tokens of the
batch. The bound (`block_bound`) is the same objective under the full U[0, 1] range, estimated in its equivalent form
over the number k of masked tokens of a block: k uniform in 1..L, a uniform subset of k positions, weight L / k
(integrating t^k (1 - t)^(L - k) / t over [0, 1] gives (k - 1)! (L - k)! / L! per subset of k, so 1 / k per size).
It has no 1 / t blow-up near t = 0, and at L = 1 it is exact: the single token is always masked with weight 1.
"""

from typing import Any

import torch
import torch.nn.functional as F

from staticlms.models.static_lm.modeling_static_lm import StaticLMForCausalLM

MASK_RATES = {4: (0.45, 0.95), 16: (0.3, 0.8)}
"""The clipped mask-rate ranges BD3-LM reports for block sizes 4 and 16 (Table 8; it searches them during training,
these are fixed here). Other block sizes train on U[0, 1]."""
BODIES = ('lfm2', 'llama')


def mask_rates(block_size: int) -> tuple[float, float]:
    """The training range of the mask rate for `block_size`: `MASK_RATES`, else (0, 1)."""
    return MASK_RATES.get(block_size, (0.0, 1.0))


def check_body(model: StaticLMForCausalLM) -> str:
    """The body type, if block diffusion runs on it.

    Raises:
        ValueError: The body is not lfm2 or llama, or its attention is flash_attention_2.
    """
    body = model.config.get_text_config().model_type
    if body not in BODIES:
        raise ValueError(f'block diffusion runs on the bodies {BODIES}, not {body!r}')
    if model.model.text_model.config._attn_implementation == 'flash_attention_2':
        # The denoiser passes its block mask to the Transformer itself, past StaticLMModel's check.
        raise ValueError("block diffusion attends through a 4D mask; use sdpa or eager, not 'flash_attention_2'")
    return body


def block_attention(length: int, block_size: int, clean: bool) -> torch.Tensor:
    """The `(2N, 2N)` (or `(N, N)` without the clean copy) bool mask of who may attend to whom, noisy copy first."""
    blocks = torch.arange(length) // block_size
    same = blocks[:, None] == blocks[None, :]
    if not clean:
        return same
    before = blocks[:, None] > blocks[None, :]
    return torch.cat(
        [torch.cat([same, before], dim=1), torch.cat([torch.zeros_like(same), same | before], dim=1)], dim=0
    )


def _block_conv(conv: Any, hidden: torch.Tensor, length: int, block_size: int) -> torch.Tensor:
    """An LFM2 short convolution over `hidden` `(B, N or 2N, H)`, the noisy copy (then the clean copy): the clean
    copy convolves causally; each noisy block convolves its own inputs after the clean inputs of the k - 1 positions
    before it."""
    gate, out_gate, inputs = conv.in_proj(hidden).transpose(-1, -2).chunk(3, dim=-2)
    gated = gate * inputs
    weight, bias = conv.conv.weight, conv.conv.bias
    width, kernel = gated.shape[1], weight.shape[-1]
    noisy = gated[..., :length]
    if gated.shape[-1] == length:
        # No clean copy (one block): a plain causal convolution.
        out = F.conv1d(F.pad(noisy, (kernel - 1, 0)), weight, bias, groups=width)
    else:
        padded = F.pad(gated[..., length:], (kernel - 1, 0))
        clean_out = F.conv1d(padded, weight, bias, groups=width)
        count = length // block_size
        # Window b: the clean inputs of positions b L - (k - 1) ... b L - 1 (zeros before the start).
        context = padded.unfold(-1, kernel - 1, block_size)[..., :count, :]
        windows = torch.cat([context, noisy.unflatten(-1, (count, block_size))], dim=-1)
        batch = windows.shape[0]
        noisy_out = F.conv1d(windows.transpose(1, 2).flatten(0, 1), weight, bias, groups=width)
        noisy_out = noisy_out.unflatten(0, (batch, count)).transpose(1, 2).flatten(-2)
        out = torch.cat([noisy_out, clean_out], dim=-1)
    return conv.out_proj((out_gate * out).transpose(-1, -2))


def denoiser_hidden(
    model: StaticLMForCausalLM, noisy: torch.Tensor, clean: torch.Tensor, block_size: int
) -> torch.Tensor:
    """The final hidden states `(B, N, H)` of the noisy copy `noisy` given the clean tokens `clean`, both `(B, N)`.

    Raises:
        ValueError: `block_size` does not divide N, or the body is not lfm2 or llama.
    """
    body = check_body(model)
    length = noisy.shape[1]
    if length % block_size:
        raise ValueError(f'block_size {block_size} does not divide the sequence length {length}')
    with_clean = block_size < length
    ids = torch.cat([noisy, clean], dim=1) if with_clean else noisy
    positions = torch.arange(length, device=ids.device).repeat(2 if with_clean else 1)[None].expand(ids.shape[0], -1)
    base = model.model
    x = base.input_embedding(ids, base.input_table)
    allowed = block_attention(length, block_size, with_clean).to(ids.device)
    mask = torch.zeros(allowed.shape, dtype=x.dtype, device=ids.device).masked_fill_(
        ~allowed, torch.finfo(x.dtype).min
    )
    mask = mask[None, None].expand(ids.shape[0], 1, -1, -1)
    text: Any = base.text_model
    if body == 'llama':
        hidden = text(inputs_embeds=x, attention_mask=mask, position_ids=positions).last_hidden_state
        return hidden[:, :length]
    # transformers' Lfm2Model.forward, with the convolution of `_block_conv`.
    embeddings = text.rotary_emb(x, position_ids=positions)
    for layer in text.layers:
        h = layer.operator_norm(x)
        if layer.is_attention_layer:
            out, _ = layer.self_attn(hidden_states=h, position_embeddings=embeddings, attention_mask=mask)
        else:
            out = _block_conv(layer.conv, h, length, block_size)
        x = x + out
        x = x + layer.feed_forward(layer.ffn_norm(x))
    return text.embedding_norm(x[:, :length])


def masked_logits(
    model: StaticLMForCausalLM, noisy: torch.Tensor, clean: torch.Tensor, masked: torch.Tensor, block_size: int
) -> torch.Tensor:
    """`(M, V)` logits of the M positions where `masked` `(B, N)` is true, in row-major order."""
    hidden = denoiser_hidden(model, noisy, clean, block_size)
    return model.lm_head(hidden[masked], model.output_table)


def draw_masks(
    shape: torch.Size, block_size: int, rates: tuple[float, float], generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Training masks: per block a rate t from U[rates], each token masked with probability t. Returns the `(B, N)`
    mask and the `(B, N)` rate of each token's block.

    The rates of a batch's blocks are stratified (one uniform offset, the blocks spread evenly over the range, then
    shuffled), as MDLM draws t: each block's rate is still uniform, and the batch never lacks small rates, whose 1 / t
    weight would otherwise make rare, large steps."""
    batch, length = shape
    low, high = rates
    device = generator.device
    count = batch * (length // block_size)
    offset = torch.rand(1, generator=generator, device=device)
    spread = (offset + torch.arange(count, device=device) / count) % 1
    spread = spread[torch.randperm(count, generator=generator, device=device)]
    t = (low + (high - low) * spread).reshape(batch, -1).repeat_interleave(block_size, dim=1)
    return torch.rand(shape, generator=generator, device=device) < t, t


def draw_bound_masks(
    shape: torch.Size, block_size: int, generator: torch.Generator, eligible: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bound masks: per block, of its m `eligible` positions (default all L), k uniform in 1..m and a uniform subset
    of k of them. Returns the `(B, N)` mask and the `(B, N)` weight m / k of each token's block (0 where m = 0).

    With some positions known (a context inside the block), this is the bound on the others given them."""
    batch, length = shape
    device = generator.device
    count = length // block_size
    allowed = (
        torch.ones((batch, count, block_size), dtype=torch.bool, device=device)
        if eligible is None
        else eligible.reshape(batch, count, block_size)
    )
    m = allowed.sum(dim=-1, keepdim=True)
    k = (torch.rand((batch, count, 1), generator=generator, device=device) * m).floor() + 1
    draws = torch.rand((batch, count, block_size), generator=generator, device=device)
    # The positions that are not eligible rank last, so the k smallest ranks are eligible ones.
    rank = torch.where(allowed, draws, 2.0).argsort(dim=-1).argsort(dim=-1)
    masked = ((rank < k) & allowed).flatten(1)
    weight = torch.where(m > 0, m / k, 0.0).expand(-1, -1, block_size).flatten(1)
    return masked, weight.to(torch.float32)


def weighted_loss(
    model: StaticLMForCausalLM,
    input_ids: torch.Tensor,
    masked: torch.Tensor,
    weight: torch.Tensor,
    block_size: int,
    mask_token_id: int,
) -> torch.Tensor:
    """Sum over masked tokens of weight x cross-entropy, divided by all tokens of the batch (nats per token).

    The mask token's logit is minus infinity, MDLM's and BD3-LM's SUBS parameterisation: the denoiser never predicts
    it, as the decoder never commits it. A mask token in the text itself is therefore not scored."""
    noisy = torch.where(masked, torch.full_like(input_ids, mask_token_id), input_ids)
    logits = masked_logits(model, noisy, input_ids, masked, block_size).float()
    logits[:, mask_token_id] = -torch.inf  # in place: the float copy above is this function's own
    losses = F.cross_entropy(logits, input_ids[masked], reduction='none', ignore_index=mask_token_id)
    return (losses * weight[masked]).sum() / input_ids.numel()


def block_diffusion_loss(
    model: StaticLMForCausalLM,
    input_ids: torch.Tensor,
    block_size: int,
    mask_token_id: int,
    generator: torch.Generator,
    rates: tuple[float, float] | None = None,
) -> torch.Tensor:
    """The training loss: masks of `draw_masks` at `rates` (default `mask_rates(block_size)`), weight 1 / t."""
    masked, t = draw_masks(input_ids.shape, block_size, rates or mask_rates(block_size), generator)
    return weighted_loss(model, input_ids, masked, 1 / t, block_size, mask_token_id)


def block_bound(
    model: StaticLMForCausalLM,
    input_ids: torch.Tensor,
    block_size: int,
    mask_token_id: int,
    generator: torch.Generator,
    draws: int = 1,
) -> torch.Tensor:
    """The NELBO in nats per token of the tokens after the first of each row, the mean of `draws` estimates of
    `draw_bound_masks` (the rows repeated `draws` times in one forward).

    The first token is left out, as next-token cross-entropy leaves it out (it has no context): the bound and the
    cross-entropy then score the same N - 1 tokens of a row."""
    ids = input_ids.repeat_interleave(draws, dim=0)
    eligible = torch.ones_like(ids, dtype=torch.bool)
    eligible[:, 0] = False
    masked, weight = draw_bound_masks(ids.shape, block_size, generator, eligible)
    total = weighted_loss(model, ids, masked, weight, block_size, mask_token_id) * ids.numel()
    return total / (ids.numel() - ids.shape[0])
