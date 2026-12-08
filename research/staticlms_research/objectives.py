"""Training-only objectives for the P1 ablations, applied by `ResearchTrainer` while it trains. The saved model is the
plain causal language model, and evaluation sees clean inputs and plain next-token cross-entropy.

- Next-chunk loss (`next_chunk_loss_weight`): a linear head on the last hidden state at position t predicts the mean
  of the frozen static rows of tokens t+1 ... t+k (`next_chunk_size`), scored by cosine. Positions whose chunk would
  pass the end of the block are not scored. The head lives in the trainer, not in the model, so it is never saved.
- Input masking (`input_mask_rate`, MEAP): each input token is replaced by the tokenizer's mask token with this
  probability; the labels keep the real tokens. A masked position reads the mask token's frozen static row and its
  learned row, which only masked positions train, so the model needs no new parameter and the learned-input twin
  masks the same way.
"""

import torch
import torch.nn.functional as F


def next_chunk_targets(token_ids: torch.Tensor, table: torch.Tensor, chunk: int) -> torch.Tensor:
    """The mean static row of the `chunk` tokens after each position.

    Args:
        token_ids: `(B, T)` token ids of whole blocks.
        table: `(V, D)` static table.
        chunk: Tokens per chunk.

    Returns:
        `(B, T - chunk, D)`: row t is the mean of `table[token_ids[:, t + 1 : t + 1 + chunk]]`.

    Raises:
        ValueError: The block has no position with a whole chunk after it.
    """
    length = token_ids.shape[1]
    if length <= chunk:
        raise ValueError(f'a block of {length} tokens has no position followed by a chunk of {chunk}')
    rows = table[token_ids[:, 1:]].float()
    # unfold: (B, T - chunk, D, chunk), a view of the rows.
    return rows.unfold(1, chunk, 1).mean(dim=-1)


def next_chunk_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean of 1 - cos over the positions that have a target: the first `targets.shape[1]` of `predictions`."""
    scored = predictions[:, : targets.shape[1]].float()
    return (1 - F.cosine_similarity(scored, targets, dim=-1)).mean()


def mask_inputs(input_ids: torch.Tensor, rate: float, mask_token_id: int, generator: torch.Generator) -> torch.Tensor:
    """`input_ids` with each token replaced by `mask_token_id` with probability `rate`, drawn from `generator`."""
    drawn = torch.rand(input_ids.shape, generator=generator, device=input_ids.device)
    return torch.where(drawn < rate, torch.full_like(input_ids, mask_token_id), input_ids)
