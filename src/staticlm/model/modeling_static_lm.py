from dataclasses import dataclass

import torch
from torch import nn
from transformers.utils import ModelOutput

from staticlm.model.backbones import TransformerBackbone
from staticlm.model.base import StaticTableModel
from staticlm.model.configuration_static_lm import StaticLMConfig
from staticlm.model.input_embeddings import build_input_embedding


@dataclass
class StaticLMOutput(ModelOutput):
    """Output of `StaticLM.forward`.

    Attributes:
        loss: Mean token cross-entropy, present when `labels` is given.
        logits: `(B, T, V)` scores. `logits[:, t]` predicts token `t`.
    """

    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None


class StaticLM(StaticTableModel):
    """Causal language model: an input embedding, a Transformer and an output layer.

    It reads an implicit BOS followed by the tokens shifted right and predicts every token from the ones before it,
    the same convention as `ReScanDecoder` without a sentence vector. `config.input_embedding` decides what the
    tokens read become: a learned table (`learned`) or the fixed static rows, alone or with a small learned table.

    Args:
        config: Model configuration.
        static_table: `(vocab_size, static_dim)` preprocessed static table, stored as a frozen parameter and saved
            with the weights. Leave as `None` when the weights will be loaded afterwards.
    """

    config_class = StaticLMConfig
    base_model_prefix = 'static_lm'

    def __init__(self, config: StaticLMConfig, static_table: torch.Tensor | None = None) -> None:
        super().__init__(config)
        self._register_static_table(config, static_table)
        self.bos_token_id = config.vocab_size
        self.input_embedding = build_input_embedding(
            config.input_embedding, config.vocab_size, config.static_dim, config.hidden_size
        )
        self.backbone = TransformerBackbone(
            config.hidden_size, config.num_layers, config.num_heads, config.max_positions
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)
        self.loss_type = 'ForCausalLM'
        self.post_init()

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None) -> StaticLMOutput:
        """Score every token given the tokens before it.

        Args:
            input_ids: `(B, T)` token ids.
            labels: `(B, T)` ids to compute the loss against, usually `input_ids`. `-100` is ignored.

        Returns:
            A `StaticLMOutput` with `logits` and, if `labels` is given, `loss`.
        """
        shifted = torch.cat([input_ids.new_full((input_ids.shape[0], 1), self.bos_token_id), input_ids[:, :-1]], dim=1)
        logits = self.lm_head(self.backbone(self.input_embedding(shifted, self.static_table)))
        loss = None
        if labels is not None:
            # `logits[:, t]` already predicts `labels[:, t]`; see `ReScanDecoder.forward`.
            loss = self.loss_function(
                logits=logits, labels=None, vocab_size=self.config.vocab_size, shift_labels=labels
            )
        return StaticLMOutput(loss=loss, logits=logits)

    @torch.no_grad()
    def sample(self, prompt: torch.Tensor, num_tokens: int, temperature: float = 1.0) -> torch.Tensor:
        """Continue `prompt` by sampling one token at a time from the softmax at `temperature`.

        Each step runs a full forward pass over the tokens so far; the model has no KV cache.

        Args:
            prompt: `(B, P)` token ids.
            num_tokens: Tokens to append. `P + num_tokens` must not exceed `max_positions`.
            temperature: Divides the logits before the softmax. Must be positive.

        Returns:
            `(B, P + num_tokens)` token ids.
        """
        B, P = prompt.shape
        if temperature <= 0 or P + num_tokens > self.config.max_positions:
            raise ValueError(
                f'need temperature > 0 and prompt + num_tokens <= max_positions ({self.config.max_positions}), got '
                f'{temperature} and {P} + {num_tokens}'
            )
        tokens = torch.cat([prompt, prompt.new_zeros(B, num_tokens)], dim=1)
        for position in range(P, P + num_tokens):
            # Tokens at positions >= `position` do not affect logits[:, position], so the placeholder is safe.
            logits = self(tokens[:, : position + 1]).logits
            assert logits is not None
            probabilities = torch.softmax(logits[:, position].float() / temperature, dim=-1)
            tokens[:, position] = torch.multinomial(probabilities, 1)[:, 0]
        return tokens
