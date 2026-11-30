from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.utils import ModelOutput

from staticlm.model.backbones import build_backbone
from staticlm.model.conditioning import build_conditioning
from staticlm.model.configuration_rescan import ReScanConfig


@dataclass
class ReScanOutput(ModelOutput):
    """Output of `ReScanDecoder.forward`.

    Attributes:
        loss: Mean token cross-entropy, present when `labels` is given.
        logits: `(B, T, V)` scores. `logits[:, t]` predicts token `t`.
    """

    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None


def add_relative_noise(vectors: torch.Tensor, ratio: float) -> torch.Tensor:
    """Add a random direction whose length is `ratio` times each vector's length.

    Args:
        vectors: `(..., D)` vectors.
        ratio: Noise length relative to the vector length.

    Returns:
        The perturbed vectors.
    """
    direction = F.normalize(torch.randn_like(vectors), dim=-1)
    return vectors + direction * vectors.norm(dim=-1, keepdim=True) * ratio


class ReScanDecoder(PreTrainedModel):
    """Decodes a sentence from the sum of its static token embeddings.

    The decoder reads an implicit BOS followed by the target tokens shifted right, adds a
    conditioning vector derived from the sentence vector at every position, and predicts each
    target token. Position `t` only sees target tokens before `t`.

    Args:
        config: Model configuration.
        static_table: `(vocab_size, static_dim)` preprocessed static table. Stored as a frozen parameter
            (`requires_grad=False`) and saved with the weights. Leave as `None` when the weights will be loaded
            afterwards. `None` gives an all-zero table, so every sentence vector is zero until real weights are
            loaded.
    """

    config_class = ReScanConfig
    base_model_prefix = 'rescan'
    main_input_name = 'input_ids'
    supports_gradient_checkpointing = True
    _input_embed_layer = 'token_embedding'
    static_table: torch.Tensor

    def __init__(self, config: ReScanConfig, static_table: torch.Tensor | None = None) -> None:
        super().__init__(config)
        expected = (config.vocab_size, config.static_dim)
        if static_table is None:
            static_table = torch.zeros(expected)
        elif tuple(static_table.shape) != expected:
            raise ValueError(f'static_table has shape {tuple(static_table.shape)}, config expects {expected}')
        # A frozen parameter rather than a buffer: DeepSpeed AutoTP's save (`_replace_module_consolidated_state_dict`,
        # 0.20.x) gathers parameters only and would drop a buffer. The state dict key is the same either way.
        self.static_table = nn.Parameter(static_table.float(), requires_grad=False)
        self.bos_token_id = config.vocab_size
        self.token_embedding = nn.Embedding(config.vocab_size + 1, config.hidden_size)
        self.offset_embedding = nn.Embedding(config.max_positions, config.hidden_size)
        self.conditioning = build_conditioning(config.conditioning, config.static_dim, config.hidden_size)
        self.backbone = build_backbone(
            config.backbone, config.hidden_size, config.num_layers, config.num_heads, config.max_positions
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)
        self.loss_type = 'ForCausalLM'
        self.post_init()

    def activation_checkpointing_enable(
        self,
        activation_checkpointing_kwargs: dict[str, Any] | None = None,
        every_n_layers: int = 1,
        offload: bool = False,
    ) -> None:
        """Recompute each Transformer layer in the backward pass instead of keeping its activations.

        Raises:
            ValueError: For the `gru` and `lstm` backbones and for zero layers, which have no layer to recompute.
        """
        if not any(isinstance(module, GradientCheckpointingLayer) for module in self.modules()):
            raise ValueError(
                'activation checkpointing recomputes Transformer layers, but backbone='
                f'{self.config.backbone!r} with num_layers={self.config.num_layers} has none; '
                'turn activation_checkpointing off'
            )
        super().activation_checkpointing_enable(activation_checkpointing_kwargs, every_n_layers, offload)

    def resize_token_embeddings(
        self, new_num_tokens: int | None = None, pad_to_multiple_of: int | None = None, mean_resizing: bool = True
    ) -> nn.Embedding:
        """Refused unless the size stays the same: the static table and the output layer keep the vocabulary size."""
        if new_num_tokens in (None, self.config.vocab_size) and pad_to_multiple_of is None:
            return self.token_embedding
        raise NotImplementedError(
            'ReScanDecoder cannot resize its vocabulary: the static table and lm_head are sized by it too; '
            'build a new static table and model instead'
        )

    def _init_weights(self, module: nn.Module) -> None:
        # PyTorch's default initialization, which the reference experiments were trained with.
        # The transformers default (normal with std 0.02) changes the scale of every embedding.
        if isinstance(module, (nn.Linear, nn.Embedding, nn.LayerNorm, nn.GRU, nn.LSTM)):
            module.reset_parameters()

    def sentence_embedding(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Sum the static rows of a batch of sentences.

        Args:
            input_ids: `(B, T)` token ids.

        Returns:
            `(B, static_dim)` sentence vectors.
        """
        return self.static_table[input_ids].sum(dim=1)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        sentence_embedding: torch.Tensor | None = None,
        noise_std: float = 0.0,
    ) -> ReScanOutput:
        """Score every target token given the sentence vector and the tokens before it.

        Args:
            input_ids: `(B, T)` target token ids.
            labels: `(B, T)` ids to compute the loss against, usually `input_ids`. `-100` is ignored.
            sentence_embedding: `(B, static_dim)` sentence vectors. Defaults to the sum of the
                static rows of `input_ids`.
            noise_std: Adds a random direction of this relative length to the sentence vector.

        Returns:
            A `ReScanOutput` with `logits` and, if `labels` is given, `loss`.
        """
        B, T = input_ids.shape
        target_rows = self.static_table[input_ids]
        z = target_rows.sum(dim=1) if sentence_embedding is None else sentence_embedding.float()
        if noise_std > 0:
            z = add_relative_noise(z, noise_std)
        shifted = torch.cat([input_ids.new_full((B, 1), self.bos_token_id), input_ids[:, :-1]], dim=1)
        hidden = self.token_embedding(shifted) + self.conditioning(z, target_rows) + self.offset_embedding.weight[:T]
        logits = self.lm_head(self.backbone(hidden))
        loss = None
        if labels is not None:
            # `logits[:, t]` already predicts `labels[:, t]`, so the labels go in unshifted as `shift_labels`. The
            # loss goes through the `loss_function` hook because DeepSpeed AutoTP's vocab_parallel_lm_head
            # replaces it with a loss over vocabulary-sharded logits.
            loss = self.loss_function(
                logits=logits, labels=None, vocab_size=self.config.vocab_size, shift_labels=labels
            )
        return ReScanOutput(loss=loss, logits=logits)

    @torch.no_grad()
    def generate(self, sentence_embedding: torch.Tensor, num_tokens: int) -> torch.Tensor:
        """Greedily decode `num_tokens` tokens from each sentence vector.

        This is not `GenerationMixin.generate`: `forward` scores token `t` at position `t` (the BOS is
        implicit), while `GenerationMixin` reads the next token from the last position and needs a prompt.

        Args:
            sentence_embedding: `(B, static_dim)` sentence vectors.
            num_tokens: Sentence length to produce, at most `max_positions`.

        Returns:
            `(B, num_tokens)` token ids.
        """
        if num_tokens > self.config.max_positions:
            raise ValueError(f'num_tokens ({num_tokens}) exceeds max_positions ({self.config.max_positions})')
        B = sentence_embedding.shape[0]
        tokens = torch.zeros(B, num_tokens, dtype=torch.long, device=sentence_embedding.device)
        for t in range(num_tokens):
            # Tokens at positions >= t do not affect logits[:, t], so the zero placeholders are safe.
            logits = self(tokens[:, : t + 1], sentence_embedding=sentence_embedding).logits
            tokens[:, t] = logits[:, t].float().argmax(dim=-1)
        return tokens
