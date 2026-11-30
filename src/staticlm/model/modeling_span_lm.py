import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from transformers.utils import ModelOutput

from staticlm.model.backbones import TransformerBackbone
from staticlm.model.base import StaticTableModel
from staticlm.model.conditioning import Conditioning, build_conditioning
from staticlm.model.configuration_span_lm import REGRESSED_PLANS, PlanSource, PlanTarget, SpanLMConfig
from staticlm.model.input_embeddings import SMALL_EMBEDDING_DIM
from staticlm.model.modeling_rescan import add_relative_noise

PLANNER_TAIL = 4
"""Tokens at the end of each span whose small embeddings the planner reads one by one."""

MAX_LOG_ORDER_SCALE = 3.5


@dataclass
class SpanLMOutput(ModelOutput):
    """Output of `SpanLM.forward`.

    Attributes:
        loss: Cross-entropy, plus `plan_loss_weight` times the regression loss for `joint` and `detach`; the
            regression loss alone with `planner_only`. Present when `labels` is given.
        logits: `(B, T, V)` scores, `logits[:, t]` predicts token `t`. `None` with `planner_only`.
    """

    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None


@dataclass
class SpanCodes:
    """The true vectors of every span, computed from its tokens.

    Attributes:
        content: `(B, S, D)` sums of the static rows.
        order: `(B, S, D)` order-weighted sums of the unit-length rows, first token weighted 1.
        reverse_order: `(B, S, D)` the same with the weights reversed, last token weighted 1 (planner input only).
        rows: `(B, S, K, D)` static rows.
        unit_rows: `(B, S, K, D)` rows scaled to length 1.
    """

    content: torch.Tensor
    order: torch.Tensor
    reverse_order: torch.Tensor
    rows: torch.Tensor
    unit_rows: torch.Tensor


class SpanPlanner(nn.Module):
    """Summarizes each span and predicts a vector for every span from the spans before it.

    Span `s` sees a learned BOS vector and the summaries of spans `0 .. s-1`, never its own tokens.
    """

    def __init__(self, config: SpanLMConfig) -> None:
        super().__init__()
        D, H = config.static_dim, config.hidden_size
        self.small = nn.Embedding(config.vocab_size, SMALL_EMBEDDING_DIM)
        self.sum_in = nn.Linear(3 * D + SMALL_EMBEDDING_DIM + PLANNER_TAIL * SMALL_EMBEDDING_DIM, H)
        self.bos = nn.Parameter(torch.zeros(H))
        num_spans = config.max_positions // config.span_length
        self.backbone = TransformerBackbone(H, config.planner_layers, config.num_heads, num_spans)

    def forward(self, spans: torch.Tensor, codes: SpanCodes) -> torch.Tensor:
        """Context for every span.

        Args:
            spans: `(B, S, K)` token ids.
            codes: The true vectors of `spans`.

        Returns:
            `(B, S, H)` hidden states; row `s` depends on spans before `s` only.
        """
        B, S, _ = spans.shape
        small = self.small(spans)
        summary = self.sum_in(
            torch.cat(
                [
                    codes.content,
                    codes.order,
                    codes.reverse_order,
                    small.sum(dim=2),
                    small[:, :, -PLANNER_TAIL:].reshape(B, S, -1),
                ],
                dim=-1,
            )
        )
        return self.backbone(torch.cat([self.bos.expand(B, 1, -1), summary[:, :-1]], dim=1))


class OrderConditioning(nn.Module):
    """Projects the order-weighted span vector for each position of the span.

    With `residual`, position `k` gets the part not yet explained by the span's tokens before `k`, scaled by a
    learned per-offset factor `exp(log_scale[k])` (initialized to `gamma**-k`, which undoes the order weight).
    """

    def __init__(self, config: SpanLMConfig) -> None:
        super().__init__()
        self.residual = Conditioning(config.conditioning) == Conditioning.RESIDUAL
        self.proj = nn.Linear(config.static_dim, config.hidden_size, bias=False)
        if self.residual:
            self.log_scale = nn.Parameter(-math.log(config.gamma) * torch.arange(config.span_length).float())

    def forward(self, order: torch.Tensor, weighted_rows: torch.Tensor) -> torch.Tensor:
        """Conditioning from the order part of the span vector.

        Args:
            order: `(N, D)` order-weighted span vectors.
            weighted_rows: `(N, K, D)` unit rows of the span's tokens times their order weights.

        Returns:
            `(N, K, H)` vectors. Position `k` uses only the rows before `k`.
        """
        if not self.residual:
            return self.proj(order)[:, None].expand(-1, weighted_rows.shape[1], -1)
        remaining = order[:, None] - (weighted_rows.cumsum(dim=1) - weighted_rows)
        return self.proj(remaining * self.log_scale.clamp(max=MAX_LOG_ORDER_SCALE).exp()[:, None])


class SpanLM(StaticTableModel):
    """Two-stage language model: a planner predicts a vector for each span of `K` tokens, a realizer emits them.

    The realizer is a causal Transformer over the whole window, like `StaticLM`, whose input at each position also
    carries the span vector of the position's span, projected per position as in `ReScanDecoder` (`raw` or
    `residual` within the span) plus an offset embedding for the position inside the span. `config.plan` decides
    whether that vector is the planner's prediction or the true one.

    Args:
        config: Model configuration.
        static_table: `(vocab_size, static_dim)` preprocessed static table, stored as a frozen parameter and saved
            with the weights. Leave as `None` when the weights will be loaded afterwards.
    """

    config_class = SpanLMConfig
    base_model_prefix = 'span_lm'

    def __init__(self, config: SpanLMConfig, static_table: torch.Tensor | None = None) -> None:
        super().__init__(config)
        self._register_static_table(config, static_table)
        self.bos_token_id = config.vocab_size
        self.plan_source = PlanSource(config.plan)
        self.with_order = PlanTarget(config.target) == PlanTarget.CONTENT_ORDER
        code_width = config.static_dim * (2 if self.with_order else 1)
        if self.plan_source != PlanSource.ORACLE:
            self.planner = SpanPlanner(config)
            self.plan_head = nn.Linear(config.hidden_size, code_width)
        if not config.planner_only:
            self.token_embedding = nn.Embedding(config.vocab_size + 1, config.hidden_size)
            self.content_conditioning = build_conditioning(config.conditioning, config.static_dim, config.hidden_size)
            if self.with_order:
                self.order_conditioning = OrderConditioning(config)
            self.offset_embedding = nn.Embedding(config.span_length, config.hidden_size)
            self.backbone = TransformerBackbone(
                config.hidden_size, config.num_layers, config.num_heads, config.max_positions
            )
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)
        self.loss_type = 'ForCausalLM'
        self.post_init()

    def layer_summary(self) -> str:
        return f'num_layers={self.config.num_layers} and planner_layers={self.config.planner_layers}'

    def order_weights(self) -> torch.Tensor:
        """`(K,)` weights `gamma**k` of the order-weighted sum."""
        return self.config.gamma ** torch.arange(self.config.span_length, device=self.static_table.device).float()

    def span_codes(self, spans: torch.Tensor) -> SpanCodes:
        """The true vectors of every span.

        Args:
            spans: `(B, S, K)` token ids.

        Returns:
            The `SpanCodes` of `spans`.
        """
        rows = self.static_table[spans]
        unit_rows = F.normalize(rows, dim=-1)
        weights = self.order_weights()[:, None]
        return SpanCodes(
            content=rows.sum(dim=2),
            order=(unit_rows * weights).sum(dim=2),
            reverse_order=(unit_rows * weights.flip(0)).sum(dim=2),
            rows=rows,
            unit_rows=unit_rows,
        )

    def target_code(self, codes: SpanCodes) -> torch.Tensor:
        """`(B, S, D)` or `(B, S, 2D)`: the span vector the planner regresses onto."""
        return torch.cat([codes.content, codes.order], dim=-1) if self.with_order else codes.content

    def predict_plan(self, spans: torch.Tensor, codes: SpanCodes) -> torch.Tensor:
        """The planner's vector for every span, `(B, S, D)` or `(B, S, 2D)`, from the spans before it."""
        return self.plan_head(self.planner(spans, codes))

    def plan_loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Squared error summed over each part of the vector and averaged over spans, the parts added."""
        D = self.config.static_dim
        error = (predicted.float() - target.float()) ** 2
        loss = error[..., :D].sum(dim=-1).mean()
        if self.with_order:
            loss = loss + error[..., D:].sum(dim=-1).mean()
        return loss

    def realizer_logits(
        self, input_ids: torch.Tensor, codes: SpanCodes, content: torch.Tensor, order: torch.Tensor | None
    ) -> torch.Tensor:
        """Logits of every token given the tokens before it and its span's vector.

        Args:
            input_ids: `(B, T)` token ids.
            codes: The true vectors of the spans of `input_ids`; the rows of tokens already emitted are read from it.
            content: `(B, S, D)` content part of each span's vector.
            order: `(B, S, D)` order part, or `None` for `target: content`.

        Returns:
            `(B, T, V)` logits.
        """
        B, S, K, D = codes.rows.shape
        condition = self.content_conditioning(content.reshape(B * S, D), codes.rows.reshape(B * S, K, D))
        condition = condition + self.offset_embedding.weight
        if order is not None:
            weighted = codes.unit_rows * self.order_weights()[:, None]
            condition = condition + self.order_conditioning(order.reshape(B * S, D), weighted.reshape(B * S, K, D))
        shifted = torch.cat([input_ids.new_full((B, 1), self.bos_token_id), input_ids[:, :-1]], dim=1)
        hidden = self.token_embedding(shifted) + condition.reshape(B, S * K, -1)
        return self.lm_head(self.backbone(hidden))

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None) -> SpanLMOutput:
        """Score every token; with `planner_only`, score the planner only.

        Args:
            input_ids: `(B, T)` token ids, `T` a multiple of `span_length`.
            labels: `(B, T)` ids for the cross-entropy, usually `input_ids`. `-100` is ignored. The regression loss
                always uses the spans of `input_ids`.

        Returns:
            A `SpanLMOutput`.
        """
        B, T = input_ids.shape
        spans = input_ids.view(B, T // self.config.span_length, self.config.span_length)
        codes = self.span_codes(spans)
        D = self.config.static_dim
        predicted = None
        if self.plan_source == PlanSource.ORACLE:
            content, order = codes.content, codes.order
            if self.training and self.config.plan_noise > 0:
                content = add_relative_noise(content, self.config.plan_noise)
                order = add_relative_noise(order, self.config.plan_noise)
        else:
            predicted = self.predict_plan(spans, codes)
            plan = predicted.detach() if self.plan_source == PlanSource.DETACH else predicted
            content, order = plan[..., :D], plan[..., D:]
        regression = None
        if predicted is not None and self.plan_source in REGRESSED_PLANS:
            regression = self.plan_loss(predicted, self.target_code(codes))
        if self.config.planner_only:
            assert regression is not None  # planner_only needs plan=joint
            return SpanLMOutput(loss=regression if labels is not None else None)

        logits = self.realizer_logits(input_ids, codes, content, order if self.with_order else None)
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=None, vocab_size=self.config.vocab_size, shift_labels=labels
            )
            if regression is not None:
                loss = loss + self.config.plan_loss_weight * regression
        return SpanLMOutput(loss=loss, logits=logits)
