import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from transformers.utils import ModelOutput

from staticlms_research.backbones import TransformerBackbone
from staticlms_research.base import ExperimentalPreTrainedModel
from staticlms_research.rescan.conditioning import Conditioning, build_conditioning
from staticlms_research.rescan.modeling_rescan import add_relative_noise
from staticlms_research.span_lm.configuration_span_lm import (
    REGRESSED_PLANS,
    TRUE_PLANS,
    PlanSource,
    PlanTarget,
    SpanLMConfig,
)

SMALL_EMBEDDING_DIM = 64
"""Width of the planner's small learned table, as in the preliminary experiment."""

PLANNER_TAIL = 4
"""Tokens at the end of each span whose small embeddings the planner reads one by one."""

MAX_LOG_ORDER_SCALE = 3.5

# Flow head of the preliminary experiment (flow.py): a residual MLP of 4 blocks of width 1,024, and sinusoidal
# features of the time at 32 frequencies.
FLOW_WIDTH = 1024
FLOW_BLOCKS = 4
FLOW_TIME_FREQUENCIES = 32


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
        D, H = config.embedding_size, config.hidden_size
        self.small = nn.Embedding(config.vocab_size, SMALL_EMBEDDING_DIM)
        self.sum_in = nn.Linear(3 * D + SMALL_EMBEDDING_DIM + PLANNER_TAIL * SMALL_EMBEDDING_DIM, H)
        self.bos = nn.Parameter(torch.zeros(H))
        num_spans = config.max_position_embeddings // config.span_length
        self.backbone = TransformerBackbone(H, config.planner_layers, config.num_attention_heads, num_spans)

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
        self.proj = nn.Linear(config.embedding_size, config.hidden_size, bias=False)
        if self.residual:
            self.log_scale = nn.Parameter(-math.log(config.gamma) * torch.arange(config.span_length))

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


class FlowHead(nn.Module):
    """Flow matching for span vectors given the planner's context.

    The span vector is standardized with `code_mean` and `code_std` (set by `SpanLM.fit_to_data` before training).
    A path `z_t = (1 - t) noise + t z` runs from Gaussian noise at `t = 0` to the standardized vector at `t = 1`, and
    the head predicts its velocity `z - noise` from `z_t`, the context and `t`.
    """

    def __init__(self, code_width: int, hidden_size: int) -> None:
        super().__init__()
        self.register_buffer('code_mean', torch.zeros(code_width))
        self.register_buffer('code_std', torch.ones(code_width))
        self.inp = nn.Linear(code_width + hidden_size + 2 * FLOW_TIME_FREQUENCIES, FLOW_WIDTH)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(FLOW_WIDTH),
                nn.Linear(FLOW_WIDTH, FLOW_WIDTH),
                nn.GELU(),
                nn.Linear(FLOW_WIDTH, FLOW_WIDTH),
            )
            for _ in range(FLOW_BLOCKS)
        )
        self.out = nn.Linear(FLOW_WIDTH, code_width)

    code_mean: torch.Tensor
    code_std: torch.Tensor

    def velocity(self, z: torch.Tensor, context: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predicted velocity at `(z, t)`: `z` `(..., C)`, `context` `(..., H)`, `t` `(...)` in [0, 1]."""
        frequencies = torch.exp(
            -math.log(1000.0)
            * torch.arange(FLOW_TIME_FREQUENCIES, device=z.device, dtype=torch.float32)
            / FLOW_TIME_FREQUENCIES
        )
        angle = t.float()[..., None] * 1000 * frequencies
        time = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)
        weight_dtype = self.inp.weight.dtype
        y = self.inp(torch.cat([z.to(weight_dtype), context.to(weight_dtype), time.to(weight_dtype)], dim=-1))
        for block in self.blocks:
            y = y + block(y)
        return self.out(y)

    def loss(self, code: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Flow-matching loss: mean squared error of the velocity at a random time per span.

        Args:
            code: `(B, S, C)` true span vectors.
            context: `(B, S, H)` planner context of each span.
        """
        standardized = (code - self.code_mean) / self.code_std
        t = torch.rand(standardized.shape[:2], device=code.device)
        noise = torch.randn_like(standardized)
        z_t = (1 - t[..., None]) * noise + t[..., None] * standardized
        return ((self.velocity(z_t, context, t).float() - (standardized - noise)) ** 2).mean()

    @torch.no_grad()
    def sample(self, context: torch.Tensor, steps: int) -> torch.Tensor:
        """Draw span vectors with `steps` Euler steps from noise.

        Args:
            context: `(N, H)` planner context.
            steps: Number of Euler steps.

        Returns:
            `(N, C)` span vectors in the original scale.
        """
        z = torch.randn(context.shape[0], self.code_mean.shape[0], device=context.device)
        for i in range(steps):
            t = torch.full((context.shape[0],), i / steps, device=context.device)
            z = z + self.velocity(z, context, t).float() / steps
        return z * self.code_std + self.code_mean


class SpanLM(ExperimentalPreTrainedModel):
    """Two-stage language model: a planner predicts a vector for each span of `K` tokens, a realizer emits them.

    The realizer is a causal Transformer over the whole window whose input at each position also
    carries the span vector of the position's span, projected per position as in `ReScanDecoder` (`raw` or
    `residual` within the span) plus an offset embedding for the position inside the span. `config.plan` decides
    whether that vector is the planner's prediction or the true one. With `flow`, the realizer reads the true vector
    and a flow-matching head learns to sample it from the planner's context; `generate` samples, then decodes.

    Args:
        config: Model configuration.
        static_table: `(vocab_size, embedding_size)` preprocessed static table, stored as a frozen parameter and saved
            with the weights. Leave as `None` when the weights will be loaded afterwards.
    """

    config_class = SpanLMConfig
    base_model_prefix = 'span_lm'
    static_table: torch.Tensor

    def __init__(self, config: SpanLMConfig, static_table: torch.Tensor | None = None) -> None:
        super().__init__(config)
        self._register_static_table(config, static_table)
        self.bos_token_id = config.vocab_size
        self.plan_source = PlanSource(config.plan)
        self.with_order = PlanTarget(config.target) == PlanTarget.CONTENT_ORDER
        code_width = config.embedding_size * (2 if self.with_order else 1)
        self.has_planner = not (self.plan_source == PlanSource.ORACLE or config.flow_unconditional)
        if self.has_planner:
            self.planner = SpanPlanner(config)
        if self.plan_source == PlanSource.FLOW:
            self.flow = FlowHead(code_width, config.hidden_size)
        elif self.plan_source != PlanSource.ORACLE:
            self.plan_head = nn.Linear(config.hidden_size, code_width)
        if not config.planner_only:
            self.token_embedding = nn.Embedding(config.vocab_size + 1, config.hidden_size)
            self.content_conditioning = build_conditioning(
                config.conditioning, config.embedding_size, config.hidden_size
            )
            if self.with_order:
                self.order_conditioning = OrderConditioning(config)
            self.offset_embedding = nn.Embedding(config.span_length, config.hidden_size)
            self.backbone = TransformerBackbone(
                config.hidden_size,
                config.num_hidden_layers,
                config.num_attention_heads,
                config.max_position_embeddings,
            )
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)
        self.loss_type = 'ForCausalLM'
        self.post_init()

    def layer_summary(self) -> str:
        return f'num_hidden_layers={self.config.num_hidden_layers} and planner_layers={self.config.planner_layers}'

    def order_weights(self) -> torch.Tensor:
        """`(K,)` weights `gamma**k` of the order-weighted sum."""
        powers = torch.arange(self.config.span_length, device=self.static_table.device, dtype=torch.float32)
        return (self.config.gamma**powers).to(self.static_table.dtype)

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

    def plan_context(self, spans: torch.Tensor, codes: SpanCodes) -> torch.Tensor:
        """`(B, S, H)` planner context of every span, zero with `flow_unconditional`."""
        if not self.has_planner:
            return codes.content.new_zeros(*spans.shape[:2], self.config.hidden_size)
        return self.planner(spans, codes)

    def predict_plan(self, spans: torch.Tensor, codes: SpanCodes) -> torch.Tensor:
        """The planner's vector for every span, `(B, S, D)` or `(B, S, 2D)`, from the spans before it."""
        return self.plan_head(self.plan_context(spans, codes))

    @torch.no_grad()
    def fit_to_data(self, windows: torch.Tensor) -> None:
        """With `flow`, set the flow head's standardization to the mean and standard deviation of the span vectors
        of `windows` `(N, T)`. Other plans have nothing to fit."""
        if self.plan_source != PlanSource.FLOW:
            return
        spans = windows.view(windows.shape[0], -1, self.config.span_length).to(self.static_table.device)
        code = self.target_code(self.span_codes(spans))
        code = code.reshape(-1, code.shape[-1])
        self.flow.code_mean.copy_(code.mean(dim=0))
        self.flow.code_std.copy_(code.std(dim=0).clamp_min(1e-4))

    def plan_loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Squared error summed over each part of the vector and averaged over spans, the parts added."""
        D = self.config.embedding_size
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
        D = self.config.embedding_size
        predicted = None
        if self.plan_source in TRUE_PLANS:
            content, order = codes.content, codes.order
            if self.training and self.config.plan_noise > 0:
                content = add_relative_noise(content, self.config.plan_noise)
                order = add_relative_noise(order, self.config.plan_noise)
        else:
            predicted = self.predict_plan(spans, codes)
            plan = predicted.detach() if self.plan_source == PlanSource.DETACH else predicted
            content, order = plan[..., :D], plan[..., D:]
        # Without labels no loss is returned, so the plan loss (and the flow loss's random draws) are skipped.
        plan_loss = None
        if labels is not None and predicted is not None and self.plan_source in REGRESSED_PLANS:
            plan_loss = self.plan_loss(predicted, self.target_code(codes))
        elif labels is not None and self.plan_source == PlanSource.FLOW:
            plan_loss = self.flow.loss(self.target_code(codes), self.plan_context(spans, codes))
        if self.config.planner_only:
            return SpanLMOutput(loss=plan_loss)

        logits = self.realizer_logits(input_ids, codes, content, order if self.with_order else None)
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=None, vocab_size=self.config.vocab_size, shift_labels=labels
            )
            if plan_loss is not None:
                loss = loss + self.config.plan_loss_weight * plan_loss
        return SpanLMOutput(loss=loss, logits=logits)

    def _decode(
        self, prompt: torch.Tensor, num_spans: int, next_code: Callable[[torch.Tensor, int], torch.Tensor]
    ) -> torch.Tensor:
        """Append `num_spans` spans to `prompt` `(B, P)`, `P` a multiple of `span_length`.

        For each new span `s`, `next_code(tokens, s)` gives its vector `(B, C)` from the tokens so far `(B, (s + 1) K)`
        (span `s` still holds placeholders), and the realizer emits the span greedily. Earlier spans keep the true
        vectors of their tokens, as in the preliminary experiment.
        """
        B, P = prompt.shape
        K, D = self.config.span_length, self.config.embedding_size
        if P % K or P + num_spans * K > self.config.max_position_embeddings:
            raise ValueError(
                f'prompt length {P} must be a multiple of span_length {K}, and with {num_spans} spans fit in '
                f'max_position_embeddings {self.config.max_position_embeddings}'
            )
        tokens = torch.cat([prompt, prompt.new_zeros(B, num_spans * K)], dim=1)
        for s in range(P // K, P // K + num_spans):
            end = (s + 1) * K
            code = next_code(tokens[:, :end], s)
            for k in range(K):
                codes = self.span_codes(tokens[:, :end].view(B, s + 1, K))
                content, order = codes.content.clone(), codes.order.clone()
                content[:, s] = code[:, :D]
                if self.with_order:
                    order[:, s] = code[:, D:]
                logits = self.realizer_logits(tokens[:, :end], codes, content, order if self.with_order else None)
                tokens[:, s * K + k] = logits[:, s * K + k].float().argmax(dim=-1)
        return tokens

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, num_spans: int, flow_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Continue `prompt` span by span: sample each span vector from the flow head, then decode the span.

        Args:
            prompt: `(B, P)` token ids, `P` a multiple of `span_length`.
            num_spans: Spans to append.
            flow_steps: Euler steps per sample.

        Returns:
            `(B, P + num_spans * span_length)` tokens and the sampled vectors `(B, num_spans, C)`.
        """
        if self.plan_source != PlanSource.FLOW:
            raise ValueError(f'generate samples span vectors and needs plan=flow, not {self.plan_source.value!r}')
        K = self.config.span_length
        samples = []

        def sample(tokens: torch.Tensor, s: int) -> torch.Tensor:
            spans = tokens.view(tokens.shape[0], -1, K)
            context = self.plan_context(spans, self.span_codes(spans))[:, s].float()
            samples.append(self.flow.sample(context, flow_steps))
            return samples[-1]

        tokens = self._decode(prompt, num_spans, sample)
        return tokens, torch.stack(samples, dim=1)

    @torch.no_grad()
    def decode_spans(self, prompt: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """Continue `prompt` with spans decoded from given vectors, such as the true vectors of a reference.

        Args:
            prompt: `(B, P)` token ids, `P` a multiple of `span_length`.
            codes: `(B, N, C)` span vectors of the `N` spans to append.

        Returns:
            `(B, P + N * span_length)` tokens.
        """
        first = prompt.shape[1] // self.config.span_length
        return self._decode(prompt, codes.shape[1], lambda tokens, s: codes[:, s - first])
