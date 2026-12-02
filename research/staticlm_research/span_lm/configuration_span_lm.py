from enum import StrEnum

from huggingface_hub.dataclasses import strict
from transformers import PreTrainedConfig

from staticlm.experimental.rescan.conditioning import Conditioning


class PlanSource(StrEnum):
    """Where the realizer's span vector comes from.

    `joint`: the planner's prediction, regressed onto the true span vector, with gradients from both losses.
    `detach`: the same prediction, but the realizer's loss does not reach the planner (it learns by regression alone).
    `free`: the planner's output is a free latent with no regression loss.
    `oracle`: the true span vector of the tokens to emit (optionally with noise during training); no planner.
    `flow`: the realizer learns from the true span vector, as with `oracle`, while a flow-matching head learns to
    sample it from the planner's context. Generation samples the vector, then decodes the span.
    """

    JOINT = 'joint'
    DETACH = 'detach'
    FREE = 'free'
    ORACLE = 'oracle'
    FLOW = 'flow'


class PlanTarget(StrEnum):
    """What a span vector holds.

    `content`: the sum of the span's static rows. `content_order`: that sum followed by the order-weighted sum
    `sum_k gamma**k * E[x_k] / norm(E[x_k])`, which also carries the order of the tokens.
    """

    CONTENT = 'content'
    CONTENT_ORDER = 'content_order'


SPAN_CONDITIONINGS = (Conditioning.RAW, Conditioning.RESIDUAL)
REGRESSED_PLANS = (PlanSource.JOINT, PlanSource.DETACH)
TRUE_PLANS = (PlanSource.ORACLE, PlanSource.FLOW)
"""Plans whose realizer reads the true span vector."""


@strict
class SpanLMConfig(PreTrainedConfig):
    """Configuration of a `SpanLM`.

    Defaults match the preliminary experiment's base two-stage model (`sd.py --mode span`, `s_res_p4_r1`): spans of 8
    tokens in 512-token windows, a 4-layer planner, a 1-layer realizer, residual conditioning, content and order
    targets.

    Attributes:
        vocab_size: Number of rows in the static table and of output classes.
        embedding_size: Width of the static table.
        hidden_size: Width of the planner and the realizer.
        num_hidden_layers: Transformer layers of the realizer. Zero is allowed.
        planner_layers: Transformer layers of the planner. Zero is allowed.
        num_attention_heads: Attention heads.
        max_position_embeddings: Window length in tokens. A multiple of `span_length`.
        span_length: Tokens per span (`K`). At least 4: the planner reads the last 4 tokens of each span.
        conditioning: `raw` gives every position of a span the span vector; `residual` subtracts the rows of the
            span's tokens emitted so far.
        plan: A `PlanSource` value.
        target: A `PlanTarget` value.
        gamma: Decay of the order weights `gamma**k`.
        plan_loss_weight: Weight of the planner's regression loss (`joint`, `detach`) or of the flow-matching loss
            (`flow`).
        plan_noise: During training, add a random direction of this relative length to each true span vector the
            realizer reads (`oracle`, `flow`).
        planner_only: Train the planner alone on the regression loss, with no realizer (`joint` only).
        flow_unconditional: Give the flow head no context, as a baseline for its loss (`flow` only).
    """

    model_type = 'span_lm'

    vocab_size: int = 29528
    embedding_size: int = 256
    hidden_size: int = 256
    num_hidden_layers: int = 1
    planner_layers: int = 4
    num_attention_heads: int = 4
    max_position_embeddings: int = 512
    span_length: int = 8
    conditioning: str = Conditioning.RESIDUAL.value
    plan: str = PlanSource.JOINT.value
    target: str = PlanTarget.CONTENT_ORDER.value
    gamma: float = 0.7
    plan_loss_weight: float = 1.0
    plan_noise: float = 0.0
    planner_only: bool = False
    flow_unconditional: bool = False

    def validate_staticlm(self) -> None:
        """Reject values the model cannot be built from, and options that would have no effect."""
        plan = PlanSource(self.plan)
        PlanTarget(self.target)
        if Conditioning(self.conditioning) not in SPAN_CONDITIONINGS:
            raise ValueError(f'conditioning must be raw or residual, got {self.conditioning!r}')
        for name in ('vocab_size', 'embedding_size', 'hidden_size', 'num_attention_heads', 'max_position_embeddings'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive, got {getattr(self, name)}')
        for name in ('num_hidden_layers', 'planner_layers'):
            if getattr(self, name) < 0:
                raise ValueError(f'{name} must be >= 0, got {getattr(self, name)}')
        if self.span_length < 4 or self.max_position_embeddings % self.span_length:
            raise ValueError(
                f'span_length must be at least 4 and divide max_position_embeddings, got {self.span_length} and '
                f'{self.max_position_embeddings}'
            )
        if self.plan_noise < 0 or (self.plan_noise and plan not in TRUE_PLANS):
            raise ValueError(f'plan_noise applies to plan=oracle or flow only and must be >= 0, got {self.plan_noise}')
        if self.flow_unconditional and plan != PlanSource.FLOW:
            raise ValueError(f'flow_unconditional applies to plan=flow only, got {plan.value!r}')
        if self.planner_only and plan != PlanSource.JOINT:
            raise ValueError(f'planner_only trains the planner by regression and needs plan=joint, got {plan.value!r}')
