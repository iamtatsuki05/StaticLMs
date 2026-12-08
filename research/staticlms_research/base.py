from typing import Any

from torch import nn
from transformers.modeling_layers import GradientCheckpointingLayer

from staticlms_research.modeling_utils import StaticTablePreTrainedModel


class ExperimentalPreTrainedModel(StaticTablePreTrainedModel):
    """Base of the research models: PyTorch's default initialization and checked activation checkpointing.

    Their own blocks (`staticlms_research.backbones`) and this initialization are what the stored parity references
    of the preliminary experiment were computed with.
    """

    supports_gradient_checkpointing = True

    def _init_weights(self, module: nn.Module) -> None:
        # The transformers default (normal with std 0.02) changes the scale of every embedding.
        if isinstance(module, (nn.Linear, nn.Embedding, nn.LayerNorm, nn.GRU, nn.LSTM)):
            module.reset_parameters()

    def activation_checkpointing_enable(
        self,
        activation_checkpointing_kwargs: dict[str, Any] | None = None,
        every_n_layers: int = 1,
        offload: bool = False,
    ) -> None:
        """Recompute each Transformer layer in the backward pass instead of keeping its activations.

        Raises:
            ValueError: When the model has no Transformer layer to recompute.
        """
        if not any(isinstance(module, GradientCheckpointingLayer) for module in self.modules()):
            raise ValueError(
                f'activation checkpointing recomputes Transformer layers, but {self.layer_summary()} has none; '
                'turn activation_checkpointing off'
            )
        super().activation_checkpointing_enable(activation_checkpointing_kwargs, every_n_layers, offload)

    def layer_summary(self) -> str:
        """The config fields that decide whether the model has Transformer layers, for error messages."""
        raise NotImplementedError
