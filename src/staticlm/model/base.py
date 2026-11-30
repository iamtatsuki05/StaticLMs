from typing import Any

import torch
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_layers import GradientCheckpointingLayer


class StaticTableModel(PreTrainedModel):
    """Base of the staticlm models: a frozen static table, PyTorch's default initialization and checked
    activation checkpointing.

    Subclasses call `_register_static_table` in `__init__` before building their modules.
    """

    main_input_name = 'input_ids'
    supports_gradient_checkpointing = True
    static_table: torch.Tensor

    def _register_static_table(self, config: PretrainedConfig, static_table: torch.Tensor | None) -> None:
        """Store `static_table` as the frozen parameter `static_table`.

        Args:
            config: A config with `vocab_size` and `static_dim`.
            static_table: `(vocab_size, static_dim)` preprocessed table. `None` gives an all-zero table, for a model
                whose weights are loaded afterwards.
        """
        expected = (config.vocab_size, config.static_dim)
        if static_table is None:
            static_table = torch.zeros(expected)
        elif tuple(static_table.shape) != expected:
            raise ValueError(f'static_table has shape {tuple(static_table.shape)}, config expects {expected}')
        # A frozen parameter rather than a buffer: DeepSpeed AutoTP's save (`_replace_module_consolidated_state_dict`,
        # 0.20.x) gathers parameters only and would drop a buffer. The state dict key is the same either way.
        self.static_table = nn.Parameter(static_table.float(), requires_grad=False)

    def _init_weights(self, module: nn.Module) -> None:
        # PyTorch's default initialization, which the reference experiments were trained with.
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

    def fit_to_data(self, windows: torch.Tensor) -> None:
        """Set statistics read from training windows `(N, T)` before training. Most models have none."""

    def layer_summary(self) -> str:
        """The config fields that decide whether the model has Transformer layers, for error messages."""
        return f'num_layers={self.config.num_layers}'
