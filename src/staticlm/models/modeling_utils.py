from typing import Any

import torch
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel


class StaticTablePreTrainedModel(PreTrainedModel):
    """A `PreTrainedModel` that keeps a static table as a frozen parameter, saved with the weights.

    A subclass that owns the table calls `_register_static_table` in `__init__` before building its modules.
    """

    def _register_static_table(self, config: PreTrainedConfig, static_table: torch.Tensor | None) -> None:
        """Store `static_table` as the frozen parameter `static_table`.

        Args:
            config: A config with `vocab_size` and `embedding_size`.
            static_table: `(vocab_size, embedding_size)` preprocessed table. `None` gives an all-zero table, for a
                model whose weights are loaded afterwards.
        """
        expected = (config.vocab_size, config.embedding_size)
        if static_table is None:
            static_table = torch.zeros(expected)
        elif tuple(static_table.shape) != expected:
            raise ValueError(f'static_table has shape {tuple(static_table.shape)}, config expects {expected}')
        # A frozen parameter rather than a buffer: DeepSpeed AutoTP's save (`_replace_module_consolidated_state_dict`,
        # 0.20.x) gathers parameters only and would drop a buffer. The state dict key is the same either way.
        self.register_parameter('static_table', nn.Parameter(static_table.float(), requires_grad=False))

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
        """`PreTrainedModel.from_pretrained`, with the static table frozen again.

        transformers (5.x, `core_model_loading.set_param_for_module`) replaces every loaded parameter with a new
        `nn.Parameter` whose `requires_grad` depends only on the dtype, so the loaded table would be trainable.
        """
        loaded = super().from_pretrained(*args, **kwargs)
        model = loaded[0] if isinstance(loaded, tuple) else loaded  # (model, loading_info) with output_loading_info
        model.static_table.requires_grad_(False)
        return loaded
