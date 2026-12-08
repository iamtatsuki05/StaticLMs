"""The base of the research models' static tables, held as frozen parameters, which DeepSpeed AutoTP saves. staticlms'
own models hold their tables as buffers."""

from typing import Any, cast

import torch
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel

from staticlms.models.static_lm.modeling_static_lm import TableSlot, check_table_shape, missing_table_error


class StaticTablePreTrainedModel(PreTrainedModel):
    """A `PreTrainedModel` that keeps a static table as a frozen parameter, saved with the weights.

    A subclass that owns the table calls `_register_static_table` in `__init__` before building its modules. Every
    parameter whose name ends in `static_table` is such a table, and stays frozen through `from_pretrained`.
    """

    def _register_static_table(self, config: PreTrainedConfig, static_table: torch.Tensor | None) -> None:
        """Store `static_table` as the frozen parameter `static_table`.

        Args:
            config: A config with `vocab_size` and `embedding_size`.
            static_table: `(vocab_size, embedding_size)` preprocessed table. `None` gives an all-zero table, for a
                model whose weights are loaded afterwards.
        """
        table = check_table_shape(config, static_table, TableSlot.INPUT)
        # A frozen parameter rather than a buffer: DeepSpeed AutoTP's save (`_replace_module_consolidated_state_dict`,
        # 0.20.x) gathers parameters only and would drop a buffer. The state dict key is the same either way.
        # A parameter built in another dtype than the default is kept as built by from_pretrained.
        self.register_parameter(TableSlot.INPUT.buffer_name, nn.Parameter(table, requires_grad=False))

    @classmethod
    def from_pretrained(cls, *args: Any, output_loading_info: bool = False, **kwargs: Any) -> Any:
        """`PreTrainedModel.from_pretrained`, with the static tables frozen again.

        transformers (5.x, `core_model_loading.set_param_for_module`) replaces every loaded parameter with a new
        `nn.Parameter` whose `requires_grad` depends only on the dtype, so the loaded table would be trainable.

        Raises:
            ValueError: The checkpoint lacks a static table the model holds, or holds it in another shape (loaded
                with `ignore_mismatched_sizes=True`). transformers would report it as newly initialized, but a static
                table is read, not trained, so it would stay all zero.
        """
        # transformers annotates the return as the model alone, also with output_loading_info.
        model, loading_info = cast(
            tuple[PreTrainedModel, dict[str, Any]],
            super().from_pretrained(*args, output_loading_info=True, **kwargs),
        )
        if error := missing_table_error(cls, loading_info):
            raise error
        for name, parameter in model.named_parameters():
            if name.endswith('static_table'):
                parameter.requires_grad_(False)
        return (model, loading_info) if output_loading_info else model
