from typing import Any, cast

import torch
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel


def checked_static_table(
    config: PreTrainedConfig, static_table: torch.Tensor | None, prefix: str = ''
) -> torch.Tensor:
    """`static_table` in the default dtype, after checking its shape against the config.

    Args:
        config: A config with `vocab_size` and `<prefix>embedding_size`.
        static_table: `(vocab_size, <prefix>embedding_size)` preprocessed table. `None` gives an all-zero table, for a
            model whose weights are loaded afterwards.
        prefix: `output_` for the separate output table of a language model head.

    Raises:
        ValueError: The table has another shape.
    """
    expected = (config.vocab_size, getattr(config, f'{prefix}embedding_size'))
    if static_table is None:
        static_table = torch.zeros(expected)
    elif tuple(static_table.shape) != expected:
        raise ValueError(f'{prefix}static_table has shape {tuple(static_table.shape)}, config expects {expected}')
    # In the default dtype like every other parameter: from_pretrained builds the model with its `dtype` as the
    # default and keeps a parameter built in another dtype as it was built.
    return static_table.to(torch.get_default_dtype())


class StaticTablePreTrainedModel(PreTrainedModel):
    """A `PreTrainedModel` that keeps a static table as a frozen parameter, saved with the weights.

    A subclass that owns the table calls `_register_static_table` in `__init__` before building its modules. Every
    parameter whose name ends in `static_table` is such a table, and stays frozen through `from_pretrained`.
    """

    def _register_static_table(
        self, config: PreTrainedConfig, static_table: torch.Tensor | None, prefix: str = ''
    ) -> None:
        """Store `static_table` as the frozen parameter `<prefix>static_table`.

        Args:
            config: A config with `vocab_size` and `<prefix>embedding_size`.
            static_table: `(vocab_size, <prefix>embedding_size)` preprocessed table. `None` gives an all-zero table,
                for a model whose weights are loaded afterwards.
            prefix: `output_` for the separate output table of a language model head.
        """
        table = checked_static_table(config, static_table, prefix)
        self.register_parameter(f'{prefix}static_table', nn.Parameter(table, requires_grad=False))

    @classmethod
    def from_pretrained(cls, *args: Any, output_loading_info: bool = False, **kwargs: Any) -> Any:
        """`PreTrainedModel.from_pretrained`, with the static tables frozen again.

        transformers (5.x, `core_model_loading.set_param_for_module`) replaces every loaded parameter with a new
        `nn.Parameter` whose `requires_grad` depends only on the dtype, so the loaded table would be trainable.

        Raises:
            ValueError: The checkpoint lacks a static table the model holds, or holds it in another shape (loaded
                with `ignore_mismatched_sizes=True`). transformers would report it as newly initialized, but a static
                table is read, not trained, so it would stay all zero. Or it lacks the trained copy of the rows
                (`rows_table`) of a `static_init` mode, which the model fills from the table only when built with it.
        """
        # transformers annotates the return as the model alone, also with output_loading_info.
        model, loading_info = cast(
            tuple[PreTrainedModel, dict[str, Any]],
            super().from_pretrained(*args, output_loading_info=True, **kwargs),
        )
        missing = sorted(key for key in loading_info['missing_keys'] if key.endswith('static_table'))
        # With ignore_mismatched_sizes, a table of another shape is left out like a missing one.
        mismatched = sorted(key for key, *_ in loading_info['mismatched_keys'] if key.endswith('static_table'))
        if missing or mismatched:
            lacking = []
            if missing:
                lacking.append(f'{missing}')
            if mismatched:
                lacking.append(f'{mismatched} of the shape the config states')
            message = (
                f'the checkpoint has no {" and no ".join(lacking)}: these frozen static tables of {cls.__name__} '
                'would stay all zero.'
            )
            if 'output_static_table' in missing:
                message += (
                    ' A checkpoint saved from the body alone (`model.model.save_pretrained`) has no separate output '
                    'table: load one saved with save_pretrained of the whole model, or build the model with its '
                    f'tables ({cls.__name__}(config, static_table, output_static_table=...)) and load the body weights '
                    'into `model.model`.'
                )
            raise ValueError(message)
        rows = sorted(key for key in loading_info['missing_keys'] if key.endswith('rows_table'))
        rows += sorted(key for key, *_ in loading_info['mismatched_keys'] if key.endswith('rows_table'))
        if rows:
            raise ValueError(
                f'the checkpoint has no {rows} of the shape the config states: these trained copies of static rows start from the static table only '
                'when the model is built with it, and would stay all zero. Build the model with its tables '
                f'({cls.__name__}(config, static_table, ...)) and load the checkpoint into it with '
                'load_state_dict(state_dict, strict=False).'
            )
        for name, parameter in model.named_parameters():
            if name.endswith('static_table'):
                parameter.requires_grad_(False)
        return (model, loading_info) if output_loading_info else model
