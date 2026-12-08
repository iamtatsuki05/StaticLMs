import logging
import math
import os
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from huggingface_hub import ModelCard, ModelCardData
from safetensors import safe_open
from transformers import PreTrainedConfig

if TYPE_CHECKING:
    from staticlms.models.static_lm import modeling_static_lm
    from staticlms.models.static_lm.configuration_static_lm import StaticLMConfig
    from staticlms.models.static_lm.modeling_static_lm import TableSlot

logger = logging.getLogger(__name__)

TEMPLATE = Path(__file__).with_name('model_card_template.md')

INSTALL = 'pip install git+https://github.com/iamtatsuki05/StaticLMs'
INSTALL_ONNX = "pip install 'staticlms[onnx] @ git+https://github.com/iamtatsuki05/StaticLMs'"

MARKER = '<!-- Written by staticlms, which rewrites this card when it saves the model here. Remove this line to keep '
MARKER += 'your edits. -->'
"""HTML comment marking a StaticLMs-generated model card; `README.md` files without this marker are preserved."""

PLACEHOLDER = '<hub id or directory>'
"""Placeholder model identifier shown in usage examples when no Hub repository ID is known."""


def _saved_values(directory: Path) -> int:
    """Count total tensor elements across `*.safetensors` in `directory` (the model size shown on Hugging Face Hub)."""
    total = 0
    for file in sorted(directory.glob('*.safetensors')):
        with safe_open(file, 'pt') as weights:
            names = weights.keys()  # safe_open is not iterable itself
            total += sum(math.prod(weights.get_slice(name).get_shape()) for name in names)
    return total


def _table_source(config: PreTrainedConfig, slot: 'TableSlot') -> str | None:
    """Format the provenance string for `slot` from `config`, or return `None` if unrecorded."""
    sha256 = slot.recorded(config, 'sha256')
    if sha256 is None:
        return None
    model_id = slot.recorded(config, 'id')
    if model_id is None:
        where = 'a local model2vec model'
    else:
        revision = slot.recorded(config, 'revision')
        where = f'[{model_id}](https://huggingface.co/{model_id}) at commit `{revision}`'
    return f'{where}, `model.safetensors` with SHA-256 `{sha256}`'


def _hub_tables(config: 'StaticLMConfig') -> list[str]:
    """Return Hub repository IDs of static tables used or copied by `config`, omitting unused or noise-filled tables."""
    # modeling_static_lm imports this module.
    from staticlms.models.static_lm.modeling_static_lm import TablePlan

    plan = TablePlan.of(config)
    tables = []
    if plan.input_table_used and config.static_model_id is not None and config.static_table_random_seed is None:
        tables.append(config.static_model_id)
    if plan.separate_output and config.output_static_model_id is not None:
        tables.append(config.output_static_model_id)
    return list(dict.fromkeys(tables))


def write_model_card(
    model: 'modeling_static_lm.StaticLMPreTrainedModel',
    directory: str | os.PathLike[str],
    *,
    model_id: str | None = None,
    language: str | list[str] | None = None,
    license: str | None = None,
    tags: list[str] | None = None,
    datasets: list[str] | None = None,
    hyperparameters: dict[str, Any] | None = None,
    results: dict[str, tuple[float, int]] | None = None,
    best_step: int | None = None,
) -> None:
    """Write a Hugging Face Hub model card (`README.md`) for `model` into `directory`.

    Sets `library_name: staticlms` and `pipeline_tag` in YAML frontmatter, and reports both trainable parameter counts
    (`model.num_parameters()`) and total saved tensor values (including frozen static tables). If `directory/README.md`
    exists without `MARKER`, leaves it untouched.

    Args:
        model: Saved StaticLM model.
        directory: Directory holding the saved weights. Its basename provides the fallback card title; local filesystem
            paths are omitted from the card.
        model_id: Hub repository ID (`namespace/name`) for usage snippets. Defaults to `PLACEHOLDER` with a note to
            replace it.
        language: Language code(s) for Hub YAML metadata.
        license: License identifier for Hub YAML metadata.
        tags: Additional Hub tags appended after `staticlms`, `static-embeddings`, and the task tag.
        datasets: Hub dataset IDs recorded in YAML metadata.
        hyperparameters: Training hyperparameters to list under `## Training`.
        results: Metric `(value, step)` pairs to list under `## Results`.
        best_step: Checkpoint step of the saved weights when `load_best_model_at_end` is enabled.
    """
    from staticlms.models.static_lm.modeling_static_lm import TableSlot

    readme = Path(directory) / 'README.md'
    if readme.exists() and MARKER not in readme.read_text(encoding='utf-8'):
        logger.info(f'kept the README.md in {Path(directory).name}, which StaticLMs did not write')
        return
    config = cast('StaticLMConfig', model.config)
    pipeline_tag = model.card_pipeline_tag
    base_model = _hub_tables(config)
    card_data = ModelCardData(
        library_name='staticlms',
        pipeline_tag=pipeline_tag,
        tags=list(dict.fromkeys(['staticlms', 'static-embeddings', pipeline_tag, *(tags or [])])),
        base_model=(base_model[0] if len(base_model) == 1 else base_model) or None,
        language=language,
        license=license,
        datasets=datasets,
    )
    # The name as given: resolving `.` would put the working directory's name, a user name in a home directory,
    # into the card.
    name = Path(directory).name
    # Imported here so `import staticlms` does not load `staticlms.backend`.
    from transformers.cache_utils import DynamicCache

    from staticlms.backend import onnx_export_refusal
    from staticlms.models.static_lm.modeling_static_lm import OWN_CACHE_MODEL_TYPES

    text_config = config.get_text_config()
    base_make_cache = getattr(model.base_model, 'make_cache', None)
    if callable(base_make_cache):
        try:
            uses_dynamic_cache = isinstance(base_make_cache(), DynamicCache)
        except (AttributeError, ValueError):
            uses_dynamic_cache = False
    else:
        uses_dynamic_cache = (
            text_config.model_type != 'mixer_body' and text_config.model_type not in OWN_CACHE_MODEL_TYPES
        )
    table_values = sum(t.numel() for key, t in model.named_buffers() if key.endswith('static_table'))
    card = ModelCard.from_template(
        card_data,
        template_path=str(TEMPLATE),
        marker=MARKER,
        model_name=model_id or (name if name not in ('', '.', '..') else 'StaticLM model'),
        model_id=model_id or PLACEHOLDER,
        placeholder=PLACEHOLDER,
        architecture=type(model).__name__,
        install=INSTALL,
        install_onnx=INSTALL_ONNX,
        onnx_exports=onnx_export_refusal(text_config) is None,
        start_token_id=getattr(config, 'text_start_token_id', None),
        uses_dynamic_cache=uses_dynamic_cache,
        transformer=f'`{text_config.model_type}`, hidden size {text_config.hidden_size}, '
        f'{text_config.num_hidden_layers} layer{"" if text_config.num_hidden_layers == 1 else "s"}',
        config=config,
        table_source=_table_source(config, TableSlot.INPUT),
        output_table_source=_table_source(config, TableSlot.OUTPUT),
        trained_parameters=f'{model.num_parameters():,}',
        table_values=f'{table_values:,}',
        saved_values=f'{_saved_values(Path(directory)):,}',
        hyperparameters=hyperparameters,
        results=results,
        best_step=best_step,
        versions={name: version(name) for name in ('staticlms', 'transformers', 'torch')},
    )
    card.save(readme)
