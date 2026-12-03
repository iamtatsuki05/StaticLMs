import logging
import math
import os
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from huggingface_hub import ModelCard, ModelCardData
from safetensors import safe_open
from transformers import PreTrainedConfig

if TYPE_CHECKING:
    from staticlm.models.static_lm import modeling_static_lm

logger = logging.getLogger(__name__)

TEMPLATE = Path(__file__).with_name('model_card_template.md')

INSTALL = 'pip install git+https://github.com/iamtatsuki05/staticlm'
INSTALL_ONNX = "pip install 'staticlm[onnx] @ git+https://github.com/iamtatsuki05/staticlm'"

MARKER = '<!-- Written by staticlm, which rewrites this card when it saves the model here. Remove this line to keep '
MARKER += 'your edits. -->'
"""The first line of a card StaticLM wrote. StaticLM replaces only such a card; a `README.md` without it is kept."""

PLACEHOLDER = '<hub id or directory>'
"""The model id in the usage examples when the card does not know the Hub id."""


def _saved_values(directory: Path) -> int:
    """Values in the `*.safetensors` files of `directory`, which is what the Hub shows as the model's size."""
    total = 0
    for file in sorted(directory.glob('*.safetensors')):
        with safe_open(file, 'pt') as weights:
            names = weights.keys()  # safe_open is not iterable itself
            total += sum(math.prod(weights.get_slice(name).get_shape()) for name in names)
    return total


def _table_source(config: PreTrainedConfig, prefix: str = '') -> str | None:
    """Where a table came from, as the config records it, or `None` for a model built without `from_model2vec`."""
    sha256 = getattr(config, f'{prefix}static_model_sha256')
    if sha256 is None:
        return None
    model_id = getattr(config, f'{prefix}static_model_id')
    if model_id is None:
        where = 'a local model2vec model'
    else:
        revision = getattr(config, f'{prefix}static_model_revision')
        where = f'[{model_id}](https://huggingface.co/{model_id}) at commit `{revision}`'
    return f'{where}, `model.safetensors` with SHA-256 `{sha256}`'


def _hub_tables(config: PreTrainedConfig) -> list[str]:
    """The Hub ids of the tables the model reads or starts rows from: not the input table of a model whose layers use
    none (only its tokenizer), nor one replaced by noise (`static_table_random_seed`)."""
    # modeling_static_lm imports this module.
    from staticlm.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS, OUTPUT_EMBEDDINGS, TableUse

    output_uses = OUTPUT_EMBEDDINGS[config.output_embedding].table is not TableUse.NONE
    input_used = INPUT_EMBEDDINGS[config.input_embedding].table is not TableUse.NONE or (
        output_uses and config.output_embedding_size is None
    )
    tables = []
    if input_used and config.static_model_id is not None and config.static_table_random_seed is None:
        tables.append(config.static_model_id)
    if config.output_embedding_size is not None and config.output_static_model_id is not None:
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
    """Write `README.md`, the Hub model card, of a saved StaticLM model into `directory`, which holds its weights.

    The metadata names `staticlm` as the library and the task, so that the Hub shows the library and the usage. The
    card states the trained parameters (`num_parameters()`) and the values in the weight files, which the Hub shows
    as the model's size and which also count the fixed static tables. A `README.md` that StaticLM did not write (one
    without `MARKER`) is kept, and the card is not written.

    Args:
        model: The saved model.
        directory: Where the model was saved. Its last name is the card's title; neither it nor its full path goes
            into the card.
        model_id: The Hub id (with its namespace) in the usage examples. `None` writes `PLACEHOLDER` and says to
            replace it.
        language: The `language` metadata.
        license: The `license` metadata.
        tags: Tags besides `staticlm`, `static-embeddings` and the task.
        datasets: Hub ids of the training datasets, for the `datasets` metadata.
        hyperparameters: Training arguments to list, by name.
        results: Training and evaluation results to list, by name, each with the step it was logged at.
        best_step: The step whose weights were saved, when they are the best evaluation's
            (`load_best_model_at_end`).
    """
    readme = Path(directory) / 'README.md'
    if readme.exists() and MARKER not in readme.read_text(encoding='utf-8'):
        logger.info(f'kept the README.md in {Path(directory).name}, which StaticLM did not write')
        return
    config = model.config
    pipeline_tag = model.card_pipeline_tag
    base_model = _hub_tables(config)
    card_data = ModelCardData(
        library_name='staticlm',
        pipeline_tag=pipeline_tag,
        tags=list(dict.fromkeys(['staticlm', 'static-embeddings', pipeline_tag, *(tags or [])])),
        base_model=(base_model[0] if len(base_model) == 1 else base_model) or None,
        language=language,
        license=license,
        datasets=datasets,
    )
    # The name as given: resolving `.` would put the working directory's name, a user name in a home directory,
    # into the card.
    name = Path(directory).name
    # Imported here: staticlm.backend.onnx imports the model, whose module imports this one.
    from staticlm.backend.onnx import _refusal

    text_config = config.get_text_config()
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
        onnx_exports=_refusal(text_config) is None,
        transformer=f'`{text_config.model_type}`, hidden size {text_config.hidden_size}, '
        f'{text_config.num_hidden_layers} layer{"" if text_config.num_hidden_layers == 1 else "s"}',
        config=config,
        table_source=_table_source(config),
        output_table_source=_table_source(config, 'output_'),
        trained_parameters=f'{model.num_parameters():,}',
        table_values=f'{table_values:,}',
        saved_values=f'{_saved_values(Path(directory)):,}',
        hyperparameters=hyperparameters,
        results=results,
        best_step=best_step,
        versions={name: version(name) for name in ('staticlm', 'transformers', 'torch')},
    )
    card.save(readme)
