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

TEMPLATE = Path(__file__).with_name('model_card_template.md')

INSTALL = 'pip install git+https://github.com/iamtatsuki05/staticlm'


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


def write_model_card(
    model: 'modeling_static_lm.StaticLMPreTrainedModel',
    directory: str | os.PathLike[str],
    *,
    model_name: str | None = None,
    language: str | list[str] | None = None,
    license: str | None = None,
    tags: list[str] | None = None,
    datasets: list[str] | None = None,
    hyperparameters: dict[str, Any] | None = None,
    results: dict[str, float] | None = None,
) -> None:
    """Write `README.md`, the Hub model card, of a saved staticlm model into `directory`, which holds its weights.

    The metadata names staticlm as the library and the task, so that the Hub shows the library and the usage. The
    card states the trained parameters (`num_parameters()`) and the values in the weight files, which the Hub shows
    as the model's size and which also count the fixed static tables.

    Args:
        model: The saved model.
        directory: Where the model was saved; the card is written there and replaces a `README.md` it holds.
        model_name: The title and the name in the usage examples. `None`: the directory's name.
        language: The `language` metadata.
        license: The `license` metadata.
        tags: Tags besides `staticlm`, `static-embeddings` and the task.
        datasets: Hub ids of the training datasets, for the `datasets` metadata.
        hyperparameters: Training arguments to list, by name.
        results: Training and evaluation results to list, by name.
    """
    directory = Path(directory)
    config = model.config
    pipeline_tag = model.card_pipeline_tag
    model_id = config.static_model_id
    card_data = ModelCardData(
        library_name='staticlm',
        pipeline_tag=pipeline_tag,
        tags=list(dict.fromkeys(['staticlm', 'static-embeddings', pipeline_tag, *(tags or [])])),
        # A table of noise does not come from the model the tokenizer was read from.
        base_model=model_id if model_id is not None and config.static_table_random_seed is None else None,
        language=language,
        license=license,
        datasets=datasets,
    )
    text_config = config.get_text_config()
    table_values = sum(t.numel() for name, t in model.named_buffers() if name.endswith('static_table'))
    card = ModelCard.from_template(
        card_data,
        template_path=str(TEMPLATE),
        model_name=model_name or directory.resolve().name,
        architecture=type(model).__name__,
        install=INSTALL,
        transformer=f'`{text_config.model_type}`, hidden size {text_config.hidden_size}, '
        f'{text_config.num_hidden_layers} layer{"" if text_config.num_hidden_layers == 1 else "s"}',
        config=config,
        table_source=_table_source(config),
        output_table_source=_table_source(config, 'output_'),
        trained_parameters=f'{model.num_parameters():,}',
        table_values=f'{table_values:,}',
        saved_values=f'{_saved_values(directory):,}',
        hyperparameters=hyperparameters,
        results=results,
        versions={name: version(name) for name in ('staticlm', 'transformers', 'torch')},
    )
    card.save(directory / 'README.md')
