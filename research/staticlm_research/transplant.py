"""Start a model's lower end from a trained model: the input embedding (the map after the frozen static table) and the
first body layer, taken from a saved donor of the same shape that reads the same table. The layers above start from
their initialisation. Paper 1's added experiment (notes/p1-init-and-transplant.md of the program): the first layer was
trained on the map's output, so the map comes with it."""

import torch
from transformers import PreTrainedModel

from staticlm.models.static_lm.modeling_static_lm import StaticLMHeadModel

PARTS = ('input_embedding.', 'text_model.layers.0.')
"""The tensors taken, by their name inside the base model."""
SAME_LAYER = (
    'rwkv7_kernel',
    'transformers_version',
    'dtype',
    'torch_dtype',
    'pad_token_id',
    'bos_token_id',
    'eos_token_id',
)
"""Body config fields a donor may differ in: how the same layer is computed or recorded (training writes the
tokenizer's token ids into the saved body config)."""


def transplant_first_layer(model: PreTrainedModel, donor: str, freeze: bool) -> list[str]:
    """Copy the input embedding and the first body layer of the saved model `donor` into `model`, and with `freeze`
    keep them out of training (`requires_grad` false, so the optimizer leaves them out).

    Returns:
        The names of the parameters and buffers copied.

    Raises:
        ValueError: `model` is not a StaticLM head model that reads the static table at its input, or the donor
            differs from it in the name or shape of any tensor or in its static table.
    """
    if not isinstance(model, StaticLMHeadModel) or model.model.input_table is None:
        raise ValueError('transplant_from takes a StaticLM model whose input reads the static table')
    start = type(model).from_pretrained(donor)
    mine, theirs = model.state_dict(), start.state_dict()
    shapes = {name: tuple(tensor.shape) for name, tensor in mine.items()}
    if shapes != {name: tuple(tensor.shape) for name, tensor in theirs.items()}:
        raise ValueError(f'{donor} is not a model of the same shape as this run builds: its tensors differ')
    if start.config.input_embedding != model.config.input_embedding:
        raise ValueError(f'{donor} has the input {start.config.input_embedding}, not {model.config.input_embedding}')
    # A kernel computes the same layer; any other difference in the body's config is another layer.
    theirs_text, mine_text = (
        {k: v for k, v in m.config.get_text_config().to_diff_dict().items() if k not in SAME_LAYER}
        for m in (start, model)
    )
    if theirs_text != mine_text:
        changed = sorted(k for k in theirs_text.keys() | mine_text.keys() if theirs_text.get(k) != mine_text.get(k))
        raise ValueError(f'{donor} has another body config: {changed}')
    if not torch.equal(model.model.input_table, start.model.input_table):
        raise ValueError(f'{donor} reads another static table than this run: its first layer saw other inputs')
    prefixes = tuple(f'{model.base_model_prefix}.{part}' for part in PARTS)
    taken = sorted(name for name in mine if name.startswith(prefixes))
    with torch.no_grad():
        for name in taken:
            mine[name].copy_(theirs[name])
    if freeze:
        for name, parameter in model.named_parameters():
            if name.startswith(prefixes):
                parameter.requires_grad_(False)
    return taken
