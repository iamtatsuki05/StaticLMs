"""Start a model's lower end from a trained model: the input embedding (the map after the frozen static table) and the
first body layer, taken from a saved donor of the same shape that reads the same table. The layers above start from
their initialisation. Paper 1's added experiment (notes/p1-init-and-transplant.md of the program): the first layer was
trained on the map's output, so the map comes with it. With `layer_only`, the first layer alone comes from a donor of
any input over the same tokens (the learned-input comparison model): the map starts afresh and has to bring the static
rows into the input space that layer was trained on."""

import torch
from transformers import PreTrainedModel

from staticlms.models.static_lm.modeling_static_lm import StaticLMHeadModel

INPUT_PART = 'input_embedding.'
LAYER0_PARTS = ('text_model.layers.0.', 'text_model.h.0.', 'text_model.encoder.layer.0.')
"""First-layer prefixes inside the base model across supported backbone layouts."""
BODY = 'text_model.'
"""The body's tensors, which a donor of another input must match in name and shape."""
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


def transplant_first_layer(model: PreTrainedModel, donor: str, freeze: bool, layer_only: bool = False) -> list[str]:
    """Copy the input embedding and the first body layer of the saved model `donor` into `model`, and with `freeze`
    keep them out of training (`requires_grad` false, so the optimizer leaves them out). With `layer_only`, copy the
    first body layer alone, from a donor whose input may be another (its own table or map is not taken).

    Returns:
        The names of the parameters and buffers copied.

    Raises:
        ValueError: `model` is not a StaticLM head model that reads the static table at its input, or the donor
            differs from it in the name or shape of any tensor (of the body, with `layer_only`), in its vocabulary
            or body config, or (without `layer_only`) in its input or its static table; or, with `layer_only`, it
            has the same input as `model`.
    """
    if not isinstance(model, StaticLMHeadModel) or model.model.input_table is None:
        raise ValueError('transplant_from takes a StaticLM model whose input reads the static table')
    start = type(model).from_pretrained(donor)
    mine, theirs = model.state_dict(), start.state_dict()
    compared = f'{model.base_model_prefix}.{BODY}' if layer_only else ''
    if _shapes(mine, compared) != _shapes(theirs, compared):
        part = 'body' if layer_only else 'model'
        raise ValueError(f'{donor} is not a {part} of the same shape as this run builds: its tensors differ')
    if start.config.vocab_size != model.config.vocab_size:
        raise ValueError(f'{donor} reads {start.config.vocab_size} tokens, not {model.config.vocab_size}')
    if not layer_only and start.config.input_embedding != model.config.input_embedding:
        raise ValueError(f'{donor} has the input {start.config.input_embedding}, not {model.config.input_embedding}')
    if layer_only and start.config.input_embedding == model.config.input_embedding:
        # A donor of this run's own input gives its map too: that is the full transplant, under its own name.
        raise ValueError(f"{donor} has this run's input {model.config.input_embedding}: take it without layer_only")
    # A kernel computes the same layer; any other difference in the body's config is another layer.
    theirs_text, mine_text = (
        {k: v for k, v in m.config.get_text_config().to_diff_dict().items() if k not in SAME_LAYER}
        for m in (start, model)
    )
    if theirs_text != mine_text:
        changed = sorted(k for k in theirs_text.keys() | mine_text.keys() if theirs_text.get(k) != mine_text.get(k))
        raise ValueError(f'{donor} has another body config: {changed}')
    if not layer_only and not torch.equal(model.model.input_table, start.model.input_table):
        raise ValueError(f'{donor} reads another static table than this run: its first layer saw other inputs')
    base = model.base_model_prefix
    layer_prefixes = [
        f'{base}.{part}' for part in LAYER0_PARTS if any(name.startswith(f'{base}.{part}') for name in mine)
    ]
    if len(layer_prefixes) != 1:
        raise ValueError(
            f'could not resolve a unique first body layer in {type(model.model.text_model).__name__} '
            f'(checked {LAYER0_PARTS})'
        )
    # Direct inputs have no trainable map, but full transplants still require the identical frozen table.
    copy_map = not layer_only and model.config.input_embedding != 'static_direct'
    prefixes = (f'{base}.{INPUT_PART}', layer_prefixes[0]) if copy_map else (layer_prefixes[0],)
    for prefix in prefixes:
        if not any(name.startswith(prefix) for name in mine):
            raise ValueError(f'{prefix} matched no tensors in {type(model).__name__}')
    taken = sorted(name for name in mine if name.startswith(prefixes))
    with torch.no_grad():
        for name in taken:
            mine[name].copy_(theirs[name])
    if freeze:
        for name, parameter in model.named_parameters():
            if name.startswith(prefixes):
                parameter.requires_grad_(False)
    return taken


def _shapes(state: dict[str, torch.Tensor], prefix: str) -> dict[str, tuple[int, ...]]:
    """The shape of each tensor of `state` whose name starts with `prefix`."""
    return {name: tuple(tensor.shape) for name, tensor in state.items() if name.startswith(prefix)}
