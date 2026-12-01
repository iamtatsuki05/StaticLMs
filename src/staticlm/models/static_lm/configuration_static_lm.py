from typing import Any, ClassVar

from huggingface_hub.dataclasses import strict
from transformers import AutoConfig, PreTrainedConfig
from transformers.configuration_utils import SubConfigSpec

from staticlm.models.input_embeddings import InputEmbedding
from staticlm.models.output_embeddings import OutputEmbedding

DEFAULT_TEXT_CONFIG: dict[str, Any] = {
    'model_type': 'gpt2',
    'n_embd': 256,
    'n_layer': 1,
    'n_head': 4,
    'n_positions': 512,
    'activation_function': 'gelu',
    'resid_pdrop': 0.0,
    'embd_pdrop': 0.0,
    'attn_pdrop': 0.0,
    # Read only by GPT-2's classification heads, but stated so that the dict passes the rule on dropout fields.
    'summary_first_dropout': 0.0,
    # `StaticLMModel` removes the Transformer's token table after building it: one row keeps the build small.
    'vocab_size': 1,
    'bos_token_id': None,
    'eos_token_id': None,
}
"""`GPT2Config` fields of the default Transformer: one pre-LayerNorm layer of width 256 with 4 heads and exact GELU,
without dropout, over 512 positions. These replace GPT-2's defaults (dropout 0.1, `gelu_new`, a 50,257-row token
table and token id 50,256 as BOS and EOS)."""

TEXT_CONFIG_FIELDS = ('hidden_size', 'num_hidden_layers', 'num_attention_heads', 'max_position_embeddings')


def _is_dropout_field(name: str) -> bool:
    # GPT-2 names its dropout rates `*_pdrop`; BERT, Llama, ModernBERT and others `*dropout*`.
    return 'dropout' in name or name.endswith('pdrop')


@strict
class StaticLMConfig(PreTrainedConfig):
    """Configuration of `StaticLMModel` and `StaticLMForCausalLM`.

    The Transformer is any transformers model that accepts `inputs_embeds`, described by `text_config`. Its type
    decides whether attention is causal (`gpt2`, `llama`, ...) or bidirectional (`bert`, `modernbert`, ...). The other
    fields describe what staticlm adds around it. Defaults match the `minishlab/potion-base-8M` table.

    Attributes:
        text_config: The Transformer's config, or a dict with its `model_type` and fields. `None` gives
            `GPT2Config(**DEFAULT_TEXT_CONFIG)`. A dict without `model_type` is an error, and so is a dict that leaves
            out a dropout field (`*dropout*` or `*_pdrop`) whose default for that `model_type` is not 0: GPT-2 and
            BERT default to dropout 0.1, so their dicts must state each rate (0.0 for none).
        vocab_size: Number of rows in the static table and of output classes.
        embedding_size: Width of the static table.
        input_embedding: An `InputEmbedding` value: `learned` (the ordinary language model), or `static`,
            `static_small`, `static_unit`, `small_only`, which read the fixed static rows, a small learned table, or
            both, or `static_init`, which reads a trained copy of the static rows.
        output_embedding: An `OutputEmbedding` value: `learned` (a learned matrix) or `static` (scores against the
            fixed static rows through a learned map).
        static_model_name_or_path: Where the static table was read from. A record only: loading a saved model reads
            the table from its weights. `staticlm-train` sets it.
        static_model_revision: The Hub revision the static table was read at (`None`: the default branch). A record
            only, set by `staticlm-train`.
    """

    model_type = 'static_lm'
    sub_configs_defaults: ClassVar[dict[str, SubConfigSpec]] = {
        'text_config': SubConfigSpec(config_class=AutoConfig, model_type='gpt2', init_kwargs=DEFAULT_TEXT_CONFIG)
    }

    text_config: dict | PreTrainedConfig | None = None
    vocab_size: int = 29528
    embedding_size: int = 256
    input_embedding: str = InputEmbedding.LEARNED.value
    output_embedding: str = OutputEmbedding.LEARNED.value
    static_model_name_or_path: str | None = None
    static_model_revision: str | None = None

    def __post_init__(self, **kwargs: Any) -> None:
        stated = None
        if isinstance(self.text_config, dict):
            if 'model_type' not in self.text_config:
                raise ValueError(
                    'text_config needs a model_type (for example "gpt2" or "bert") that names the Transformer'
                )
            stated = set(self.text_config)
        super().__post_init__(**kwargs)
        if stated is None:
            return
        text_config = self.get_text_config()
        unstated = {
            name: value
            for name, value in type(text_config)().to_dict().items()
            if _is_dropout_field(name) and name not in stated and value
        }
        if unstated:
            raise ValueError(
                f'text_config leaves out dropout fields whose {text_config.model_type} defaults are not 0: {unstated}. '
                'State each one in text_config (0.0 for no dropout).'
            )

    def validate_staticlm(self) -> None:
        """Reject values the model cannot be built from."""
        InputEmbedding(self.input_embedding)
        OutputEmbedding(self.output_embedding)
        for name in ('vocab_size', 'embedding_size'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive, got {getattr(self, name)}')
        # transformers keeps unknown fields as attributes, so these would be ignored without a word.
        misplaced = [name for name in TEXT_CONFIG_FIELDS if name in self.__dict__]
        if misplaced:
            raise ValueError(f'{misplaced} describe the Transformer and belong in text_config')
