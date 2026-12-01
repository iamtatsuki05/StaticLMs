from huggingface_hub.dataclasses import strict
from transformers import PretrainedConfig

from staticlm.models.input_embeddings import InputEmbedding
from staticlm.models.output_embeddings import OutputEmbedding


@strict
class StaticLMConfig(PretrainedConfig):
    """Configuration of `StaticLMModel` and `StaticLMForCausalLM`.

    Defaults match the `minishlab/potion-base-8M` table, the 512-token windows and the one-layer Transformer of the
    preliminary experiment's direct language model.

    Attributes:
        vocab_size: Number of rows in the static table and of output classes.
        embedding_size: Width of the static table.
        hidden_size: Model width.
        num_hidden_layers: Transformer layers. Zero gives a model that sees only the previous token.
        num_attention_heads: Attention heads.
        max_position_embeddings: Longest sequence, in tokens, the model accepts.
        input_embedding: An `InputEmbedding` value: `learned` (the ordinary language model), or `static`,
            `static_small`, `static_unit`, `small_only`, which read the fixed static rows, a small learned table, or
            both, or `static_init`, which reads a trained copy of the static rows.
        output_embedding: An `OutputEmbedding` value: `learned` (a learned matrix) or `static` (scores against the
            fixed static rows through a learned map).
    """

    model_type = 'static_lm'

    vocab_size: int = 29528
    embedding_size: int = 256
    hidden_size: int = 256
    num_hidden_layers: int = 1
    num_attention_heads: int = 4
    max_position_embeddings: int = 512
    input_embedding: str = InputEmbedding.LEARNED.value
    output_embedding: str = OutputEmbedding.LEARNED.value

    def validate_staticlm(self) -> None:
        """Reject values the model cannot be built from."""
        InputEmbedding(self.input_embedding)
        OutputEmbedding(self.output_embedding)
        for name in ('vocab_size', 'embedding_size', 'hidden_size', 'num_attention_heads', 'max_position_embeddings'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive, got {getattr(self, name)}')
        if self.num_hidden_layers < 0:
            raise ValueError(f'num_hidden_layers must be >= 0, got {self.num_hidden_layers}')
