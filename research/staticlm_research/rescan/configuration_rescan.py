from huggingface_hub.dataclasses import strict
from transformers import PreTrainedConfig

from staticlm.experimental.backbones import Backbone
from staticlm.experimental.rescan.conditioning import Conditioning


@strict
class ReScanConfig(PreTrainedConfig):
    """Configuration of a `ReScanDecoder`.

    Defaults match the `minishlab/potion-base-8M` table (29,528 rows of width 256) and the
    one-layer Transformer used in the preliminary experiment.

    Attributes:
        vocab_size: Number of rows in the static table and of output classes.
        embedding_size: Width of the static table.
        hidden_size: Width of the decoder.
        num_hidden_layers: Backbone depth. Zero is allowed for `transformer`.
        num_attention_heads: Attention heads of the `transformer` backbone.
        max_position_embeddings: Longest sentence, in tokens, the decoder accepts.
        backbone: A `Backbone` value (`transformer`, `gru`, `lstm`).
        conditioning: A `Conditioning` value (`raw`, `show_rows`, `residual`).
    """

    model_type = 'rescan'

    vocab_size: int = 29528
    embedding_size: int = 256
    hidden_size: int = 256
    num_hidden_layers: int = 1
    num_attention_heads: int = 4
    max_position_embeddings: int = 32
    backbone: str = Backbone.TRANSFORMER.value
    conditioning: str = Conditioning.RESIDUAL.value

    def validate_staticlm(self) -> None:
        """Reject values the decoder cannot be built from."""
        Backbone(self.backbone)
        Conditioning(self.conditioning)
        for name in ('vocab_size', 'embedding_size', 'hidden_size', 'num_attention_heads', 'max_position_embeddings'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive, got {getattr(self, name)}')
        if self.num_hidden_layers < 0:
            raise ValueError(f'num_hidden_layers must be >= 0, got {self.num_hidden_layers}')
