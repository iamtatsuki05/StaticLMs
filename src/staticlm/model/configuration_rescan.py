from huggingface_hub.dataclasses import strict
from transformers import PretrainedConfig

from staticlm.model.backbones import Backbone
from staticlm.model.conditioning import Conditioning


@strict
class ReScanConfig(PretrainedConfig):
    """Configuration of a `ReScanDecoder`.

    Defaults match the `minishlab/potion-base-8M` table (29,528 rows of width 256) and the
    one-layer Transformer used in the preliminary experiment.

    Attributes:
        vocab_size: Number of rows in the static table and of output classes.
        static_dim: Width of the static table.
        hidden_size: Width of the decoder.
        num_layers: Backbone depth. Zero is allowed for `transformer`.
        num_heads: Attention heads of the `transformer` backbone.
        max_positions: Longest sentence, in tokens, the decoder accepts.
        backbone: A `Backbone` value (`transformer`, `gru`, `lstm`).
        conditioning: A `Conditioning` value (`raw`, `show_rows`, `residual`).
    """

    model_type = 'rescan'

    vocab_size: int = 29528
    static_dim: int = 256
    hidden_size: int = 256
    num_layers: int = 1
    num_heads: int = 4
    max_positions: int = 32
    backbone: str = Backbone.TRANSFORMER.value
    conditioning: str = Conditioning.RESIDUAL.value

    def validate_staticlm(self) -> None:
        """Reject values the decoder cannot be built from."""
        Backbone(self.backbone)
        Conditioning(self.conditioning)
        for name in ('vocab_size', 'static_dim', 'hidden_size', 'num_heads', 'max_positions'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive, got {getattr(self, name)}')
        if self.num_layers < 0:
            raise ValueError(f'num_layers must be >= 0, got {self.num_layers}')
