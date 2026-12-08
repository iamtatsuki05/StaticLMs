"""A recurrent body for `StaticLMForCausalLM` in place of the Transformer of `text_config` (a research prototype).

`text_config` `{"model_type": "recurrent_body", "cell": "lstm", "num_hidden_layers": 6, ...}` builds a pre-norm
residual stack, `x + rnn(norm(x))` per layer, then a final LayerNorm. The state starts at zero for each sequence, so a
block of 512 tokens sees the same context as the Transformer does. There is no cache and no `generate`: the model
trains and scores whole blocks.
"""

from typing import Any, Literal

import torch
from huggingface_hub.dataclasses import strict
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast

from staticlms import StaticLMForCausalLM

Cell = Literal['lstm', 'gru']
CELLS: dict[str, type[nn.LSTM | nn.GRU]] = {'lstm': nn.LSTM, 'gru': nn.GRU}


@strict
class RecurrentBodyConfig(PreTrainedConfig):
    """Configuration of a `RecurrentBody`.

    Attributes:
        cell: `lstm` or `gru`.
        hidden_size: Width of the inputs, the states and the outputs.
        num_hidden_layers: Recurrent layers.
        max_position_embeddings: Longest sequence accepted; it sets the block size of `staticlms train`.
    """

    model_type = 'recurrent_body'

    cell: str = 'lstm'
    hidden_size: int = 256
    num_hidden_layers: int = 6
    max_position_embeddings: int = 512

    def validate_architecture(self) -> None:
        if self.cell not in CELLS:
            raise ValueError(f'cell must be one of {sorted(CELLS)}, got {self.cell!r}')
        for name in ('hidden_size', 'num_hidden_layers', 'max_position_embeddings'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive, got {getattr(self, name)}')


class RecurrentLayer(nn.Module):
    def __init__(self, cell: type[nn.LSTM | nn.GRU], hidden_size: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.rnn = cell(hidden_size, hidden_size, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.rnn(self.norm(x))[0]


class RecurrentBody(PreTrainedModel):
    """Pre-norm residual LSTM or GRU stack that maps `inputs_embeds` `(B, T, H)` to `last_hidden_state` `(B, T, H)`."""

    config_class = RecurrentBodyConfig
    config: RecurrentBodyConfig

    def __init__(self, config: RecurrentBodyConfig) -> None:
        super().__init__(config)
        config.validate_architecture()
        cell = CELLS[config.cell]
        self.layers = nn.ModuleList(RecurrentLayer(cell, config.hidden_size) for _ in range(config.num_hidden_layers))
        self.norm = nn.LayerNorm(config.hidden_size)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        # PyTorch's own initialization of the cells, not transformers' normal with std 0.02.
        if isinstance(module, (nn.LayerNorm, nn.LSTM, nn.GRU)):
            module.reset_parameters()

    def set_input_embeddings(self, value: nn.Module | None) -> None:
        if value is not None:
            raise ValueError('the recurrent body reads inputs_embeds only and holds no token table')

    def make_cache(self) -> None:
        return None

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Any = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        """Hidden states of every position. `position_ids` are not read: the recurrence carries the order.

        Raises:
            ValueError: With a cache, or with padding in `attention_mask`, which the recurrence would read as tokens.
        """
        if cache is not None or use_cache:
            raise ValueError('the recurrent body has no cache; score whole sequences')
        if attention_mask is not None and not bool(attention_mask.all()):
            raise ValueError('the recurrent body reads every position; padding is not supported')
        x = inputs_embeds
        for layer in self.layers:
            x = layer(x)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x))


class RecurrentStep(nn.Module):
    """One decode step of a `StaticLMForCausalLM` whose `text_config` is a `RecurrentBody`, for export.

    `forward(input_ids (B, 1), states (L, S, B, H))` returns the next-token scores `(B, V)` and the next states, with
    `S` 2 for an LSTM (`h`, `c`) and 1 for a GRU. The cells are written out as matrix products rather than calling
    `nn.LSTM` and `nn.GRU`, so the exported graph is plain `MatMul` nodes whatever the exporter makes of RNN modules.
    """

    def __init__(self, model: StaticLMForCausalLM) -> None:
        super().__init__()
        body = model.model.text_model
        if not isinstance(body, RecurrentBody):
            raise TypeError(f'the model has no recurrent body: {type(body).__name__}')
        self.model = model
        self.body = body
        self.state_size = 2 if body.config.cell == 'lstm' else 1

    def initial_states(self, batch_size: int) -> torch.Tensor:
        config = self.body.config
        return torch.zeros(config.num_hidden_layers, self.state_size, batch_size, config.hidden_size)

    def forward(self, input_ids: torch.Tensor, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stem = self.model.model
        x = stem.input_embedding(input_ids, stem.input_table)[:, 0]
        new_states = []
        for layer, state in zip(self.body.layers, states, strict=True):
            assert isinstance(layer, RecurrentLayer)
            w_ih, w_hh, b_ih, b_hh = layer.rnn.all_weights[0]
            h = state[0]
            gi = nn.functional.linear(layer.norm(x), w_ih, b_ih)
            gh = nn.functional.linear(h, w_hh, b_hh)
            if self.state_size == 2:
                i, f, g, o = (gi + gh).chunk(4, dim=-1)
                c = torch.sigmoid(f) * state[1] + torch.sigmoid(i) * torch.tanh(g)
                h = torch.sigmoid(o) * torch.tanh(c)
                new_states.append(torch.stack((h, c)))
            else:
                ir, iz, in_ = gi.chunk(3, dim=-1)
                hr, hz, hn = gh.chunk(3, dim=-1)
                r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
                h = (1 - z) * torch.tanh(in_ + r * hn) + z * h
                new_states.append(h[None])
            x = x + h
        # Scored as (B, 1, H), as the whole-sequence model scores it: exported, a 2-D product becomes a Gemm, which
        # onnxruntime's quantize_dynamic renames before it selects nodes by name.
        logits = self.model.lm_head(self.body.norm(x)[:, None], self.model.output_table)[:, 0]
        return logits, torch.stack(new_states)
