"""A projection is an input-side choice, including when the trainable table is shared."""

from pathlib import Path

import pytest
import torch
from huggingface_hub.errors import StrictDataclassClassValidationError

from staticlms import StaticLMConfig, StaticLMForCausalLM
from tests.models.static_lm.test_modeling_static_lm import H, V, gpt2


def model(mode: str, init: str = 'random', output: str = 'learned') -> StaticLMForCausalLM:
    torch.manual_seed(7)
    config = StaticLMConfig(
        input_embedding=mode,
        output_embedding=output,
        input_proj_init=init,
        vocab_size=V,
        embedding_size=H,
        text_config=gpt2(),
    )
    return StaticLMForCausalLM(config, torch.randn(V, H)).eval()


def test_direct_rows_and_initialization_match_the_projected_control() -> None:
    direct = model('static_direct')
    rng = torch.random.get_rng_state()
    projected = model('static')
    assert torch.equal(torch.random.get_rng_state(), rng)
    ids = torch.tensor([[2, 4, 2]])
    assert direct.static_table is not None
    assert torch.equal(direct.model.input_embedding(ids, direct.static_table), direct.static_table[ids])
    assert not list(direct.model.input_embedding.parameters())
    assert not hasattr(direct.model.input_embedding, 'proj')
    for name, value in direct.state_dict().items():
        assert torch.equal(value, projected.state_dict()[name]), name


@pytest.mark.parametrize('mode', ['static', 'learned_proj'])
def test_identity_only_sets_the_input_projection_and_loading_keeps_trained_weights(mode: str, tmp_path: Path) -> None:
    trained = model(mode, 'identity')
    reference = model(mode)
    proj = trained.model.input_embedding.get_submodule('proj')
    assert isinstance(proj, torch.nn.Linear)
    assert torch.equal(proj.weight, torch.eye(H)) and torch.count_nonzero(proj.bias) == 0
    for name, value in trained.state_dict().items():
        if not name.startswith('model.input_embedding.proj.'):
            assert torch.equal(value, reference.state_dict()[name]), name
    with torch.no_grad():
        proj.weight[0, 1] = 3
        proj.bias[0] = 4
    trained.save_pretrained(tmp_path)
    restored = StaticLMForCausalLM.from_pretrained(tmp_path)
    assert restored.config.input_proj_init == 'identity'
    for key, value in trained.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key]), key


def test_projected_tying_uses_the_raw_table_for_output() -> None:
    tied = model('learned_proj', 'identity', 'tied')
    weight = tied.model.input_embedding.get_parameter('embedding.weight')
    assert tied.output_table is weight
    ids = torch.tensor([[2, 4, 2]])
    with torch.no_grad():
        tied.model.input_embedding.get_parameter('proj.bias').fill_(1)
    torch.testing.assert_close(tied.model.input_embedding(ids, None), weight[ids] + 1)
    hidden = torch.randn(1, 3, H)
    torch.testing.assert_close(tied.lm_head(hidden, tied.output_table), hidden @ weight.T + tied.lm_head.bias)


@pytest.mark.parametrize(('mode', 'init'), [('static', 'identity'), ('static_direct', 'random')])
def test_projection_controls_require_matching_widths(mode: str, init: str) -> None:
    with pytest.raises((ValueError, StrictDataclassClassValidationError), match='width'):
        StaticLMForCausalLM(
            StaticLMConfig(input_embedding=mode, input_proj_init=init, embedding_size=H // 2, text_config=gpt2())
        )


@pytest.mark.parametrize(('mode', 'init'), [('learned', 'identity'), ('static_direct', 'identity'), ('static', 'bad')])
def test_invalid_initializers_are_rejected(mode: str, init: str) -> None:
    with pytest.raises(StrictDataclassClassValidationError, match='input_proj_init'):
        StaticLMConfig(input_embedding=mode, input_proj_init=init)
