from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub.errors import StrictDataclassClassValidationError
from transformers import AutoConfig, AutoModel

from rescan import ReScanConfig, ReScanDecoder
from rescan.model.backbones import BACKBONES, Backbone
from rescan.model.conditioning import CONDITIONINGS, Conditioning, ResidualConditioning

V, D, H, T = 23, 8, 16, 6


def make_model(backbone: str = 'transformer', num_layers: int = 1, conditioning: str = 'residual') -> ReScanDecoder:
    torch.manual_seed(0)
    config = ReScanConfig(
        vocab_size=V,
        static_dim=D,
        hidden_size=H,
        num_layers=num_layers,
        max_positions=T,
        backbone=backbone,
        conditioning=conditioning,
    )
    return ReScanDecoder(config, torch.randn(V, D)).eval()


def test_registries_cover_every_name() -> None:
    assert set(BACKBONES) == set(Backbone)
    assert set(CONDITIONINGS) == set(Conditioning)


def test_residual_input_is_sentence_minus_earlier_rows() -> None:
    conditioning = ResidualConditioning(D, H)
    torch.nn.init.eye_(conditioning.sentence_proj.weight)
    rows = torch.randn(2, T, D)
    sentence = torch.randn(2, D)

    out = conditioning(sentence, rows)

    for t in range(T):
        torch.testing.assert_close(out[:, t, :D], sentence - rows[:, :t].sum(dim=1))


@pytest.mark.parametrize('conditioning', [c.value for c in Conditioning])
@pytest.mark.parametrize(('backbone', 'num_layers'), [('transformer', 0), ('transformer', 2), ('gru', 1), ('lstm', 1)])
def test_logits_do_not_depend_on_later_tokens(backbone: str, num_layers: int, conditioning: str) -> None:
    model = make_model(backbone, num_layers, conditioning)
    x = torch.randint(0, V, (2, T))
    sentence = model.sentence_embedding(x)
    changed = x.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % V

    with torch.no_grad():
        a = model(x, sentence_embedding=sentence).logits
        b = model(changed, sentence_embedding=sentence).logits

    assert a is not None and b is not None
    torch.testing.assert_close(a[:, :4], b[:, :4])
    assert not torch.allclose(a[:, 4:], b[:, 4:])


def test_default_sentence_embedding_is_sum_of_rows() -> None:
    model = make_model()
    x = torch.randint(0, V, (3, T))
    with torch.no_grad():
        implicit = model(x).logits
        explicit = model(x, sentence_embedding=model.static_table[x].sum(dim=1)).logits
    assert implicit is not None
    torch.testing.assert_close(implicit, explicit)


def test_noise_changes_logits() -> None:
    model = make_model()
    x = torch.randint(0, V, (3, T))
    with torch.no_grad():
        clean = model(x).logits
        noisy = model(x, noise_std=0.5).logits
    assert clean is not None and noisy is not None
    assert not torch.allclose(clean, noisy)


def test_generate_matches_teacher_forced_argmax_on_its_own_output() -> None:
    model = make_model()
    sentence = model.sentence_embedding(torch.randint(0, V, (3, T)))

    tokens = model.generate(sentence, T)

    with torch.no_grad():
        logits = model(tokens, sentence_embedding=sentence).logits
    assert logits is not None
    assert tokens.shape == (3, T)
    assert torch.equal(logits.argmax(dim=-1), tokens)


@pytest.mark.parametrize(
    'overrides',
    [{'backbone': 'mamba'}, {'conditioning': 'mean'}, {'num_layers': -1}, {'hidden_size': 0}],
)
def test_config_rejects_invalid_values(overrides: dict[str, Any]) -> None:
    with pytest.raises(StrictDataclassClassValidationError):
        ReScanConfig(**overrides)


def test_recurrent_backbone_needs_a_layer() -> None:
    with pytest.raises(ValueError, match='num_layers >= 1'):
        make_model('gru', 0)


def test_static_table_shape_is_checked() -> None:
    with pytest.raises(ValueError, match='static_table has shape'):
        ReScanDecoder(ReScanConfig(vocab_size=V, static_dim=D), torch.zeros(V + 1, D))


@pytest.mark.parametrize(('backbone', 'num_layers'), [('transformer', 1), ('gru', 1)])
def test_save_and_load_keep_logits(tmp_path: Path, backbone: str, num_layers: int) -> None:
    model = make_model(backbone, num_layers)
    x = torch.randint(0, V, (2, T))
    model.save_pretrained(tmp_path)

    loaded = ReScanDecoder.from_pretrained(tmp_path).eval()
    auto = AutoModel.from_pretrained(tmp_path).eval()

    assert isinstance(AutoConfig.from_pretrained(tmp_path), ReScanConfig)
    assert isinstance(auto, ReScanDecoder)
    with torch.no_grad():
        expected = model(x).logits
        for other in (loaded, auto):
            torch.testing.assert_close(other(x).logits, expected, rtol=0, atol=0)
