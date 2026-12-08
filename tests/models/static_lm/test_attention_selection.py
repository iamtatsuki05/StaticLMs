"""`attn_implementation` on StaticLM models: the names transformers users pass, and the errors for what cannot run."""

from pathlib import Path
from typing import Any

import pytest
import torch
from transformers.utils import is_flash_attn_2_available

from staticlms import StaticLMConfig, StaticLMForCausalLM, StaticLMForMaskedLM
from staticlms.models.static_lm.modeling_static_lm import FULL_BLOCK_SDPA, require_packing_support
from staticlms.trainer import attention_record
from tests.text_configs import SMALL_RWKV7

V, D = 11, 4
LLAMA = {
    'model_type': 'llama',
    'hidden_size': 16,
    'num_hidden_layers': 1,
    'num_attention_heads': 2,
    'num_key_value_heads': 2,
    'intermediate_size': 32,
    'max_position_embeddings': 16,
    'vocab_size': 1,
    'bos_token_id': None,
    'eos_token_id': None,
}
MAMBA = {'model_type': 'mamba', 'hidden_size': 8, 'num_hidden_layers': 1, 'state_size': 4, 'vocab_size': 1}
no_flash_attn = pytest.mark.skipif(is_flash_attn_2_available(), reason='flash-attn is installed with a CUDA GPU')


def _model(
    attn_implementation: str | dict[str, str] | None = None, text_config: dict[str, Any] = LLAMA
) -> StaticLMForCausalLM:
    config = StaticLMConfig(vocab_size=V, embedding_size=D, text_config=text_config)
    if attn_implementation is not None:
        config._attn_implementation = attn_implementation
    return StaticLMForCausalLM(config, torch.randn(V, D))


@pytest.mark.parametrize(('given', 'runs'), [(None, FULL_BLOCK_SDPA), ('sdpa', FULL_BLOCK_SDPA), ('eager', 'eager')])
def test_the_standard_names_reach_the_transformer(given: str | None, runs: str) -> None:
    model = _model(given)

    assert model.config._attn_implementation == (given or 'sdpa')
    assert model.model.text_model.config._attn_implementation == runs


@no_flash_attn
def test_flash_attention_2_without_the_package_names_the_package_and_the_extra() -> None:
    with pytest.raises(ImportError, match=r'flash-attn package.*staticlms\[flash-attn\]'):
        _model('flash_attention_2')


@no_flash_attn
def test_from_pretrained_refuses_flash_attention_2_without_the_package(tmp_path: Path) -> None:
    _model().save_pretrained(tmp_path)

    with pytest.raises(ImportError, match='flash-attn package'):
        StaticLMForCausalLM.from_pretrained(tmp_path, attn_implementation='flash_attention_2')
    assert (
        StaticLMForCausalLM.from_pretrained(
            tmp_path, attn_implementation='eager'
        ).model.text_model.config._attn_implementation
        == 'eager'
    )


def test_flash_attention_2_over_a_transformer_without_it_says_so() -> None:
    with pytest.raises(ValueError, match='not supported by the mamba Transformer'):
        _model('flash_attention_2', MAMBA)


@pytest.mark.parametrize('name', ['flex_attention', 'kernels-community/flash-attn2', 'flash_attention_3'])
def test_other_implementations_are_refused(name: str) -> None:
    with pytest.raises(ValueError, match='attn_implementation must be one of'):
        _model(name)


@pytest.mark.parametrize('given', ['document_ids', '4d_mask'])
def test_flash_attention_2_refuses_packed_rows_and_4d_masks(given: str) -> None:
    model = _model()
    # Set after building, as flash-attn is not installed here; the check comes before any attention runs.
    model.model.text_model.config._attn_implementation = 'flash_attention_2'
    ids = torch.randint(0, V, (2, 6))
    inputs: dict[str, torch.Tensor] = (
        {'document_ids': torch.tensor([[0, 0, 0, 1, 1, 1]] * 2)}
        if given == 'document_ids'
        else {'attention_mask': torch.zeros(2, 1, 6, 6)}
    )

    message = 'packing needs a 4D attention mask' if given == 'document_ids' else '2D padding mask only'
    with pytest.raises(ValueError, match=message):
        model(ids, **inputs)


def test_a_run_on_flash_attention_2_records_full_blocks_without_a_mask() -> None:
    model = _model()
    # Set after building, as flash-attn is not installed here.
    model.model.text_model.config._attn_implementation = 'flash_attention_2'

    assert attention_record(model) == {'attn_implementation': 'flash_attention_2', 'full_blocks_without_mask': True}


@pytest.mark.parametrize('name', ['flex_attention', 'kernels-community/flash-attn2'])
def test_a_text_config_entry_is_held_to_the_same_names(name: str) -> None:
    with pytest.raises(ValueError, match='attn_implementation must be one of'):
        _model({'': 'sdpa', 'text_config': name})  # type: ignore[arg-type]


@no_flash_attn
def test_flash_attention_2_for_the_text_config_alone_needs_the_package() -> None:
    with pytest.raises(ImportError, match='flash-attn package'):
        _model({'': 'sdpa', 'text_config': 'flash_attention_2'})  # type: ignore[arg-type]


@no_flash_attn
def test_the_kernels_hub_never_stands_in_for_flash_attn(monkeypatch: pytest.MonkeyPatch) -> None:
    import transformers.modeling_utils

    monkeypatch.setattr(transformers.modeling_utils, 'is_kernels_available', lambda: True)

    with pytest.raises(ImportError, match='flash-attn package'):
        _model('flash_attention_2')


def test_packing_with_flash_attention_2_is_refused_before_any_text_is_read() -> None:
    model = _model()
    model.model.text_model.config._attn_implementation = 'flash_attention_2'

    with pytest.raises(ValueError, match='packing needs a 4D attention mask'):
        require_packing_support(model, StaticLMForCausalLM)


def test_non_attention_bodies_do_not_get_full_block_sdpa() -> None:
    mixer = _model(None, SMALL_RWKV7)
    assert mixer.model.text_model.config._attn_implementation != FULL_BLOCK_SDPA
    mixer.set_attn_implementation('sdpa')
    assert mixer.model.text_model.config._attn_implementation != FULL_BLOCK_SDPA
    assert attention_record(mixer) == {'attn_implementation': None, 'full_blocks_without_mask': None}

    rwkv_cfg = {
        'model_type': 'rwkv',
        'hidden_size': 16,
        'num_hidden_layers': 2,
        'intermediate_size': 32,
        'vocab_size': 1,
        'bos_token_id': None,
        'eos_token_id': None,
    }
    rwkv = _model(None, rwkv_cfg)
    assert rwkv.model.text_model.config._attn_implementation != FULL_BLOCK_SDPA
    assert attention_record(rwkv) == {'attn_implementation': None, 'full_blocks_without_mask': None}


def test_set_attn_implementation_switches_between_eager_and_full_block_sdpa() -> None:
    model = _model('sdpa')
    assert model.model.text_model.config._attn_implementation == FULL_BLOCK_SDPA

    model.set_attn_implementation('eager')
    assert model.config._attn_implementation == 'eager'
    assert model.model.text_model.config._attn_implementation == 'eager'
    assert attention_record(model) == {'attn_implementation': 'eager', 'full_blocks_without_mask': False}

    model.set_attn_implementation('sdpa')
    assert model.config._attn_implementation == 'sdpa'
    assert model.model.text_model.config._attn_implementation == FULL_BLOCK_SDPA
    assert attention_record(model) == {'attn_implementation': 'sdpa', 'full_blocks_without_mask': True}

    model.model.set_attn_implementation('eager')
    assert model.model.text_model.config._attn_implementation == 'eager'
    model.model.set_attn_implementation('sdpa')
    assert model.model.text_model.config._attn_implementation == FULL_BLOCK_SDPA

    windowed = _model('eager', LLAMA | {'model_type': 'mistral', 'sliding_window': 4})
    windowed.set_attn_implementation('sdpa')
    assert windowed.model.text_model.config._attn_implementation == 'sdpa'

    with pytest.raises(ValueError, match='attn_implementation must be one of'):
        model.set_attn_implementation('flex_attention')
    with pytest.raises(ValueError, match='attn_implementation must be one of'):
        model.set_attn_implementation({'text_config': 'flex_attention'})


def test_check_packing_rejects_sliding_window_even_with_full_attention_layer_types() -> None:
    mistral_with_layers = LLAMA | {
        'model_type': 'mistral',
        'sliding_window': 4,
        'layer_types': ['full_attention'],
    }
    model = _model(text_config=mistral_with_layers)
    with pytest.raises(
        ValueError, match="packing needs full attention in every layer, but mistral has layers of 'sliding_window'"
    ):
        require_packing_support(model, StaticLMForCausalLM)

    modernbert_global = {
        'model_type': 'modernbert',
        'hidden_size': 16,
        'num_hidden_layers': 2,
        'num_attention_heads': 2,
        'intermediate_size': 32,
        'max_position_embeddings': 16,
        'local_attention': 4,
        'global_attn_every_n_layers': 1,
        'vocab_size': 1,
        'pad_token_id': 0,
        'bos_token_id': None,
        'eos_token_id': None,
        'cls_token_id': None,
        'sep_token_id': None,
    }
    mlm = StaticLMForMaskedLM(
        StaticLMConfig(vocab_size=V, embedding_size=D, text_config=modernbert_global), torch.randn(V, D)
    )
    assert require_packing_support(mlm, StaticLMForMaskedLM) is mlm
    assert attention_record(mlm) == {'attn_implementation': 'sdpa', 'full_blocks_without_mask': True}

    lfm2_conv = {
        'model_type': 'lfm2',
        'hidden_size': 16,
        'num_hidden_layers': 2,
        'num_attention_heads': 2,
        'num_key_value_heads': 2,
        'intermediate_size': 32,
        'layer_types': ['conv', 'conv'],
        'max_position_embeddings': 32,
        'vocab_size': 1,
        'bos_token_id': None,
        'eos_token_id': None,
    }
    conv_only = StaticLMForCausalLM(
        StaticLMConfig(vocab_size=V, embedding_size=D, input_embedding='static', text_config=lfm2_conv),
        torch.randn(V, D),
    )
    assert conv_only.model.make_cache() is None
