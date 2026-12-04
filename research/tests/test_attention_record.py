"""What a run records of its attention for the research bodies (`staticlm.trainer.attention_record`)."""

import pytest
import torch
from transformers import AutoConfig

import staticlm_research  # noqa: F401  (registers the research bodies)
from staticlm import StaticLMForCausalLM
from staticlm.trainer import attention_record

CONFIGS = 'research/config/model'


@pytest.mark.parametrize(
    ('config', 'expected'),
    [
        # Bodies that call SDPA themselves or recur: their config's implementation is not what they run.
        ('arch2/lm_hymba_S0.json', {'attn_implementation': None, 'full_blocks_without_mask': None}),
        ('lm_lstm4.json', {'attn_implementation': None, 'full_blocks_without_mask': None}),
        # A transformers body under a research subclass keeps transformers' attention functions.
        ('lfm2/lm_lfm2_norope_S0.json', {'attn_implementation': 'staticlm_sdpa', 'full_blocks_without_mask': True}),
    ],
)
def test_a_research_body_records_the_attention_it_runs(config: str, expected: dict[str, object]) -> None:
    loaded = AutoConfig.from_pretrained(f'{CONFIGS}/{config}')
    model = StaticLMForCausalLM(loaded, torch.randn(loaded.vocab_size, loaded.embedding_size))

    assert attention_record(model) == expected
