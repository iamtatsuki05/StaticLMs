"""`return_logits=False`: the loss and its gradients without the logits in the output."""

import pytest
import torch

from staticlms import StaticLMConfig, StaticLMForCausalLM, StaticLMForMaskedLM
from tests.text_configs import SMALL_GPT2

V, D = 23, 8
TEXT = {
    'model_type': 'bert',
    'hidden_size': 16,
    'num_hidden_layers': 1,
    'num_attention_heads': 2,
    'intermediate_size': 32,
    'max_position_embeddings': 16,
    'vocab_size': 1,
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
}


def _model(masked: bool) -> StaticLMForCausalLM | StaticLMForMaskedLM:
    torch.manual_seed(0)
    if masked:
        return StaticLMForMaskedLM(StaticLMConfig(vocab_size=V, embedding_size=D, text_config=TEXT), torch.randn(V, D))
    return StaticLMForCausalLM(
        StaticLMConfig(vocab_size=V, embedding_size=D, text_config=SMALL_GPT2), torch.randn(V, D)
    )


@pytest.mark.parametrize('masked', [False, True], ids=['causal', 'masked'])
def test_the_loss_and_gradients_are_those_with_the_logits(masked: bool) -> None:
    model = _model(masked).train()
    ids = torch.randint(0, V, (3, 10), generator=torch.Generator().manual_seed(1))
    labels = ids.masked_fill(torch.rand(ids.shape) < 0.5, -100) if masked else ids.clone()
    results = []
    for return_logits in (True, False):
        model.zero_grad()
        out = model(ids, labels=labels, return_logits=return_logits)
        assert out.loss is not None
        out.loss.backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        results.append((out.loss.detach(), out.logits, grads))

    (kept_loss, kept_logits, kept_grads), (dropped_loss, dropped_logits, dropped_grads) = results
    assert kept_logits is not None and dropped_logits is None
    assert torch.equal(kept_loss, dropped_loss)
    assert kept_grads.keys() == dropped_grads.keys()
    assert all(torch.equal(kept_grads[name], dropped_grads[name]) for name in kept_grads)
