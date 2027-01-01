from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from huggingface_hub.errors import StrictDataclassClassValidationError
from transformers import AutoModelForSequenceClassification

from staticlms import StaticLMConfig, StaticLMForSequenceClassification
from staticlms.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS
from tests.models.static_lm.test_masked_lm import BODIES, D, H, T, V, make_model


def make_classifier(
    num_labels: int = 3, pooling: str = 'mean', body: str = 'bert', input_embedding: str = 'static_small'
) -> StaticLMForSequenceClassification:
    torch.manual_seed(0)
    config = StaticLMConfig(
        vocab_size=V,
        embedding_size=H if input_embedding == 'static_direct' else D,
        input_embedding=input_embedding,
        text_config=BODIES[body],
        classifier_pooling=pooling,
    )
    config.num_labels = num_labels
    return StaticLMForSequenceClassification(config, torch.randn(V, config.embedding_size)).eval()


@pytest.mark.parametrize('body', sorted(BODIES))
def test_mean_pooling_gives_a_text_the_same_logits_alone_and_padded_in_a_batch(body: str) -> None:
    model = make_classifier(body=body)
    short, long = torch.randint(5, V, (1, 3)), torch.randint(5, V, (1, T))
    batch = torch.cat([F.pad(short, (0, T - 3)), long])
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1] * T])
    other_padding = batch.clone()
    other_padding[0, 3:] = 7

    with torch.no_grad():
        alone = model(short).logits
        padded = model(batch, attention_mask=mask).logits
        # Other ids behind the mask change nothing either.
        other = model(other_padding, attention_mask=mask).logits

    torch.testing.assert_close(padded[:1], alone)
    with torch.no_grad():
        states = model.model(short).last_hidden_state
    torch.testing.assert_close(alone, model.classifier(states.mean(dim=1)))
    torch.testing.assert_close(other, padded)


def test_cls_pooling_reads_the_first_state() -> None:
    model = make_classifier(pooling='cls')
    x = torch.randint(5, V, (2, T))

    with torch.no_grad():
        first = model.model(x).last_hidden_state[:, 0]
        torch.testing.assert_close(model(x).logits, model.classifier(first))


def test_classification_loss_is_cross_entropy_and_one_label_is_a_regression() -> None:
    x = torch.randint(5, V, (4, T))
    classifier, regressor = make_classifier(num_labels=3), make_classifier(num_labels=1)
    classes, scores = torch.tensor([0, 2, 1, 2]), torch.tensor([0.5, 4.0, 2.25, 1.0])

    with torch.no_grad():
        out = classifier(x, labels=classes)
        regression = regressor(x, labels=scores)

    assert out.logits.shape == (4, 3) and regression.logits.shape == (4, 1)
    torch.testing.assert_close(out.loss, F.cross_entropy(out.logits, classes))
    torch.testing.assert_close(regression.loss, F.mse_loss(regression.logits[:, 0], scores))


@pytest.mark.parametrize('input_embedding', sorted(INPUT_EMBEDDINGS))
def test_every_trained_parameter_gets_a_gradient(input_embedding: str) -> None:
    model = make_classifier(input_embedding=input_embedding).train()

    loss = model(torch.randint(5, V, (2, T)), labels=torch.tensor([0, 1])).loss
    assert loss is not None
    loss.backward()

    assert [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None] == []


def test_dropout_acts_on_the_pooled_state_in_training_only() -> None:
    config = StaticLMConfig(
        vocab_size=V, embedding_size=D, input_embedding='static', text_config=BODIES['bert'], classifier_dropout=0.5
    )
    model = StaticLMForSequenceClassification(config, torch.randn(V, D))
    x = torch.randint(5, V, (2, T))

    with torch.no_grad():
        assert not torch.equal(model.train()(x).logits, model(x).logits)
        torch.testing.assert_close(model.eval()(x).logits, model(x).logits, rtol=0, atol=0)


def test_a_masked_lm_checkpoint_gives_its_body_and_a_new_classifier(tmp_path: Path) -> None:
    masked = make_model('bert', 'static_small')
    masked.save_pretrained(tmp_path)
    x = torch.randint(5, V, (2, T))

    model = AutoModelForSequenceClassification.from_pretrained(tmp_path, num_labels=2).eval()

    assert type(model) is StaticLMForSequenceClassification and model.config.num_labels == 2
    with torch.no_grad():
        torch.testing.assert_close(model.model(x).last_hidden_state, masked.model(x).last_hidden_state, rtol=0, atol=0)
    assert not any(name.startswith(('transform', 'lm_head')) for name in model.state_dict())


def test_save_and_load_keep_the_logits(tmp_path: Path) -> None:
    model = make_classifier()
    model.save_pretrained(tmp_path)
    x = torch.randint(5, V, (2, T))

    loaded = AutoModelForSequenceClassification.from_pretrained(tmp_path).eval()

    with torch.no_grad():
        torch.testing.assert_close(loaded(x).logits, model(x).logits, rtol=0, atol=0)


def test_an_unknown_pooling_is_refused() -> None:
    with pytest.raises(StrictDataclassClassValidationError, match=r"classifier_pooling must be one of .*got 'max'"):
        StaticLMConfig(vocab_size=V, embedding_size=D, text_config=BODIES['bert'], classifier_pooling='max')
