"""Which card the Trainer's pushes put in the Hub repository: `StaticLMTrainer.keeps_hub_card`."""

import logging
from pathlib import Path
from typing import Any

import httpx2
import pytest
from huggingface_hub import ModelCard, constants
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

from staticlms.cli.train import train
from staticlms.model_card import MARKER
from tests.cli.conftest import Parse
from tests.hub import FakeHub

HAND_WRITTEN = b'---\nlicense: mit\n---\n\nMy own words.\n'
STRATEGIES = ['end', 'every_save', 'checkpoint', 'all_checkpoints']


def _push_config(train_config: dict[str, Any], strategy: str, **changes: Any) -> dict[str, Any]:
    # hub_always_push: a push still running would otherwise skip the next one.
    return train_config | {
        'max_steps': 4,
        'save_strategy': 'steps',
        'save_steps': 2,
        'push_to_hub': True,
        'hub_model_id': 'user/tiny',
        'hub_strategy': strategy,
        'hub_always_push': True,
        **changes,
    }


def _uploaded_cards(hub: FakeHub) -> int:
    return sum('README.md' in paths for _, paths in hub.commits)


@pytest.mark.parametrize('strategy', STRATEGIES)
def test_a_hand_written_hub_card_stays_through_every_push(
    train_config: dict[str, Any], parse: Parse, hub: FakeHub, strategy: str, caplog: pytest.LogCaptureFixture
) -> None:
    hub.repos['user/tiny'] = {'README.md': HAND_WRITTEN}

    with caplog.at_level(logging.WARNING, logger='staticlms.trainer'):
        output_dir = train(parse(_push_config(train_config, strategy)))

    assert hub.repos['user/tiny']['README.md'] == HAND_WRITTEN and _uploaded_cards(hub) == 0
    assert 'model.safetensors' in hub.files('user/tiny')
    assert MARKER in (output_dir / 'README.md').read_text()
    kept = [r.message for r in caplog.records if 'was not written by StaticLMs' in r.message]
    assert len(kept) == 1 and f'{output_dir}/README.md' in kept[0]


def test_a_new_repository_gets_the_card_with_the_training_arguments_at_the_end(
    train_config: dict[str, Any], parse: Parse, hub: FakeHub
) -> None:
    output_dir = train(parse(_push_config(train_config, 'every_save', learning_rate=2e-3)))

    # The pushes during training upload output_dir as it is, which holds no card before the end.
    assert [('README.md' in paths) for _, paths in hub.commits] == [False, False, True]
    card = ModelCard.load(hub.downloads_of('user/tiny') / 'README.md')
    assert '- learning_rate: 0.002' in card.text
    assert hub.text('user/tiny') == (output_dir / 'README.md').read_text()


def test_training_again_replaces_the_card_of_the_earlier_run(
    train_config: dict[str, Any], parse: Parse, hub: FakeHub, tmp_path: Path
) -> None:
    train(parse(_push_config(train_config, 'end', learning_rate=2e-3)))

    train(parse(_push_config(train_config, 'end', learning_rate=1e-3, output_dir=str(tmp_path / 'again'))))

    text = hub.text('user/tiny')
    assert '- learning_rate: 0.001' in text and '- learning_rate: 0.002' not in text


def test_a_hand_written_card_in_another_encoding_stays(
    train_config: dict[str, Any], parse: Parse, hub: FakeHub
) -> None:
    card = 'Mes propres mots, écrits en Latin-1.\n'.encode('latin-1')
    hub.repos['user/tiny'] = {'README.md': card}

    train(parse(_push_config(train_config, 'end')))

    assert hub.repos['user/tiny']['README.md'] == card and _uploaded_cards(hub) == 0


def test_the_check_reads_the_default_branch_without_the_download_cache(
    train_config: dict[str, Any], parse: Parse, hub: FakeHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    download = hub._download

    def recorded(api: object, repo_id: str, filename: str, **kwargs: Any) -> str:
        calls.append(kwargs)
        return download(repo_id, filename, **kwargs)

    monkeypatch.setattr('huggingface_hub.HfApi.hf_hub_download', recorded)

    train(parse(_push_config(train_config, 'end', hub_revision='dev')))

    # A cached copy could be an older card, which hf_hub_download returns when the Hub cannot be reached.
    assert len(calls) == 1 and calls[0].get('revision') is None
    assert calls[0]['cache_dir'] is not None and calls[0]['cache_dir'] != constants.HF_HUB_CACHE


ERRORS = {
    'no connection': LocalEntryNotFoundError('the Hub cannot be reached and the file is not in the cache'),
    'Hub error': HfHubHTTPError('server error', response=httpx2.Response(500, request=httpx2.Request('GET', 'x'))),
    'other error': RuntimeError('etag is empty'),
}


@pytest.mark.parametrize('error', ERRORS, ids=list(ERRORS))
@pytest.mark.parametrize('strategy', STRATEGIES)
def test_a_card_that_cannot_be_read_is_left_out_and_training_goes_on(
    train_config: dict[str, Any],
    parse: Parse,
    hub: FakeHub,
    strategy: str,
    error: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def failing(*args: Any, **kwargs: Any) -> str:
        raise ERRORS[error]

    monkeypatch.setattr('huggingface_hub.HfApi.hf_hub_download', failing)

    with caplog.at_level(logging.WARNING, logger='staticlms.trainer'):
        output_dir = train(parse(_push_config(train_config, strategy)))

    assert (output_dir / 'checkpoint-4').exists() and 'model.safetensors' in hub.files('user/tiny')
    assert _uploaded_cards(hub) == 0
    assert any('could not be read' in r.message for r in caplog.records)
