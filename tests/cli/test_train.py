import hashlib
import importlib.util
import json
import logging
import math
import shutil
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from datasets import Dataset
from huggingface_hub import ModelCard
from huggingface_hub.errors import StrictDataclassClassValidationError
from safetensors.numpy import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BertTokenizer, GenerationConfig

from staticlms import StaticLMForCausalLM, StaticLMForMaskedLM
from staticlms.cli import main
from staticlms.cli.arguments import ArgumentsError
from staticlms.cli.train import build_model, build_trainer, card_datasets, save_final_model, train
from staticlms.static_table import load_static_table
from tests.cli.conftest import Parse, V, run_card_usage
from tests.hub import FakeHub
from tests.text_configs import SMALL_GPT2, small_gpt2_overrides
from tests.text_data import save_tokenizer


def test_train_saves_the_model_its_tokenizer_and_card_at_the_root_of_output_dir(
    train_config: dict[str, Any], parse: Parse
) -> None:
    train_config['learning_rate'] = 2e-3

    saved = train(parse(train_config))

    assert saved == Path(train_config['output_dir'])
    model = StaticLMForCausalLM.from_pretrained(saved)
    assert model.config.vocab_size == 40 and model.config.input_embedding == 'learned'
    assert AutoTokenizer.from_pretrained(saved).convert_tokens_to_ids(['[PAD]', '[SEP]']) == [0, 3]
    assert not (saved / 'final').exists()
    card = ModelCard.load(saved / 'README.md')
    assert (card.data.library_name, card.data.pipeline_tag) == ('staticlms', 'text-generation')
    # The table is a local directory, so no base model, and the card shows no path of this machine.
    assert card.data.base_model is None and card.data.datasets is None
    assert '- learning_rate: 0.002' in card.text and '- training_steps: 40' in card.text
    assert '- train_loss: ' in card.text
    assert str(Path(train_config['output_dir']).parent) not in card.content


def test_the_card_names_a_hub_dataset_but_not_a_local_one(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    files = {'train_file': None, 'validation_file': None}
    for dataset_name, datasets in (('org/corpus', ['org/corpus']), (str(tmp_path), None)):
        assert card_datasets(parse(train_config | files | {'dataset_name': dataset_name}).data_args) == datasets


# Without hub_model_id the Trainer creates a repository named after output_dir in the user's namespace.
@pytest.mark.parametrize(
    ('hub_model_id', 'repo_id'), [('someone/tiny-staticlms', 'someone/tiny-staticlms'), (None, 'someone/out')]
)
def test_the_card_a_push_uploads_is_the_card_written_in_output_dir(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch, hub_model_id: str | None, repo_id: str
) -> None:
    uploads: list[str] = []

    class Api:
        def create_repo(self, repo_id: str, **kwargs: Any) -> Any:
            return SimpleNamespace(repo_id=repo_id if '/' in repo_id else f'someone/{repo_id}')

        def upload_folder(self, *, folder_path: str, **kwargs: Any) -> str:
            uploads.append((Path(folder_path) / 'README.md').read_text())
            return 'commit'

    monkeypatch.setattr('transformers.trainer.hf_api', Api)
    train_config.update(push_to_hub=True, hub_model_id=hub_model_id, hub_strategy='end', max_steps=2)
    trainer = build_trainer(parse(train_config))
    trainer.card_datasets = ['org/corpus']
    trainer.train()

    output_dir = save_final_model(trainer)

    local = (output_dir / 'README.md').read_text()
    assert uploads and uploads[-1] == local
    card = ModelCard.load(output_dir / 'README.md')
    assert card.data.datasets == ['org/corpus']
    # The usage examples name the Hub id with its namespace, which pipeline() can read.
    assert f"model='{repo_id}'" in card.text


# TensorBoard's default log directory as the Trainer names it, written by the test so that it needs no tensorboard.
RUNS = 'runs/Dec01_00-00-00_somehost/events.out.tfevents.0.somehost.0'
# What W&B writes into WANDB_DIR, here output_dir: a run directory, its link latest-run, and its logs.
WANDB = (
    'wandb/offline-run-20261201_000000-abcd1234/run-abcd1234.wandb',
    'wandb/latest-run/files/output.log',
    'wandb/debug.log',
    '.wandb/debug.log',  # the directory's name with WANDB_USE_DOT_WANDB
)


def _files(directory: Path) -> set[str]:
    return {str(path.relative_to(directory)) for path in directory.rglob('*') if path.is_file()}


@pytest.mark.parametrize('push', ['staticlms train', 'push_to_hub()', 'every_save', 'checkpoint', 'all_checkpoints'])
def test_a_push_leaves_out_the_logs_and_the_training_arguments(
    train_config: dict[str, Any], parse: Parse, hub: FakeHub, push: str
) -> None:
    # hub_always_push: a push still running would otherwise skip the next one.
    train_config.update(max_steps=4, save_strategy='steps', save_steps=2, hub_always_push=True)
    if push != 'push_to_hub()':
        strategy = 'end' if push == 'staticlms train' else push
        train_config.update(push_to_hub=True, hub_model_id='user/tiny', hub_strategy=strategy)
    output_dir = Path(train_config['output_dir'])
    for log in (RUNS, *WANDB):
        (output_dir / log).parent.mkdir(parents=True, exist_ok=True)
        (output_dir / log).write_bytes(b'log')

    if push == 'push_to_hub()':
        trainer = build_trainer(parse(train_config))
        trainer.train()
        trainer.push_to_hub()
    else:
        train(parse(train_config))

    on_disk = _files(output_dir)
    assert {RUNS, *WANDB, 'training_args.bin', 'checkpoint-4/training_args.bin'} <= on_disk
    uploaded = _files(hub.downloads_of('user/out' if push == 'push_to_hub()' else 'user/tiny'))
    assert {f for f in uploaded if '/' not in f} == {f for f in on_disk if '/' not in f} - {'training_args.bin'}
    folders = {'checkpoint': ['last-checkpoint'], 'all_checkpoints': ['checkpoint-2', 'checkpoint-4']}.get(push, [])
    assert sorted({f.split('/')[0] for f in uploaded if '/' in f}) == folders
    for folder in folders:
        source = output_dir / ('checkpoint-4' if folder == 'last-checkpoint' else folder)
        assert {f.split('/', 1)[1] for f in uploaded if f.startswith(f'{folder}/')} == _files(source) - {
            'training_args.bin'
        }


def test_a_checkpoint_uploaded_without_the_training_arguments_resumes(
    train_config: dict[str, Any], parse: Parse, hub: FakeHub, tmp_path: Path
) -> None:
    train_config.update(max_steps=2, logging_steps=1, save_strategy='steps', save_steps=2)
    train(parse(train_config | {'push_to_hub': True, 'hub_model_id': 'user/tiny', 'hub_strategy': 'checkpoint'}))
    checkpoint = hub.downloads_of('user/tiny') / 'last-checkpoint'
    assert not (checkpoint / 'training_args.bin').exists()

    resumed = train(
        parse(
            train_config
            | {'max_steps': 4, 'output_dir': str(tmp_path / 'resumed'), 'resume_from_checkpoint': str(checkpoint)}
        )
    )

    uploaded = json.loads((checkpoint / 'trainer_state.json').read_text())['log_history']
    state = json.loads((resumed / 'checkpoint-4' / 'trainer_state.json').read_text())
    # The logs of steps 1 and 2 are the checkpoint's, timings included, so the run went on from step 2.
    assert state['global_step'] == 4 and state['log_history'][:2] == uploaded[:2]


def test_the_card_reports_the_evaluation_of_the_best_step_whose_weights_are_saved(
    train_config: dict[str, Any], parse: Parse
) -> None:
    # Treating a higher loss as better makes the first evaluation, at step 3, the best one.
    train_config.update(
        max_steps=9,
        eval_strategy='steps',
        eval_steps=3,
        save_strategy='steps',
        save_steps=3,
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
        greater_is_better=True,
    )
    trainer = build_trainer(parse(train_config))
    trainer.train()

    output_dir = save_final_model(trainer)

    evaluations = {log['step']: log['eval_loss'] for log in trainer.state.log_history if 'eval_loss' in log}
    assert trainer.state.best_global_step == 3 and evaluations[3] != evaluations[9]
    text = ModelCard.load(output_dir / 'README.md').text
    assert 'The saved weights are those of step 3' in text
    assert f'- eval_loss: {evaluations[3]} (step 3)' in text
    assert not [p for p in output_dir.glob('checkpoint-*/README.md')]


def test_the_card_usage_runs_against_the_saved_directory(train_config: dict[str, Any], parse: Parse) -> None:
    # Room for the example's prompt and its 32 new tokens.
    train_config.update(text_config_overrides=small_gpt2_overrides(n_embd=32, n_positions=64), max_steps=1)
    output_dir = train(parse(train_config))

    # The pipeline's example, and the ONNX Runtime one when the onnx extra is installed.
    assert run_card_usage(output_dir) == 1 + (importlib.util.find_spec('onnxruntime') is not None)


def test_a_readme_of_your_own_stays_through_a_resumed_run(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(save_strategy='steps', save_steps=2, max_steps=2)
    output_dir = train(parse(train_config))
    (output_dir / 'README.md').write_text('my own card\n')

    train(parse(train_config | {'max_steps': 4, 'resume_from_checkpoint': str(output_dir / 'checkpoint-2')}))

    assert (output_dir / 'README.md').read_text() == 'my own card\n'


def test_the_card_lists_the_schedule_arguments(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(
        lr_scheduler_type='warmup_stable_decay',
        lr_scheduler_kwargs={'num_decay_steps': 4, 'decay_type': 'linear', 'min_lr_ratio': 0.0},
    )
    output_dir = train(parse(train_config))

    text = ModelCard.load(output_dir / 'README.md').text
    assert "- lr_scheduler_kwargs: {'decay_type': 'linear', 'min_lr_ratio': 0.0, 'num_decay_steps': 4}" in text


@pytest.mark.parametrize(('add_special_tokens', 'eos_token_id'), [(True, 3), (False, None)])
def test_generation_stops_at_sep_when_the_texts_end_in_it(
    train_config: dict[str, Any], parse: Parse, add_special_tokens: bool, eos_token_id: int | None
) -> None:
    saved = train(parse(train_config | {'add_special_tokens': add_special_tokens, 'max_steps': 1}))

    assert GenerationConfig.from_pretrained(saved).eos_token_id == eos_token_id


def test_training_records_the_pad_token_without_the_trainers_warning(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr('transformers.trainer_utils.logger.warning', lambda message, *args: warnings.append(message))

    saved = train(parse(train_config | {'max_steps': 1}))

    assert not [w for w in warnings if 'PAD/BOS/EOS' in w]
    loaded = StaticLMForCausalLM.from_pretrained(saved)
    assert loaded.config.get_text_config().pad_token_id == loaded.generation_config.pad_token_id == 0


def test_main_trains_from_a_config_file_and_flags(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parse(train_config)  # writes tmp_path / 'train.yaml'
    output_dir = tmp_path / 'from_flags'
    monkeypatch.setattr(
        'sys.argv', ['staticlms', 'train', str(tmp_path / 'train.yaml'), '--output_dir', str(output_dir)]
    )
    main()
    assert (output_dir / 'model.safetensors').exists()


def _write_lm_config(path: Path, **text_config: Any) -> str:
    text_config = SMALL_GPT2 | {'n_embd': 32, 'n_positions': 8} | text_config
    path.write_text(json.dumps({'model_type': 'static_lm', 'text_config': text_config}))
    return str(path)


def test_config_file_reads_model_config_json(train_config: dict[str, Any], parse: Parse, tmp_path: Path) -> None:
    del train_config['model_type']
    train_config.update(
        config_name=_write_lm_config(tmp_path / 'model.json'),
        config_overrides='input_embedding=static',
        text_config_overrides='n_layer=2',
    )
    model = build_trainer(parse(train_config)).model
    assert isinstance(model, StaticLMForCausalLM)
    text_config = model.config.get_text_config()
    assert (text_config.hidden_size, text_config.num_hidden_layers) == (32, 2)
    assert (model.config.input_embedding, model.config.vocab_size) == ('static', 40)


def test_model_config_json_rejects_an_unknown_text_config_key(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    del train_config['model_type']
    train_config['config_name'] = _write_lm_config(tmp_path / 'model.json', n_layers=2)
    with pytest.raises(ValueError, match=r"text_config of .* has keys that GPT2Config lacks: \['n_layers'\]"):
        build_trainer(parse(train_config))


def test_text_config_overrides_need_a_static_lm_model(train_config: dict[str, Any], parse: Parse) -> None:
    del train_config['config_overrides']
    train_config.update(model_type='gpt2', text_config_overrides='n_layer=2')
    with pytest.raises(ValueError, match="text_config_overrides needs a static_lm model, got model_type='gpt2'"):
        build_trainer(parse(train_config))


def _losses(trainer: Any) -> list[float]:
    return [entry['loss'] for entry in trainer.state.log_history if 'loss' in entry]


def test_tiny_training_loss_goes_down(train_config: dict[str, Any], parse: Parse) -> None:
    trainer = build_trainer(parse(train_config))
    trainer.train()
    losses = _losses(trainer)
    assert len(losses) == 8
    assert losses[-1] < losses[0] - 0.5


def _lr_factors(train_config: dict[str, Any], parse: Parse, **training: Any) -> list[float]:
    train_config.update(training)
    trainer = build_trainer(parse(train_config))
    trainer.create_optimizer_and_scheduler(num_training_steps=100)
    scheduler = trainer.lr_scheduler
    assert isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR)
    return [scheduler.lr_lambdas[0](step) for step in range(101)]


def _wsd_factors(train_config: dict[str, Any], parse: Parse, decay_type: str) -> list[float]:
    """100 steps: warmup 10, stable 50, decay 40 (steps 60 to 100)."""
    return _lr_factors(
        train_config,
        parse,
        lr_scheduler_type='warmup_stable_decay',
        warmup_steps=0.1,
        lr_scheduler_kwargs={'num_decay_steps': 40, 'decay_type': decay_type, 'min_lr_ratio': 0.0},
    )


def test_wsd_schedule_warms_up_holds_then_decays_linearly(train_config: dict[str, Any], parse: Parse) -> None:
    f = _wsd_factors(train_config, parse, 'linear')
    assert f[:11] == pytest.approx([step / 10 for step in range(11)])
    assert f[10:61] == pytest.approx([1.0] * 51)
    assert [f[70], f[80], f[90], f[100]] == pytest.approx([0.75, 0.5, 0.25, 0.0])
    assert f[60:] == pytest.approx([1 - step / 40 for step in range(41)])


def test_the_default_schedule_is_wsd_with_a_linear_decay_over_the_last_30_percent(
    train_config: dict[str, Any], parse: Parse
) -> None:
    f = _lr_factors(train_config, parse, warmup_steps=10)
    assert f[:11] == pytest.approx([step / 10 for step in range(11)])
    assert f[10:71] == pytest.approx([1.0] * 61)
    assert f[70:] == pytest.approx([1 - step / 30 for step in range(31)])


def test_wsd_num_decay_steps_below_1_is_a_share_of_the_steps(train_config: dict[str, Any], parse: Parse) -> None:
    kwargs = {'num_decay_steps': 0.4, 'decay_type': 'linear', 'min_lr_ratio': 0.0}
    assert _lr_factors(train_config, parse, warmup_steps=0.1, lr_scheduler_kwargs=kwargs) == _wsd_factors(
        train_config, parse, 'linear'
    )


@pytest.mark.parametrize('decay', [1.5, -1, '0.3', True])
def test_wsd_num_decay_steps_must_be_steps_or_a_share(train_config: dict[str, Any], parse: Parse, decay: Any) -> None:
    with pytest.raises(ValueError, match='num_decay_steps of warmup_stable_decay must be'):
        parse(train_config | {'lr_scheduler_kwargs': {'num_decay_steps': decay}})


def test_wsd_schedule_can_still_decay_with_a_cosine(train_config: dict[str, Any], parse: Parse) -> None:
    f = _wsd_factors(train_config, parse, 'cosine')
    assert f[10:61] == pytest.approx([1.0] * 51)
    assert [f[70], f[80], f[90], f[100]] == pytest.approx(
        [0.5 + 0.5 * math.cos(math.pi * q) for q in (0.25, 0.5, 0.75, 1)]
    )
    assert all(a > b for a, b in pairwise(f[60:]))


def test_cosine_schedule_is_selected_by_name(train_config: dict[str, Any], parse: Parse) -> None:
    f = _lr_factors(train_config, parse, lr_scheduler_type='cosine', warmup_steps=10)
    assert f[5] == pytest.approx(0.5)
    assert f[10] == pytest.approx(1.0)
    assert f[55] == pytest.approx(0.5)


def test_run_writes_a_model_card(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['max_steps'] = 2
    trainer = build_trainer(parse(train_config))
    trainer.train()
    trainer.create_model_card()

    card = (Path(train_config['output_dir']) / 'README.md').read_text()
    assert 'lr_scheduler_warmup_steps: 4' in card


def test_weight_decay_skips_biases_and_layer_norm_weights(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['weight_decay'] = 0.01
    trainer = build_trainer(parse(train_config))
    optimizer = trainer.create_optimizer()
    decay, no_decay = optimizer.param_groups[0], optimizer.param_groups[1]
    assert decay['weight_decay'] == 0.01 and no_decay['weight_decay'] == 0.0

    assert trainer.model is not None
    vectors = {id(p) for p in trainer.model.parameters() if p.dim() == 1}  # biases and LayerNorm parameters
    assert {id(p) for p in no_decay['params']} == vectors


def test_unknown_config_keys_are_rejected(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['training'] = {'max_steps': 10}  # the nested layout of earlier versions
    with pytest.raises(ArgumentsError, match='training: unknown argument'):
        parse(train_config)


def test_unknown_flags_are_rejected(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(SystemExit):
        parse(train_config, '--training.max_steps=10')


def test_flags_override_the_config_file(train_config: dict[str, Any], parse: Parse) -> None:
    arguments = parse(train_config, '--max_steps', '7', '--per_device_train_batch_size', '8')
    assert (arguments.training_args.max_steps, arguments.training_args.per_device_train_batch_size) == (7, 8)
    assert arguments.training_args.learning_rate == train_config['learning_rate']


def test_misspelled_model_config_keys_are_rejected(train_config: dict[str, Any], parse: Parse, tmp_path: Path) -> None:
    (tmp_path / 'model.json').write_text('{"model_type": "static_lm", "input_embeding": "static"}')
    train_config['config_name'] = str(tmp_path / 'model.json')
    with pytest.raises(ValueError, match=r"lacks: \['input_embeding'\]"):
        build_trainer(parse(train_config))


READ_INPUTS = {'static', 'static_small', 'static_unit'}
READ_OUTPUTS = {'static', 'static_small'}
"""The modes that read the static table, so that the model saves it."""


@pytest.mark.parametrize(
    ('input_embedding', 'output_embedding'),
    [('learned', 'learned'), ('static', 'learned'), ('static', 'static'), ('static_init', 'static')],
)
def test_language_model_trains_and_reloads_with_its_table_unchanged(
    train_config: dict[str, Any], parse: Parse, input_embedding: str, output_embedding: str
) -> None:
    train_config['model_type'] = 'static_lm'
    train_config['config_overrides'] = f'input_embedding={input_embedding},output_embedding={output_embedding}'
    train_config['text_config_overrides'] = small_gpt2_overrides(n_embd=32, n_positions=8)
    # Fixed random rows of width 8 behind a projection learn the pattern more slowly than a learned table.
    train_config['max_steps'] = 100
    trainer = build_trainer(parse(train_config))
    assert isinstance(trainer.model, StaticLMForCausalLM)
    # The loss is a mean over the batch, so the Trainer must keep dividing it by the gradient accumulation steps.
    assert not trainer.model_accepts_loss_kwargs
    tables = {name: t.detach().clone() for name, t in trainer.model.named_buffers() if name.endswith('static_table')}

    trainer.train()
    trainer.save_model(str(Path(train_config['output_dir']) / 'final'))

    losses = _losses(trainer)
    assert losses[-1] < losses[0] - 0.5
    loaded = AutoModelForCausalLM.from_pretrained(Path(train_config['output_dir']) / 'final')
    assert isinstance(loaded, StaticLMForCausalLM) and loaded.config.input_embedding == input_embedding
    assert loaded.config.output_embedding == output_embedding
    loaded_tables = {name: t for name, t in loaded.named_buffers() if name.endswith('static_table')}
    assert (
        loaded_tables.keys()
        == tables.keys()
        == ({'model.static_table'} if input_embedding in READ_INPUTS or output_embedding in READ_OUTPUTS else set())
    )
    assert all(torch.equal(p, tables[name]) for name, p in loaded_tables.items())
    # A local directory is recorded by the digest of its file, not by its path.
    assert (loaded.config.static_model_id, loaded.config.static_model_revision) == (None, None)
    assert loaded.config.static_model_sha256 == _sha256(Path(train_config['static_model_name_or_path']))
    tokenizer = AutoTokenizer.from_pretrained(Path(train_config['output_dir']) / 'final')
    assert tokenizer.convert_tokens_to_ids(['[PAD]', '[CLS]', '[SEP]']) == [0, 2, 3]


def test_static_model_revision_pins_the_hub_download_and_is_saved_with_the_model(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    local = train_config['static_model_name_or_path']
    load_tokenizer = AutoTokenizer.from_pretrained
    downloads: list[tuple[str, ...]] = []

    def hub_download(
        repo_id: str, filename: str, revision: str | None = None, dry_run: bool = False, **kw: Any
    ) -> Any:
        snapshot = tmp_path / 'cache' / 'snapshots' / COMMIT
        if dry_run:  # what the cache holds after the download
            return SimpleNamespace(commit_hash=COMMIT, local_path=str(snapshot / filename))
        downloads.append((repo_id, filename, str(revision)))
        snapshot.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(local) / filename, snapshot / filename)
        return str(snapshot / filename)

    def hub_tokenizer(name: str, revision: str | None = None) -> Any:
        downloads.append((name, 'tokenizer', str(revision)))
        return load_tokenizer(local)

    monkeypatch.setattr('staticlms.static_table.hf_hub_download', hub_download)
    monkeypatch.setattr('staticlms.cli.train.AutoTokenizer.from_pretrained', hub_tokenizer)
    del train_config['config_overrides']
    train_config.update(
        model_type='static_lm',
        static_model_name_or_path='org/static-model',
        static_model_revision='v1',
        text_config_overrides=small_gpt2_overrides(n_embd=32, n_positions=8),
        max_steps=1,
    )

    final_dir = train(parse(train_config))

    # The tokenizer saved with the model is read at the commit the table was read at.
    assert downloads == [('org/static-model', 'model.safetensors', 'v1'), ('org/static-model', 'tokenizer', COMMIT)]
    config = AutoConfig.from_pretrained(final_dir)
    # The record holds the commit that v1 resolved to, which pins the table even if the tag moves.
    assert (config.static_model_id, config.static_model_revision) == ('org/static-model', COMMIT)


def test_static_model_revision_is_refused_for_a_local_directory(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['static_model_revision'] = 'v1'
    with pytest.raises(ValueError, match="is a local directory, so revision='v1' cannot apply to it"):
        build_trainer(parse(train_config))


COMMIT = 'b' * 40


def _sha256(model2vec_dir: Path) -> str:
    return hashlib.sha256((model2vec_dir / 'model.safetensors').read_bytes()).hexdigest()


def _write_static_model(path: Path, width: int, vocab: list[str]) -> str:
    """A local model2vec model: a `(len(vocab), width)` table and a BERT tokenizer over `vocab`."""
    path.mkdir()
    rows = np.random.default_rng(1).standard_normal((len(vocab), width)).astype(np.float32)
    save_file({'embeddings': rows}, path / 'model.safetensors')
    BertTokenizer(vocab={token: i for i, token in enumerate(vocab)}).save_pretrained(path)
    return str(path)


def _vocabulary(model_dir: str) -> list[str]:
    vocab = AutoTokenizer.from_pretrained(model_dir).get_vocab()
    return sorted(vocab, key=vocab.__getitem__)


@pytest.mark.parametrize(
    'config_overrides',
    [
        'output_embedding=static',
        'output_embedding=static_small,output_small_size=4',
        'output_embedding=static_init',
    ],
)
def test_language_model_trains_and_reloads_with_a_separate_output_table(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, caplog: pytest.LogCaptureFixture, config_overrides: str
) -> None:
    output_model = _write_static_model(
        tmp_path / 'output_model', 4, _vocabulary(train_config['static_model_name_or_path'])
    )
    train_config.update(
        model_type='static_lm',
        config_overrides=f'input_embedding=static_small,{config_overrides}',
        text_config_overrides=small_gpt2_overrides(n_embd=32, n_positions=8),
        output_static_model_name_or_path=output_model,
        max_steps=100,
    )
    with caplog.at_level(logging.INFO, logger='staticlms'):
        trainer = build_trainer(parse(train_config))
    model = trainer.model
    assert isinstance(model, StaticLMForCausalLM)
    expected = load_static_table(output_model)
    # static_init starts its trained rows from the table and does not hold it.
    tables = {name: t for name, t in model.named_buffers() if name.endswith('static_table')}
    initial = tables['output_static_table'] if model.lm_head.rows_table is None else model.lm_head.rows_table
    assert torch.equal(initial, expected) and tables['model.static_table'].shape == (40, 8)
    assert any(f'output layer: {model.output_cost()}' in message for message in caplog.messages)

    trainer.train()
    final_dir = Path(train_config['output_dir']) / 'final'
    trainer.save_model(str(final_dir))

    losses = _losses(trainer)
    assert losses[-1] < losses[0] - 0.5
    loaded = AutoModelForCausalLM.from_pretrained(final_dir)
    assert isinstance(loaded, StaticLMForCausalLM)
    if loaded.lm_head.rows_table is None:
        output_table = dict(loaded.named_buffers())['output_static_table']
        assert torch.equal(output_table, expected) and not output_table.requires_grad
    else:
        assert loaded.output_static_table is None
    config = loaded.config
    assert (config.output_embedding_size, config.output_static_model_id) == (4, None)
    assert config.output_static_model_sha256 == _sha256(Path(output_model))


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        ('rows', 'has 39 rows, but .* has 40; the two tables must share one vocabulary'),
        ('ids', r"give 2 tokens different ids, for example \['w0', 'w1'\]"),
    ],
)
def test_separate_output_table_must_share_the_vocabulary(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, change: str, message: str
) -> None:
    vocab = _vocabulary(train_config['static_model_name_or_path'])
    if change == 'rows':
        vocab = vocab[:-1]
    else:
        vocab[5], vocab[6] = vocab[6], vocab[5]
    train_config.update(
        model_type='static_lm',
        config_overrides='output_embedding=static',
        text_config_overrides=small_gpt2_overrides(n_embd=32, n_positions=8),
        output_static_model_name_or_path=_write_static_model(tmp_path / 'output_model', 4, vocab),
    )
    with pytest.raises(ValueError, match=message):
        build_trainer(parse(train_config))


@pytest.mark.parametrize(
    ('model_config', 'given', 'message'),
    [
        ({'output_embedding': 'static', 'output_embedding_size': 6}, True, 'has width 4, but the model config states'),
        (
            {'output_embedding': 'static', 'output_embedding_size': 4},
            False,
            'a separate output table, but output_model_name_or_path is not given',
        ),
        ({'output_embedding': 'small_only', 'output_small_size': 4}, True, 'reads no static rows'),
        (None, True, "needs a static_lm model, got model_type='gpt2'"),
    ],
)
def test_separate_output_table_settings_are_checked(
    train_config: dict[str, Any],
    parse: Parse,
    tmp_path: Path,
    model_config: dict[str, Any] | None,
    given: bool,
    message: str,
) -> None:
    if model_config is None:
        del train_config['config_overrides'], train_config['text_config_overrides']
        train_config['model_type'] = 'gpt2'
    else:
        del train_config['model_type'], train_config['config_overrides']
        train_config['config_name'] = _write_lm_config(tmp_path / 'model.json')
        config = json.loads((tmp_path / 'model.json').read_text()) | model_config
        (tmp_path / 'model.json').write_text(json.dumps(config))
    if given:
        train_config['output_static_model_name_or_path'] = _write_static_model(
            tmp_path / 'output_model', 4, _vocabulary(train_config['static_model_name_or_path'])
        )
    with pytest.raises((ValueError, StrictDataclassClassValidationError), match=message):
        build_trainer(parse(train_config))


BERT = {
    'model_type': 'bert',
    'hidden_size': 32,
    'num_hidden_layers': 1,
    'num_attention_heads': 2,
    'intermediate_size': 64,
    'max_position_embeddings': 8,
    'vocab_size': 1,
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
}


@pytest.mark.parametrize(
    ('model_class', 'fields', 'output_table', 'random_seed'),
    [
        (StaticLMForCausalLM, {'input_embedding': 'static_small'}, False, None),
        (StaticLMForCausalLM, {'input_embedding': 'learned'}, False, 3),
        (StaticLMForCausalLM, {'input_embedding': 'static_init', 'output_embedding': 'static_init'}, True, None),
        (StaticLMForCausalLM, {'output_embedding': 'static', 'output_static_unit': True}, True, None),
        (StaticLMForMaskedLM, {'input_embedding': 'static', 'text_config': BERT}, False, None),
    ],
)
def test_from_model2vec_keywords_build_what_a_staticlms_train_config_file_builds(
    train_config: dict[str, Any],
    parse: Parse,
    tmp_path: Path,
    model_class: type[StaticLMForCausalLM | StaticLMForMaskedLM],
    fields: dict[str, Any],
    output_table: bool,
    random_seed: int | None,
) -> None:
    static_model = train_config['static_model_name_or_path']
    output_model = None
    if output_table:
        output_model = _write_static_model(tmp_path / 'output_model', 4, _vocabulary(static_model))
        train_config['output_static_model_name_or_path'] = output_model
    text_config = SMALL_GPT2 | {'n_embd': 32, 'n_positions': 8}
    del train_config['model_type'], train_config['config_overrides'], train_config['text_config_overrides']
    train_config['config_name'] = str(tmp_path / 'model.json')
    (tmp_path / 'model.json').write_text(json.dumps({'model_type': 'static_lm', 'text_config': text_config} | fields))
    train_config['static_table_random_seed'] = random_seed
    arguments = parse(train_config)
    torch.manual_seed(0)
    built = build_model(arguments.model_args, model_class is StaticLMForMaskedLM)

    torch.manual_seed(0)
    model = model_class.from_model2vec(
        static_model,
        output_model_name_or_path=output_model,
        random_seed=random_seed,
        **({'text_config': text_config} | fields),
    )

    assert type(model) is type(built)
    # AutoConfig.from_pretrained records the file it read the config from.
    assert model.config.to_dict() == built.config.to_dict() | {'_name_or_path': ''}
    state, built_state = model.state_dict(), built.state_dict()
    assert state.keys() == built_state.keys()
    assert all(torch.equal(state[key], built_state[key]) for key in state)


def test_tokenizer_must_have_a_token_per_row_of_the_static_table(train_config: dict[str, Any], parse: Parse) -> None:
    static_model = Path(train_config['static_model_name_or_path'])
    save_file({'embeddings': np.zeros((39, 8), dtype=np.float32)}, static_model / 'model.safetensors')
    with pytest.raises(ValueError, match='has 40 tokens, but its static table has 39 rows'):
        build_trainer(parse(train_config))


def test_output_table_revision_needs_an_output_table(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['output_static_model_revision'] = 'v1'
    with pytest.raises(ValueError, match='output_static_model_revision needs output_static_model_name_or_path'):
        build_trainer(parse(train_config))


def _recorded_blocks(trainer: Any) -> list[tuple[int, ...]]:
    """Run `trainer.train()` and return every block its data loader handed to the model, in order."""
    seen: list[tuple[int, ...]] = []
    collate = trainer.data_collator

    def record(features: list[dict[str, Any]]) -> dict[str, Any]:
        batch = collate(features)
        seen.extend(tuple(row) for row in batch['input_ids'].tolist())
        return batch

    trainer.data_collator = record
    trainer.train()
    return seen


def test_one_epoch_reads_every_block_once_in_a_shuffled_order(train_config: dict[str, Any], parse: Parse) -> None:
    del train_config['max_steps']
    train_config['num_train_epochs'] = 1
    trainer = build_trainer(parse(train_config))
    assert isinstance(trainer.train_dataset, Dataset)
    blocks = [tuple(block['input_ids']) for block in trainer.train_dataset]

    seen = _recorded_blocks(trainer)

    assert len(blocks) == 999 and trainer.state.global_step == 63  # 999 blocks of 8 in batches of 16
    assert sorted(seen) == sorted(blocks) and seen != blocks


def test_max_train_samples_and_block_size_cut_the_training_data(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(max_train_samples=5, block_size=4)
    trainer = build_trainer(parse(train_config))
    assert isinstance(trainer.train_dataset, Dataset)
    assert [block['input_ids'] for block in trainer.train_dataset] == [
        [2, 5, 6, 7],
        [8, 9, 10, 11],
        [12, 13, 14, 15],
        [16, 17, 18, 19],
        [20, 21, 22, 23],
    ]


def test_training_from_a_dataset_directory_with_streaming(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    # A directory of train/validation files is a dataset_name to datasets.load_dataset.
    (tmp_path / 'data').mkdir()
    (tmp_path / 'train.txt').rename(tmp_path / 'data' / 'train.txt')
    (tmp_path / 'valid.txt').rename(tmp_path / 'data' / 'validation.txt')
    del train_config['train_file'], train_config['validation_file']
    train_config.update(dataset_name=str(tmp_path / 'data'), streaming=True, eval_strategy='steps', eval_steps=20)
    trainer = build_trainer(parse(train_config))
    trainer.train()

    assert trainer.state.num_input_tokens_seen == 40 * 16 * 8
    assert [entry['step'] for entry in trainer.state.log_history if 'eval_loss' in entry] == [20, 40]


@pytest.mark.parametrize(
    ('key', 'value', 'error'),
    [
        ('train_windows', 'epoch', 'train_windows: unknown argument'),
        (
            'train_file',
            'data/train.bin',
            r"train\.bin must end in one of \['csv', 'json', 'jsonl', 'parquet', 'txt'\]",
        ),
        ('validation_file', 'data/valid.bin', r'valid\.bin must end in one of'),
        ('dataset_name', 'Salesforce/wikitext', 'set dataset_name or data files, not both'),
    ],
)
def test_the_old_data_settings_are_rejected(
    train_config: dict[str, Any], parse: Parse, key: str, value: str, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        parse(train_config | {key: value})


def test_training_data_is_required(train_config: dict[str, Any], parse: Parse) -> None:
    del train_config['train_file'], train_config['validation_file']
    with pytest.raises(ValueError, match='set dataset_name, train_file, train_blocks or train_sources'):
        parse(train_config)


def test_staticlms_train_waits_for_every_process_and_ends_the_process_group(
    train_config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A process that left with its group open could abort while exiting (staticlms.cli.train.end_distributed).
    import staticlms.cli.train as module
    from tests.config_files import write_config

    calls: list[str] = []
    destroy = torch.distributed.destroy_process_group

    def destroying() -> None:
        calls.append('destroy')
        destroy()

    monkeypatch.setattr(module, 'train', lambda arguments: calls.append('train'))
    monkeypatch.setattr(torch.distributed, 'barrier', lambda: calls.append('barrier'))
    monkeypatch.setattr(torch.distributed, 'destroy_process_group', destroying)
    torch.distributed.init_process_group('gloo', init_method=f'file://{tmp_path / "group"}', rank=0, world_size=1)
    try:
        main(['train', str(write_config(tmp_path / 'train.yaml', train_config))])
    finally:
        left_open = torch.distributed.is_initialized()
        if left_open:
            destroy()
    assert not left_open
    assert calls == ['train', 'barrier', 'destroy']


def test_train_with_the_tokenizer_of_a_smaller_vocabulary_cuts_the_table(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    large = tmp_path / 'large_static_model'
    large.mkdir()
    rows = np.random.default_rng(1).standard_normal((V + 6, 8)).astype(np.float32)
    save_file({'embeddings': rows}, large / 'model.safetensors')
    save_tokenizer(large, V + 6)
    train_config |= {
        'static_model_name_or_path': str(large),
        'tokenizer_name_or_path': train_config['static_model_name_or_path'],
        'config_overrides': 'input_embedding=static',
    }

    saved = train(parse(train_config))

    model = StaticLMForCausalLM.from_pretrained(saved)
    assert (model.config.vocab_size, model.config.static_table_rows) == (V, V + 6)
    assert len(AutoTokenizer.from_pretrained(saved)) == V
    assert f'{V} rows of width 8 (the first of its {V + 6}' in (saved / 'README.md').read_text()


def test_train_refuses_a_tokenizer_revision_without_a_tokenizer(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ArgumentsError, match='tokenizer_revision needs tokenizer_name_or_path'):
        parse(train_config | {'tokenizer_revision': 'main'})


@pytest.mark.parametrize('name', ['output_static_model_name_or_path', 'tokenizer_name_or_path'])
def test_a_table_or_tokenizer_of_its_own_needs_a_static_lm_model(
    train_config: dict[str, Any], parse: Parse, name: str
) -> None:
    del train_config['config_overrides'], train_config['text_config_overrides']
    train_config.update(model_type='gpt2', **{name: train_config['static_model_name_or_path']})
    with pytest.raises(ValueError, match=f"{name} needs a static_lm model, got model_type='gpt2'"):
        build_model(parse(train_config).model_args, mlm=False)


def test_record_text_boundary_tokens_sets_eos_and_start_for_causal_models_only(tmp_path: Path) -> None:
    from staticlms import StaticLMConfig
    from staticlms.cli.train import TrainingInputs, record_text_boundary_tokens
    from staticlms.data_collator import causal_lm_collator

    save_tokenizer(tmp_path, V)
    tokenizer = AutoTokenizer.from_pretrained(tmp_path)
    ds = Dataset.from_dict({'input_ids': [[1, 2]]})
    inputs = TrainingInputs(tokenizer, causal_lm_collator, ds, None, end_token=3, start_token=2)

    causal = StaticLMForCausalLM(StaticLMConfig(vocab_size=V, embedding_size=8, text_config=SMALL_GPT2))
    record_text_boundary_tokens(causal, inputs)
    assert causal.generation_config.eos_token_id == 3
    assert causal.config.text_start_token_id == 2

    bert = {
        'model_type': 'bert',
        'hidden_size': 16,
        'num_hidden_layers': 1,
        'num_attention_heads': 2,
        'intermediate_size': 32,
        'vocab_size': 1,
        'hidden_dropout_prob': 0.0,
        'attention_probs_dropout_prob': 0.0,
    }
    masked = StaticLMForMaskedLM(StaticLMConfig(vocab_size=V, embedding_size=8, text_config=bert))
    record_text_boundary_tokens(masked, inputs)
    assert not hasattr(masked.config, 'text_start_token_id')
