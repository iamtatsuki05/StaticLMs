import json
import logging
import math
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from datasets import Dataset
from huggingface_hub.errors import StrictDataclassClassValidationError
from safetensors.numpy import save_file
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer, BertTokenizer

from staticlm import StaticLMForCausalLM
from staticlm.experimental import ReScanDecoder, SpanLM
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG
from staticlm.models.static_table import TableSource, load_static_table
from staticlm.train.arguments import parse_arguments
from staticlm.train.run import build_trainer, main, train
from tests.staticlm.train.conftest import Parse


def test_train_saves_a_loadable_model(train_config: dict[str, Any], parse: Parse) -> None:
    final_dir = train(parse(train_config))

    model = ReScanDecoder.from_pretrained(final_dir)
    assert final_dir == Path(train_config['output_dir']) / 'final'
    assert model.config.vocab_size == 40 and model.config.conditioning == 'residual'


def test_main_trains_from_a_config_file_and_flags(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parse(train_config)  # writes tmp_path / 'train.yaml'
    output_dir = tmp_path / 'from_flags'
    monkeypatch.setattr('sys.argv', ['staticlm-train', str(tmp_path / 'train.yaml'), '--output_dir', str(output_dir)])
    main()
    assert (output_dir / 'final' / 'model.safetensors').exists()


def _write_lm_config(path: Path, **text_config: Any) -> str:
    text_config = DEFAULT_TEXT_CONFIG | {'n_embd': 32, 'n_positions': 8} | text_config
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
    train_config['text_config_overrides'] = 'n_layer=2'
    with pytest.raises(ValueError, match="text_config_overrides needs a static_lm model, got model_type='rescan'"):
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
        custom_lr_scheduler=None,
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


def test_wsd_schedule_can_still_decay_with_a_cosine(train_config: dict[str, Any], parse: Parse) -> None:
    f = _wsd_factors(train_config, parse, 'cosine')
    assert f[10:61] == pytest.approx([1.0] * 51)
    assert [f[70], f[80], f[90], f[100]] == pytest.approx(
        [0.5 + 0.5 * math.cos(math.pi * q) for q in (0.25, 0.5, 0.75, 1)]
    )
    assert all(a > b for a, b in pairwise(f[60:]))


def test_cosine_schedule_is_selected_by_name(train_config: dict[str, Any], parse: Parse) -> None:
    f = _lr_factors(train_config, parse, custom_lr_scheduler=None, lr_scheduler_type='cosine', warmup_steps=10)
    assert f[5] == pytest.approx(0.5)
    assert f[10] == pytest.approx(1.0)
    assert f[55] == pytest.approx(0.5)


def test_prelim_cosine_matches_the_prelim_formula(train_config: dict[str, Any], parse: Parse) -> None:
    f = _lr_factors(train_config, parse, custom_lr_scheduler='prelim_cosine', warmup_steps=10)
    for step in (0, 4, 9, 10, 50, 99):
        expected = min(1.0, (step + 1) / 10) * 0.5 * (1 + math.cos(math.pi * step / 100))
        assert f[step] == pytest.approx(expected)


def test_prelim_cosine_run_writes_a_model_card(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['max_steps'] = 2
    trainer = build_trainer(parse(train_config))
    trainer.train()
    trainer.create_model_card()

    card = (Path(train_config['output_dir']) / 'README.md').read_text()
    assert 'lr_scheduler_warmup_steps: 4' in card


@pytest.mark.parametrize(
    'conflict',
    [
        {'custom_lr_scheduler': 'no_such_schedule'},
        {'lr_scheduler_type': 'cosine'},
        {'lr_scheduler_kwargs': {'num_decay_steps': 30}},
    ],
    ids=['unknown name', 'with lr_scheduler_type', 'with lr_scheduler_kwargs'],
)
def test_custom_scheduler_rejects_conflicting_settings(
    train_config: dict[str, Any], parse: Parse, conflict: dict[str, Any]
) -> None:
    train_config.update(conflict)
    with pytest.raises(ValueError):
        parse(train_config)


@pytest.mark.parametrize('decay_all', [True, False])
def test_weight_decay_groups(train_config: dict[str, Any], parse: Parse, decay_all: bool) -> None:
    train_config.update(decay_all_parameters=decay_all, weight_decay=0.01)
    trainer = build_trainer(parse(train_config))
    optimizer = trainer.create_optimizer()
    decay, no_decay = optimizer.param_groups[0], optimizer.param_groups[1]
    assert decay['weight_decay'] == 0.01 and no_decay['weight_decay'] == 0.0

    assert trainer.model is not None
    vectors = {id(p) for p in trainer.model.parameters() if p.dim() == 1}  # biases and LayerNorm parameters
    skipped = {id(p) for p in no_decay['params']}
    assert skipped == (set() if decay_all else vectors)


def test_unknown_config_keys_are_rejected(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['training'] = {'max_steps': 10}  # the nested layout of earlier versions
    with pytest.raises(ValueError, match=r"not used by the HfArgumentParser: \['training'\]"):
        parse(train_config)


def test_unknown_flags_are_rejected(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(SystemExit):
        parse(train_config, '--training.max_steps=10')


def test_flags_override_the_config_file(train_config: dict[str, Any], parse: Parse) -> None:
    arguments = parse(train_config, '--max_steps', '7', '--per_device_train_batch_size', '8')
    assert (arguments.training_args.max_steps, arguments.training_args.per_device_train_batch_size) == (7, 8)
    assert arguments.given['max_steps'] == 7 and arguments.given['per_device_train_batch_size'] == 8
    assert arguments.given['learning_rate'] == train_config['learning_rate']


def test_invalid_model_config_values_are_rejected(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['config_overrides'] += ',conditioning=mean'
    with pytest.raises(StrictDataclassClassValidationError, match="'mean' is not a valid Conditioning"):
        build_trainer(parse(train_config))


def test_misspelled_model_config_keys_are_rejected(train_config: dict[str, Any], parse: Parse, tmp_path: Path) -> None:
    (tmp_path / 'model.json').write_text('{"model_type": "rescan", "num_hidden_layer": 3}')
    train_config['config_name'] = str(tmp_path / 'model.json')
    with pytest.raises(ValueError, match=r"lacks: \['num_hidden_layer'\]"):
        build_trainer(parse(train_config))


def test_records_accept_enum_valued_flags(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['max_steps'] = 1
    records = train(parse(train_config, '--debug', 'underflow_overflow')).parent / '_staticlm'
    assert parse_arguments([str(records / 'config.yaml')]).training_args.debug == ['underflow_overflow']


@pytest.mark.parametrize(
    ('input_embedding', 'output_embedding'),
    [('learned', 'learned'), ('static', 'learned'), ('static', 'static'), ('static_init', 'static')],
)
def test_language_model_trains_and_reloads_with_its_table_unchanged(
    train_config: dict[str, Any], parse: Parse, input_embedding: str, output_embedding: str
) -> None:
    train_config['model_type'] = 'static_lm'
    train_config['config_overrides'] = f'input_embedding={input_embedding},output_embedding={output_embedding}'
    train_config['text_config_overrides'] = 'n_embd=32,n_layer=1,n_positions=8'
    # Fixed random rows of width 8 behind a projection learn the pattern more slowly than a learned table.
    train_config['max_steps'] = 100
    trainer = build_trainer(parse(train_config))
    assert isinstance(trainer.model, StaticLMForCausalLM)
    # The loss is a mean over the batch, so the Trainer must keep dividing it by the gradient accumulation steps.
    assert not trainer.model_accepts_loss_kwargs
    table = trainer.model.static_table.detach().clone()

    trainer.train()
    trainer.save_model(str(Path(train_config['output_dir']) / 'final'))

    losses = _losses(trainer)
    assert losses[-1] < losses[0] - 0.5
    loaded = AutoModelForCausalLM.from_pretrained(Path(train_config['output_dir']) / 'final')
    assert isinstance(loaded, StaticLMForCausalLM) and loaded.config.input_embedding == input_embedding
    assert loaded.config.output_embedding == output_embedding
    assert torch.equal(loaded.static_table, table)
    assert loaded.config.static_model_name_or_path == train_config['static_model_name_or_path']
    tokenizer = AutoTokenizer.from_pretrained(Path(train_config['output_dir']) / 'final')
    assert tokenizer.convert_tokens_to_ids(['[PAD]', '[CLS]', '[SEP]']) == [0, 2, 3]


def test_static_model_revision_pins_the_hub_download_and_is_saved_with_the_model(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = train_config['static_model_name_or_path']
    load_tokenizer = AutoTokenizer.from_pretrained
    downloads: list[tuple[str, ...]] = []

    def hub_download(repo_id: str, filename: str, revision: str | None = None) -> str:
        downloads.append((repo_id, filename, str(revision)))
        return str(Path(local) / filename)

    def hub_tokenizer(name: str, revision: str | None = None) -> Any:
        downloads.append((name, 'tokenizer', str(revision)))
        return load_tokenizer(local)

    monkeypatch.setattr('staticlm.models.static_table.hf_hub_download', hub_download)
    monkeypatch.setattr('staticlm.train.run.AutoTokenizer.from_pretrained', hub_tokenizer)
    del train_config['config_overrides']
    train_config.update(
        model_type='static_lm',
        static_model_name_or_path='org/static-model',
        static_model_revision='v1',
        text_config_overrides='n_embd=32,n_positions=8',
        max_steps=1,
    )

    final_dir = train(parse(train_config))

    assert downloads == [
        ('org/static-model', 'model.safetensors', 'v1'),
        ('org/static-model', 'tokenizer', 'v1'),
    ]
    config = AutoConfig.from_pretrained(final_dir)
    assert (config.static_model_name_or_path, config.static_model_revision) == ('org/static-model', 'v1')


def test_static_model_revision_is_refused_for_a_local_directory(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['static_model_revision'] = 'v1'
    with pytest.raises(ValueError, match="is a local directory, so revision='v1' cannot apply to it"):
        build_trainer(parse(train_config))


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
        text_config_overrides='n_embd=32,n_layer=1,n_positions=8',
        output_static_model_name_or_path=output_model,
        max_steps=100,
    )
    with caplog.at_level(logging.INFO, logger='staticlm'):
        trainer = build_trainer(parse(train_config))
    model = trainer.model
    assert isinstance(model, StaticLMForCausalLM)
    expected = load_static_table(TableSource.MODEL2VEC, output_model)
    assert torch.equal(model.output_static_table, expected) and model.static_table.shape == (40, 8)
    assert any(f'output layer: {model.output_cost()}' in message for message in caplog.messages)

    trainer.train()
    final_dir = Path(train_config['output_dir']) / 'final'
    trainer.save_model(str(final_dir))

    losses = _losses(trainer)
    assert losses[-1] < losses[0] - 0.5
    loaded = AutoModelForCausalLM.from_pretrained(final_dir)
    assert isinstance(loaded, StaticLMForCausalLM)
    assert torch.equal(loaded.output_static_table, expected) and not loaded.output_static_table.requires_grad
    config = loaded.config
    assert (config.output_embedding_size, config.output_static_model_name_or_path) == (4, output_model)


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
        text_config_overrides='n_embd=32,n_positions=8',
        output_static_model_name_or_path=_write_static_model(tmp_path / 'output_model', 4, vocab),
    )
    with pytest.raises(ValueError, match=message):
        build_trainer(parse(train_config))


@pytest.mark.parametrize(
    ('model_config', 'given', 'message'),
    [
        ({'output_embedding': 'static', 'output_embedding_size': 6}, True, 'has width 4, but the model config states'),
        ({'output_embedding': 'static', 'output_embedding_size': 4}, False, 'output_static_model_name_or_path is not'),
        ({'output_embedding': 'small_only', 'output_small_size': 4}, True, 'reads no static rows'),
        (None, True, "needs a static_lm model, got model_type='rescan'"),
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
    if model_config is not None:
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


def test_tokenizer_must_have_a_token_per_row_of_the_static_table(train_config: dict[str, Any], parse: Parse) -> None:
    static_model = Path(train_config['static_model_name_or_path'])
    save_file({'embeddings': np.zeros((39, 8), dtype=np.float32)}, static_model / 'model.safetensors')
    with pytest.raises(ValueError, match='has 40 tokens, but its static table has 39 rows'):
        build_trainer(parse(train_config))


def test_output_table_revision_needs_an_output_table(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['output_static_model_revision'] = 'v1'
    with pytest.raises(ValueError, match='output_static_model_revision needs output_static_model_name_or_path'):
        build_trainer(parse(train_config))


SPAN_MODEL = 'hidden_size=32,planner_layers=1,max_position_embeddings=8,span_length=4'


@pytest.mark.parametrize(
    'extra', ['', ',planner_only=true', ',plan=oracle,plan_noise=0.3', ',plan=flow,plan_noise=0.3']
)
def test_span_model_trains_evaluates_and_reloads(train_config: dict[str, Any], parse: Parse, extra: str) -> None:
    train_config.update(
        model_type='span_lm', config_overrides=SPAN_MODEL + extra, max_steps=100, eval_strategy='steps', eval_steps=50
    )
    trainer = build_trainer(parse(train_config))
    trainer.train()
    final_dir = Path(train_config['output_dir']) / 'final'
    trainer.save_model(str(final_dir))

    losses = _losses(trainer)
    assert losses[-1] < losses[0] - 0.5
    assert [entry['step'] for entry in trainer.state.log_history if 'eval_loss' in entry] == [50, 100]
    loaded = AutoModel.from_pretrained(final_dir)
    assert isinstance(loaded, SpanLM) and loaded.config.planner_only == ('planner_only' in extra)


def test_span_option_combinations_are_checked_with_the_config(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(
        model_type='span_lm', config_overrides='max_position_embeddings=8,span_length=4,plan_noise=0.3'
    )
    with pytest.raises(StrictDataclassClassValidationError, match='plan_noise applies to plan=oracle or flow only'):
        build_trainer(parse(train_config))


def test_span_model_blocks_must_hold_whole_spans(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(model_type='span_lm', config_overrides=SPAN_MODEL, block_size=6)
    with pytest.raises(ValueError, match=r'block_size 6 must be a multiple of the span_length of the model \(4\)'):
        build_trainer(parse(train_config))


def test_flow_standardization_is_fitted_on_training_blocks(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(model_type='span_lm', config_overrides='max_position_embeddings=8,span_length=4,plan=flow')
    trainer = build_trainer(parse(train_config))
    model = trainer.model
    assert isinstance(model, SpanLM)
    # The training text repeats one line, so every block's spans have the same few vectors: not the zero/one default.
    assert not torch.equal(model.flow.code_mean, torch.zeros_like(model.flow.code_mean))
    assert not torch.equal(model.flow.code_std, torch.ones_like(model.flow.code_std))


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
        ('train_windows', 'epoch', r"not used by the HfArgumentParser: \['train_windows'\]"),
        ('train_file', 'data/train.bin', r"train\.bin must end in one of \['csv', 'json', 'parquet', 'txt'\]"),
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
    with pytest.raises(ValueError, match='set dataset_name or train_file'):
        parse(train_config)
