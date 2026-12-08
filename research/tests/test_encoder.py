"""P2's encoder pieces: the grid, the fixed-mask evaluation of a masked language model and the cheap probes."""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, DataCollatorForLanguageModeling

from staticlms import StaticLMForMaskedLM
from staticlms_research import encoder_grid, probes
from staticlms_research.encoder_grid import BODIES, SIZES, canary_grid, lr_centre, pp1_grid, pp2_grid, trainable
from staticlms_research.evaluate import evaluate, masked_lm_metrics
from staticlms_research.evaluate import parse_arguments as parse_eval_arguments
from staticlms_research.sweep import expand
from staticlms_research.train import build_trainer, train
from staticlms_research.train import parse_arguments as parse_train_arguments
from staticlms_research.training_args import ResearchTrainingArguments
from tests.cli.conftest import Parse

ROOT = Path(__file__).resolve().parents[2]


def _flag(flags: str, name: str) -> list[str]:
    words = flags.split()  # as the runner splits them: bash word splitting, quotes kept
    return [words[i + 1] for i, word in enumerate(words) if word == name]


@pytest.mark.parametrize('family', ['static', 'twin'])
@pytest.mark.parametrize('size', [SIZES[0], SIZES[2]], ids=lambda size: size.name)
def test_the_trainable_count_is_the_built_masked_lms(size: Any, family: str) -> None:
    config = AutoConfig.from_pretrained(ROOT / 'research/config/model/mlm_eurobert.json')
    config.get_text_config().update_from_string(BODIES['eurobert'].overrides(size))
    config.input_embedding = encoder_grid.FAMILIES[family]
    model = StaticLMForMaskedLM(config, torch.zeros(config.vocab_size, config.embedding_size))

    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == trainable(size, family)
    assert sum(p.numel() for p in model.model.text_model.parameters()) == size.body('llama')


def test_the_counts_and_centre_are_the_designs() -> None:
    s2, s7 = SIZES[2], SIZES[7]
    # Design 2.1 (measured) and 4.2 (estimated, in millions).
    assert (trainable(s2, 'static'), trainable(s2, 'twin')) == (12_776_024, 18_363_224)
    assert (round(trainable(s7, 'static') / 1e6, 2), round(trainable(s7, 'twin') / 1e6, 2)) == (110.39, 130.93)
    assert lr_centre(s2) == pytest.approx(3e-3 * (12_776_024 / 12.85e6) ** -0.36)


def test_pp2_has_four_rates_for_three_bodies_and_the_twin() -> None:
    runs = expand(pp2_grid())

    assert len(runs) == 16 and len({run.name for run in runs}) == 16
    for run in runs:
        assert len(_flag(run.flags, '--config_overrides')) == 1
        overrides = _flag(run.flags, '--config_overrides')[0]
        assert 'score_masked_only=true' in overrides
        assert ('input_embedding=learned' in overrides) == ('-twin_' in run.name)
        body = run.name.split('_')[2].split('-')[0]
        assert _flag(run.flags, '--config_name') == [BODIES[body].config]
        assert _flag(run.flags, '--max_train_samples') == [str(5383 * 128)]
        assert _flag(run.flags, '--encoder_probe_steps') == [str(5 * 270)]
        assert '--downstream_eval_suite' not in run.flags
    rates = {float(_flag(run.flags, '--learning_rate')[0]) for run in runs}
    assert rates == {1e-3, 2e-3, 3e-3, 6e-3}


def test_pp1_reads_each_bodys_rate_and_the_canary_times_both_scorings() -> None:
    rates = {'eurobert': 3e-3, 'modernbert': 2e-3, 'bert': 1e-3, 'twin': 4e-3}
    runs = {run.name: run for run in expand(pp1_grid(rates))}
    canary = {run.name: run for run in expand(canary_grid())}

    name = pp1_grid(rates)['name']
    assert name.startswith('p2pp1_d0.706_r') and pp1_grid(rates | {'bert': 2e-3})['name'] != name
    assert _flag(runs[f'{name}_bert-static_s0'].flags, '--learning_rate') == ['1.000e-03']
    assert _flag(runs[f'{name}_eurobert-twin_s0'].flags, '--learning_rate') == ['4.000e-03']
    assert _flag(runs[f'{name}_eurobert-static_s0'].flags, '--max_train_samples') == [str(10766 * 128)]
    assert 'score_masked_only' not in canary['p2canary_d0.706_dense_s0'].flags
    assert 'score_masked_only=true' in canary['p2canary_d0.706_masked_s0'].flags
    assert all(_flag(run.flags, '--max_steps') == ['300'] for run in canary.values())


def test_a_grid_can_read_its_configs_from_another_checkout_link() -> None:
    runs = expand(encoder_grid.in_checkout(pp2_grid(), 'code-p2'))

    assert all(run.train_config.startswith('code-p2/research/') for run in runs)
    assert all(_flag(run.flags, '--config_name')[0].startswith('code-p2/research/config/model/') for run in runs)
    assert 'code/' not in ' '.join(run.flags.replace('code-p2/', '') for run in runs)
    with pytest.raises(ValueError, match='code must be the name of a link'):
        encoder_grid.in_checkout(pp2_grid(), '/abs/link')


def test_the_alternative_bodies_are_refused_away_from_s2() -> None:
    with pytest.raises(ValueError, match=r'modernbert is written for sizes \(.S2.,\), not S3'):
        encoder_grid.run_flags(SIZES[3], '0.353', 1e-3, 'modernbert')


def test_a_grid_runs_flags_parse_as_the_runner_passes_them(monkeypatch: pytest.MonkeyPatch) -> None:
    # The runner runs from the run root, where the checkout is `code/`; here the repository is the root.
    monkeypatch.chdir(ROOT)
    for run in expand(pp2_grid()):
        flags = run.flags.replace('code/', '')
        # use_cpu: transformers refuses bf16 on a machine without a GPU unless told to run on the CPU.
        argv = [run.train_config.removeprefix('code/'), *flags.split(), '--output_dir', 'unused', '--use_cpu', 'true']
        model_args, data_args, args = parse_train_arguments(argv)
        assert isinstance(args, ResearchTrainingArguments) and model_args.config_name is not None
        assert data_args.mlm and args.encoder_probe_steps == 1350
        assert AutoConfig.from_pretrained(model_args.config_name).get_text_config().model_type in BODIES


@pytest.fixture
def masked_config(train_config: dict[str, Any]) -> dict[str, Any]:
    """`train_config` as a tiny `eurobert` masked language model over `static_small`, trained with masked-only
    scoring and the probes, the GLUE splits replaced by a few sentences."""
    config = {
        key: value
        for key, value in train_config.items()
        if key not in ('custom_lr_scheduler', 'model_type', 'config_overrides')
    }
    return config | {
        'config_name': str(ROOT / 'research/config/model/mlm_eurobert.json'),
        'config_overrides': 'score_masked_only=true',
        'text_config_overrides': 'hidden_size=16,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,'
        'intermediate_size=32,max_position_embeddings=64',
        # Long enough that every block has a masked token at 15%.
        'block_size': 64,
        'mlm': True,
        'max_steps': 4,
        'eval_strategy': 'steps',
        'eval_steps': 2,
        'encoder_probe_steps': 2,
    }


@pytest.fixture(autouse=True)
def tiny_glue(monkeypatch: pytest.MonkeyPatch) -> None:
    words = [f'w{i}' for i in range(6)]
    splits = {
        ('sst2', 'train'): {
            'sentence': [' '.join(words[i % 6 : i % 6 + 3]) for i in range(24)],
            'label': [i % 2 for i in range(24)],
        },
        ('sst2', 'validation'): {'sentence': ['w0 w1', 'w2 w3', 'w4', 'w5 w1'], 'label': [0, 1, 0, 1]},
        ('stsb', 'validation'): {
            'sentence1': ['w0 w1', 'w2', 'w3 w4', 'w5'],
            'sentence2': ['w0', 'w2 w3', 'w4', 'w1 w5'],
            'label': [4.0, 1.0, 3.0, 2.5],
        },
    }
    monkeypatch.setattr(probes, 'glue_split', lambda task, split: splits[(task, split)])


def test_training_with_the_probes_logs_them_and_the_masked_lm_is_scored_with_a_fixed_mask(
    masked_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    trainer = build_trainer(parse(masked_config))
    assert isinstance(trainer.model, StaticLMForMaskedLM)
    assert trainer.model.config.get_text_config().model_type == 'eurobert'
    trainer.train()
    probed = [entry for entry in trainer.state.log_history if 'eval_probe/sst2_probe_acc' in entry]
    assert [entry['step'] for entry in probed] == [2, 4]
    assert all(0 <= entry['eval_probe/sst2_probe_acc'] <= 1 for entry in probed)
    saved = train(parse(masked_config | {'output_dir': str(tmp_path / 'saved')}))

    results = []
    for batch_size in (2, 5):
        output = tmp_path / f'eval_{batch_size}.json'
        args, data_args = parse_eval_arguments(
            [
                '--model_name_or_path',
                str(saved),
                '--validation_file',
                masked_config['validation_file'],
                '--per_device_eval_batch_size',
                str(batch_size),
                '--block_size',
                '64',
                '--output_file',
                str(output),
            ]
        )
        evaluate(args, data_args)
        results.append(json.loads(output.read_text())['metrics'])
    # The same masks whatever the batch size.
    assert results[0]['ce']['mean'] == pytest.approx(results[1]['ce']['mean'], abs=1e-6)
    assert results[0]['masked_tokens']['mean'] > 0


def test_masked_lm_metrics_are_the_cross_entropy_of_each_blocks_masked_tokens(
    masked_config: dict[str, Any], parse: Parse
) -> None:
    model = build_trainer(parse(masked_config)).model
    assert isinstance(model, StaticLMForMaskedLM)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(masked_config['static_model_name_or_path'])
    masker = DataCollatorForLanguageModeling(tokenizer, mlm=True, mlm_probability=0.9)
    batch = torch.randint(5, 40, (3, 8))
    original = batch.clone()

    torch.manual_seed(0)
    metrics = dict(masked_lm_metrics(model, masker, batch))
    torch.manual_seed(0)
    rows = [masker.torch_mask_tokens(row[None].clone()) for row in batch]
    assert torch.equal(batch, original)

    for i, (inputs, labels) in enumerate(rows):
        with torch.no_grad():
            logits = model(inputs).logits[0]
        scored = labels[0] != -100
        expected = F.cross_entropy(logits[scored], labels[0][scored])
        torch.testing.assert_close(metrics['ce'][i], expected)
        assert metrics['masked_tokens'][i] == scored.sum()


def test_the_linear_probe_separates_separable_features() -> None:
    torch.manual_seed(0)
    labels = torch.arange(200) % 2
    features = torch.randn(200, 8) + 3 * labels[:, None].float()
    assert probes.linear_probe_accuracy(features[:150], labels[:150], features[150:], labels[150:]) == 1.0


def test_the_probes_need_a_masked_language_model(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ValueError, match='encoder_probe_steps probes the body of a masked language model'):
        build_trainer(parse(train_config | {'encoder_probe_steps': 2}))
    with pytest.raises(ValueError, match='encoder_probe_steps must be at least 1'):
        parse(train_config | {'encoder_probe_steps': 0})


def test_the_schedule_check_is_pp2s_eurobert_cell_under_wsd() -> None:
    cosine = next(run for run in expand(pp2_grid()) if run.name == 'p2pp2_d0.353_eurobert-static_3e-3_s0')
    (wsd,) = expand(encoder_grid.schedule_grid(3e-3, 'wsd:0.3'))

    assert wsd.name == 'p2sched_d0.353_wsd0.3_eurobert-static_0.003_s0'
    assert _flag(wsd.flags, '--lr_scheduler_type') == ['warmup_stable_decay']
    assert _flag(wsd.flags, '--lr_scheduler_kwargs') == [
        '{"num_decay_steps":1615,"decay_type":"linear","min_lr_ratio":0.0}'
    ]
    # Everything else is the cosine run's.
    for flag in ('--warmup_steps', '--learning_rate', '--max_train_samples', '--config_overrides', '--eval_steps'):
        assert _flag(wsd.flags, flag) == _flag(cosine.flags, flag)
    assert pp1_grid({'eurobert': 3e-3, 'modernbert': 2e-3, 'bert': 1e-3, 'twin': 4e-3}, schedule='wsd:0.3')[
        'name'
    ].endswith('_wsd0.3')


def sweep_rows(schedule: str, best: float) -> list[dict[str, str]]:
    """Export rows of StaticLM's LR sweep under `schedule`, each size's dev CE lowest at `best` times its centre."""
    sizes = {size.name: size for size in SIZES}
    rows = []
    for run in expand(encoder_grid.lr_sweep_grid(schedule=schedule)):
        if '_static_' in run.name:
            size = sizes[run.name.split('_static_')[1].split('_')[0]]
            lr = float(_flag(run.flags, '--learning_rate')[0])
            ce = abs(lr / (best * lr_centre(size)) - 1)
            rows.append(
                {
                    'run': run.name,
                    'learning_rate': str(lr),
                    'dev_ce': str(ce),
                    'params_trainable': str(trainable(size, 'static')),
                }
            )
    return rows


@pytest.mark.parametrize(('schedule', 'other'), [('cosine', 'wsd:0.3'), ('wsd:0.3', 'cosine')])
def test_the_fit_reads_the_sweep_of_its_schedule(schedule: str, other: str) -> None:
    # The other schedule's sweep, best at the top of its range, shares the table.
    rows = sweep_rows(schedule, 1.0) + sweep_rows(other, 2.0)

    fit = encoder_grid.fit_lr(rows, schedule=schedule)

    assert set(fit) == {'static'} and len(fit['static']['best']) == len(SIZES)
    assert not any(best['at_edge'] for best in fit['static']['best'].values())


def test_the_encoder_grids_save_a_checkpoint_every_hour_and_name_the_canarys_budget() -> None:
    for grid in (pp2_grid(), canary_grid(), canary_grid('0.353')):
        assert _flag(grid['flags'], '--checkpoint_hours') == ['1']
    assert {run.name for run in expand(canary_grid())}.isdisjoint(run.name for run in expand(canary_grid('0.353')))


def test_encoder_probe_callback_runs_probes_only_on_rank_zero_and_logs_on_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.text_data import save_tokenizer

    tok = save_tokenizer(tmp_path / 'tok', 40)
    calls = 0

    def fake_probe_scores(*args: Any) -> dict[str, float]:
        nonlocal calls
        calls += 1
        return {'sst2_probe_acc': 0.75}

    monkeypatch.setattr(probes, 'glue_split', lambda task, split: {})
    monkeypatch.setattr(probes, 'probe_scores', fake_probe_scores)
    logged: list[tuple[bool, set[str]]] = []
    fake_model = SimpleNamespace(model=SimpleNamespace(), train=lambda: None)
    for is_rank_zero in (True, False):
        trainer = SimpleNamespace(
            model=fake_model,
            processing_class=tok,
            accelerator=SimpleNamespace(unwrap_model=lambda m, keep_torch_compile=False: m),
            log=lambda payload, zero=is_rank_zero: logged.append((zero, set(payload))),
        )
        callback = probes.EncoderProbeCallback(trainer, every_steps=10)  # type: ignore[arg-type]
        state = SimpleNamespace(global_step=10, max_steps=100, is_world_process_zero=is_rank_zero)
        callback.on_evaluate(SimpleNamespace(), state, SimpleNamespace())  # type: ignore[arg-type]

    assert calls == 1
    assert logged == [(True, {'eval_probe/sst2_probe_acc', 'eval_probe_seconds'}), (False, {'eval_probe_seconds'})]


def test_probe_scores_return_zero_on_constant_stsb_predictions(monkeypatch: pytest.MonkeyPatch) -> None:
    splits = {
        ('sst2', 'train'): {'sentence': ['a'] * 8, 'label': [0, 1] * 4},
        ('sst2', 'validation'): {'sentence': ['b'] * 4, 'label': [0, 1, 0, 1]},
        ('stsb', 'validation'): {'sentence1': ['a', 'b', 'c'], 'sentence2': ['d', 'e', 'f'], 'label': [1.0, 2.5, 4.0]},
    }
    monkeypatch.setattr(probes, 'glue_split', lambda task, split: splits[task, split])
    monkeypatch.setattr(
        probes,
        'mean_pooled',
        lambda encoder, tokenizer, texts, batch_size=64: torch.ones((len(texts), 4)),
    )
    fake_encoder = SimpleNamespace(eval=lambda: None)
    scores = probes.probe_scores(fake_encoder, SimpleNamespace())  # type: ignore[arg-type]
    assert scores['stsb_cosine_spearman'] == 0.0
    assert all(math.isfinite(value) for value in scores.values())


def test_encoder_grid_shares_train_files_at_45b_and_rejects_sizes_outside_lr_sweep() -> None:
    flags = expand(encoder_grid.canary_grid('45.2'))[0].flags
    train_blocks = flags.split('--train_blocks ')[1].split(' --')[0].split()
    assert len(train_blocks) == 74
    with pytest.raises(SystemExit):
        encoder_grid.main(['grid', 'canary', '--sizes', 'S0'])
