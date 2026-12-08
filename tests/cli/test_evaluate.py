import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

import staticlms
from staticlms import StaticLMConfig, StaticLMForCausalLM, StaticLMForMaskedLM
from staticlms.cli.arguments import EvalArguments
from staticlms.cli.evaluate import _lm_generation, evaluate
from staticlms.data import DataArguments, first_blocks, load_raw_dataset, tokenize_into_blocks
from staticlms.data_collator import PackedCausalLMCollator
from staticlms.evaluation import EvaluationResult, continuation_metrics, evaluate_language_model
from tests.slow_parquet import REPO_ROOT, write_parquet
from tests.text_configs import SMALL_GPT2
from tests.text_data import FIRST_WORD_ID, save_tokenizer, write_text

Arguments = tuple[EvalArguments, DataArguments]


def _text_config(max_position_embeddings: int = 16) -> dict[str, Any]:
    return SMALL_GPT2 | {'n_embd': 16, 'n_positions': max_position_embeddings}


def _save_lm(path: Path, max_position_embeddings: int = 16) -> None:
    torch.manual_seed(0)
    StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=_text_config(max_position_embeddings)),
        torch.randn(20, 4),
    ).save_pretrained(path)
    save_tokenizer(path, 20)


def _lm_arguments(tmp_path: Path, max_eval_samples: int | None = 10, **overrides: Any) -> Arguments:
    """A language model saved with its tokenizer, and 40 lines of 10 random words: 480 tokens, 30 blocks of 16."""
    _save_lm(tmp_path / 'model')
    write_text(tmp_path / 'valid.txt', np.random.default_rng(0).integers(FIRST_WORD_ID, 20, (40, 10)))
    fields: dict[str, Any] = {
        'model_name_or_path': str(tmp_path / 'model'),
        'output_file': str(tmp_path / 'eval.json'),
        'per_device_eval_batch_size': 4,
        'bootstrap_samples': 50,
    }
    data = DataArguments(validation_file=str(tmp_path / 'valid.txt'), max_eval_samples=max_eval_samples)
    return EvalArguments(**(fields | overrides)), data


def test_evaluate_scores_a_language_model(tmp_path: Path) -> None:
    result = evaluate(*_lm_arguments(tmp_path))

    assert json.loads((tmp_path / 'eval.json').read_text()) == result.model_dump(mode='json')
    assert result.num_blocks == 10 and result.block_size == 16
    assert result.validation_file == str(tmp_path / 'valid.txt')
    assert result.staticlm_version == staticlms.__version__
    assert set(result.metrics) == {'ce'}
    ce = result.metrics['ce']
    assert ce['ci_low'] <= ce['mean'] <= ce['ci_high']
    # The blocks' mean cross-entropy is the model's own next-token loss on the first 160 tokens of the text.
    lines = (tmp_path / 'valid.txt').read_text().splitlines()
    tokens = [i for ids in AutoTokenizer.from_pretrained(tmp_path / 'model')(lines)['input_ids'] for i in ids]
    blocks = torch.tensor(tokens[:160]).view(10, 16)
    with torch.no_grad():
        loss = StaticLMForCausalLM.from_pretrained(tmp_path / 'model')(blocks, labels=blocks).loss
    assert ce['mean'] == pytest.approx(loss.item(), rel=1e-5)


def test_evaluate_scores_every_block_without_max_eval_samples(tmp_path: Path) -> None:
    assert evaluate(*_lm_arguments(tmp_path, max_eval_samples=None)).num_blocks == 30


def test_evaluate_reads_the_text_while_scoring_with_streaming(tmp_path: Path) -> None:
    args, data = _lm_arguments(tmp_path)
    expected = evaluate(args, data)
    data.streaming = True
    assert evaluate(args, data) == expected


def test_command_reads_a_flat_config_file_and_flags_and_logs_to_stdout(tmp_path: Path) -> None:
    args, data = _lm_arguments(tmp_path)
    config = tmp_path / 'config.json'
    config.write_text(
        json.dumps({'model_name_or_path': args.model_name_or_path, 'validation_file': data.validation_file})
    )
    flags = ['--output_file', args.output_file, '--max_eval_samples', '5', '--bootstrap_samples', '50']
    # A separate process: the command configures the root logger, which must not leak into other tests.
    code = f'from staticlms.cli import main; main({["eval", str(config), *flags]!r})'
    run = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True)

    assert json.loads((tmp_path / 'eval.json').read_text())['num_blocks'] == 5
    assert ' - INFO - staticlms.cli.evaluate - {"ce": ' in run.stdout


def test_command_exits_cleanly_after_scoring_the_start_of_a_parquet_stream(tmp_path: Path) -> None:
    args, data = _lm_arguments(tmp_path, max_eval_samples=1800)
    data.validation_file = str(write_parquet(tmp_path / 'valid.parquet', 20))
    expected = evaluate(args, data)
    flags = [
        *('--model_name_or_path', args.model_name_or_path, '--validation_file', f'slow://{data.validation_file}'),
        *('--streaming', 'true', '--max_eval_samples', '1800', '--per_device_eval_batch_size', '4'),
        *('--bootstrap_samples', '50', '--output_file', str(tmp_path / 'streamed.json')),
    ]
    code = f'import tests.slow_parquet; from staticlms.cli import main; main({["eval", *flags]!r})'
    run = subprocess.run(
        [sys.executable, '-c', code], check=False, capture_output=True, text=True, timeout=60, cwd=REPO_ROOT
    )

    assert run.returncode == 0, run.stderr[-2000:]
    streamed = json.loads((tmp_path / 'streamed.json').read_text())
    assert streamed['validation_file'] == f'slow://{data.validation_file}'
    assert {**streamed, 'validation_file': data.validation_file} == expected.model_dump(mode='json')


def save_masked_lm(path: str, architectures: list[str] | None) -> None:
    """Save a masked language model at `path`, whose `config.json` names `architectures`."""
    bert = {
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
    config = StaticLMConfig(vocab_size=20, embedding_size=4, text_config=bert)
    StaticLMForMaskedLM(config, torch.randn(20, 4)).save_pretrained(path)
    saved = Path(path) / 'config.json'
    saved.write_text(json.dumps(json.loads(saved.read_text()) | {'architectures': architectures}))


@pytest.mark.parametrize('architectures', [['StaticLMForMaskedLM'], None])
def test_a_masked_language_model_is_refused_before_scoring(tmp_path: Path, architectures: list[str] | None) -> None:
    args, data = _lm_arguments(tmp_path)
    save_masked_lm(args.model_name_or_path, architectures)

    with pytest.raises(ValueError, match=r'is of a StaticLMForMaskedLM.*not a StaticLMForCausalLM: it holds \['):
        evaluate(args, data)
    assert not (tmp_path / 'eval.json').exists()


def test_a_model_staticlms_eval_does_not_score_is_refused_before_scoring(tmp_path: Path) -> None:
    args, data = _lm_arguments(tmp_path)
    GPT2LMHeadModel(GPT2Config(vocab_size=20, n_embd=16, n_layer=1, n_head=2, n_positions=16)).save_pretrained(
        args.model_name_or_path
    )

    with pytest.raises(
        ValueError, match=r'loads as a GPT2LMHeadModel, but staticlms eval scores causal language models'
    ):
        evaluate(args, data)
    assert not (tmp_path / 'eval.json').exists()


def _generation_arguments(tmp_path: Path, **overrides: Any) -> Arguments:
    _save_lm(tmp_path / 'evaluator')
    generation = {'evaluator_name_or_path': str(tmp_path / 'evaluator'), 'prefix_length': 8, 'max_new_tokens': 8}
    return _lm_arguments(tmp_path, max_eval_samples=6, **generation | overrides)


def test_continuation_nll_is_the_evaluator_loss_on_the_new_tokens() -> None:
    torch.manual_seed(0)
    evaluator = StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=_text_config()), torch.randn(20, 4)
    ).eval()
    tokens = torch.randint(0, 20, (4, 16))
    labels = tokens.clone()
    labels[:, :8] = -100

    metrics = dict(continuation_metrics('gold', tokens, tokens, evaluator, 8, 8))

    with torch.no_grad():
        loss = evaluator(tokens, labels=labels).loss
    torch.testing.assert_close(metrics['gold/nll'].mean(), loss)


def test_generation_scores_samples_of_a_language_model(tmp_path: Path) -> None:
    result = evaluate(*_generation_arguments(tmp_path))

    labels = ['gold', 'sample_t1.0', 'sample_t0.7']
    expected = {'ce'} | {f'{label}/{m}' for label in labels for m in ('nll', 'distinct', 'match_gold')}
    assert set(result.metrics) == expected - {'gold/match_gold'}
    assert all(0 < result.metrics[f'{label}/distinct']['mean'] <= 1 for label in labels)


def _generation_models(vocab_size: int) -> tuple[StaticLMForCausalLM, StaticLMForCausalLM, torch.Tensor]:
    """A model, an evaluator and a batch of 4 blocks of 16 tokens."""
    config = StaticLMConfig(vocab_size=vocab_size, embedding_size=4, text_config=_text_config())
    torch.manual_seed(0)
    model, evaluator = (StaticLMForCausalLM(config, torch.randn(vocab_size, 4)).eval() for _ in range(2))
    return model, evaluator, torch.randint(0, vocab_size, (4, 16))


def _assert_samples_of_the_full_softmax(
    model: StaticLMForCausalLM, evaluator: StaticLMForCausalLM, batch: torch.Tensor
) -> torch.Tensor:
    """Check `_lm_generation` against `max_new_tokens` draws from the softmax, and return the last temperature's."""
    prefix = new = 8
    args = EvalArguments('unused', 'unused', evaluator_name_or_path='unused', prefix_length=prefix, max_new_tokens=new)

    torch.manual_seed(0)
    metrics = dict(_lm_generation(model, evaluator, batch, args))

    torch.manual_seed(0)
    for temperature in args.temperatures:
        tokens = batch[:, :prefix]
        for _ in range(new):
            with torch.no_grad():
                scores = model(tokens).logits[:, -1]
            tokens = torch.cat([tokens, torch.multinomial(torch.softmax(scores / temperature, dim=-1), 1)], dim=1)
        for name, value in continuation_metrics(f'sample_t{temperature}', tokens, batch, evaluator, prefix, new):
            torch.testing.assert_close(metrics[name], value, rtol=0, atol=0)
    return tokens


def test_language_model_samples_are_drawn_from_the_full_softmax() -> None:
    # More tokens than transformers' default top_k=50, so a truncated distribution would draw other tokens.
    _assert_samples_of_the_full_softmax(*_generation_models(97))


def test_language_model_samples_run_past_the_end_token() -> None:
    # staticlms train writes [SEP] as eos_token_id; generate would end a row there and fill the rest with [PAD].
    model, evaluator, batch = _generation_models(20)
    model.generation_config.eos_token_id, model.generation_config.pad_token_id = 3, 0
    with torch.no_grad():
        model.get_parameter('lm_head.bias')[3] = 3.0

    tokens = _assert_samples_of_the_full_softmax(model, evaluator, batch)

    assert (tokens[:, 8:-1] == 3).any(dim=1).all()


def test_continuation_shorter_than_the_generation_is_refused() -> None:
    _, evaluator, batch = _generation_models(20)
    with pytest.raises(ValueError, match='sample_t1.0: the rows hold 12 tokens, fewer than .* = 16'):
        dict(continuation_metrics('sample_t1.0', batch[:, :12], batch, evaluator, 8, 8))


@pytest.mark.parametrize(('max_new_tokens', 'evaluator_positions'), [(9, 16), (8, 15)])
def test_generation_longer_than_the_block_or_the_evaluator_is_refused(
    tmp_path: Path, max_new_tokens: int, evaluator_positions: int
) -> None:
    arguments = _generation_arguments(tmp_path, max_new_tokens=max_new_tokens)
    _save_lm(tmp_path / 'evaluator', evaluator_positions)
    with pytest.raises(ValueError, match=f'prefix_length \\+ max_new_tokens is {8 + max_new_tokens}, but the blocks'):
        evaluate(*arguments)


def test_generation_needs_a_language_model_evaluator(tmp_path: Path) -> None:
    arguments = _generation_arguments(tmp_path)
    GPT2LMHeadModel(GPT2Config(vocab_size=20, n_embd=16, n_layer=1, n_head=2, n_positions=16)).save_pretrained(
        tmp_path / 'evaluator'
    )
    with pytest.raises(ValueError, match='must hold a static_lm model'):
        evaluate(*arguments)


def test_packed_rows_are_scored_within_each_text(tmp_path: Path) -> None:
    args, data = _lm_arguments(tmp_path, max_eval_samples=None)
    lines = np.random.default_rng(0).integers(FIRST_WORD_ID, 20, (60, 6))
    write_text(tmp_path / 'valid.txt', [line[: 1 + i % 6] for i, line in enumerate(lines)])
    data = DataArguments(validation_file=str(tmp_path / 'valid.txt'), packing=True)

    result = evaluate(args, data)

    assert result.packing_strategy == 'bfd_split' and result.packing_mask_document_starts is True
    # Each row's ce is the training loss of that row alone: its texts' tokens but the first, within each text.
    tokenizer = AutoTokenizer.from_pretrained(tmp_path / 'model')
    rows = tokenize_into_blocks(load_raw_dataset(data, 'validation'), tokenizer, 16, data)
    model = StaticLMForCausalLM.from_pretrained(tmp_path / 'model')
    collate = PackedCausalLMCollator(tokenizer)
    with torch.no_grad():
        losses = [model(**collate([row])).loss.item() for row in rows]
    assert result.num_blocks == len(losses)
    assert result.metrics['ce']['mean'] == pytest.approx(float(np.mean(losses)), rel=1e-5)


def test_packing_refuses_generation(tmp_path: Path) -> None:
    args, _ = _generation_arguments(tmp_path)
    with pytest.raises(ValueError, match='generation continues one text from a block'):
        evaluate(args, DataArguments(validation_file=str(tmp_path / 'valid.txt'), packing=True))


def test_packed_rows_without_a_scored_token_are_left_out(tmp_path: Path) -> None:
    # Without special tokens a one-word line is a one-token text, which has no token to score: two texts of 3 and
    # forty of 1 pack into [3, 3, 1 x 10], [1 x 16] and [1 x 14], and only the first row has a mean.
    args, _ = _lm_arguments(tmp_path, max_eval_samples=None)
    write_text(tmp_path / 'valid.txt', [[5, 6, 7], [8, 9, 10]] + [[11]] * 40)
    data = DataArguments(validation_file=str(tmp_path / 'valid.txt'), add_special_tokens=False, packing=True)

    result = evaluate(args, data)

    tokenizer = AutoTokenizer.from_pretrained(tmp_path / 'model')
    rows = tokenize_into_blocks(load_raw_dataset(data, 'validation'), tokenizer, 16, data)
    assert sorted(len(row['seq_lengths']) for row in rows) == [12, 14, 16]
    first = next(row for row in rows if len(row['seq_lengths']) == 12)
    with torch.no_grad():
        loss = StaticLMForCausalLM.from_pretrained(tmp_path / 'model')(
            **PackedCausalLMCollator(tokenizer)([first])
        ).loss
    assert result.num_blocks == 1
    assert result.metrics['ce']['mean'] == pytest.approx(loss.item(), rel=1e-5)


def _blocks_as_staticlms_eval_cuts_them(tmp_path: Path, data: DataArguments) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(tmp_path / 'model')
    blocks = tokenize_into_blocks(load_raw_dataset(data, 'validation'), tokenizer, 16, data)
    return first_blocks(blocks, data.max_eval_samples)


DATA_FIELDS = {'dataset_name', 'dataset_config_name', 'validation_file', 'packing_strategy'}


def test_a_direct_call_scores_as_the_command_does(tmp_path: Path) -> None:
    args, data = _lm_arguments(tmp_path)
    written = evaluate(args, data)

    model = StaticLMForCausalLM.from_pretrained(args.model_name_or_path).eval()
    blocks = _blocks_as_staticlms_eval_cuts_them(tmp_path, data)
    result = evaluate_language_model(model, blocks, batch_size=4, bootstrap_samples=50, seed=args.seed)

    assert result.model_dump(exclude=DATA_FIELDS) == written.model_dump(exclude=DATA_FIELDS)
    assert result.validation_file is None and written.validation_file == data.validation_file


def test_a_direct_call_scores_packed_rows_as_the_command_does(tmp_path: Path) -> None:
    args, _ = _lm_arguments(tmp_path, max_eval_samples=None)
    lines = np.random.default_rng(0).integers(FIRST_WORD_ID, 20, (60, 6))
    write_text(tmp_path / 'valid.txt', [line[: 1 + i % 6] for i, line in enumerate(lines)])
    data = DataArguments(validation_file=str(tmp_path / 'valid.txt'), packing=True)
    written = evaluate(args, data)

    model = StaticLMForCausalLM.from_pretrained(args.model_name_or_path).eval()
    rows = _blocks_as_staticlms_eval_cuts_them(tmp_path, data)
    packer = PackedCausalLMCollator(AutoTokenizer.from_pretrained(tmp_path / 'model'))
    result = evaluate_language_model(
        model, rows, batch_size=4, bootstrap_samples=50, seed=args.seed, data_collator=packer
    )

    assert result.model_dump(exclude=DATA_FIELDS) == written.model_dump(exclude=DATA_FIELDS)
    assert result.packing_strategy is None and written.packing_strategy == 'bfd_split'


def test_the_written_json_reads_back_into_the_result(tmp_path: Path) -> None:
    result = evaluate(*_lm_arguments(tmp_path))

    text = (tmp_path / 'eval.json').read_text()
    assert EvaluationResult.model_validate_json(text) == result
    # Without packing, the JSON holds no packing fields, as before EvaluationResult.
    assert 'packing_strategy' not in json.loads(text)


KEYS = ['model_name_or_path', 'dataset_name', 'dataset_config_name', 'validation_file', 'num_blocks', 'block_size']
KEYS += ['device', 'staticlm_version', 'metrics']


@pytest.mark.parametrize('packing', [False, True])
def test_the_json_keeps_its_key_order(tmp_path: Path, packing: bool) -> None:
    args, data = _lm_arguments(tmp_path)
    data.packing = packing
    evaluate(args, data)

    written = json.loads((tmp_path / 'eval.json').read_text())
    assert list(written) == KEYS + (['packing_strategy', 'packing_mask_document_starts'] if packing else [])


def test_the_command_names_the_block_size_when_the_data_holds_no_block(tmp_path: Path) -> None:
    args, data = _lm_arguments(tmp_path)
    write_text(tmp_path / 'valid.txt', [[5, 6, 7]])  # 3 tokens, fewer than one block of 16
    with pytest.raises(ValueError, match='the validation data holds no block of 16 tokens'):
        evaluate(args, data)


def test_evaluator_scores_continuations_generated_from_a_rwkv7_mixer_body(tmp_path: Path) -> None:
    from tests.text_configs import SMALL_RWKV7

    args, data = _generation_arguments(tmp_path)
    rwkv = SMALL_RWKV7 | {'max_position_embeddings': 16}
    torch.manual_seed(0)
    StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, input_embedding='static', text_config=rwkv),
        torch.randn(20, 4),
    ).save_pretrained(args.model_name_or_path)
    save_tokenizer(Path(args.model_name_or_path), 20)

    result = evaluate(args, data)

    labels = ['gold', 'sample_t1.0', 'sample_t0.7']
    expected = {'ce'} | {f'{label}/{m}' for label in labels for m in ('nll', 'distinct', 'match_gold')}
    assert set(result.metrics) == expected - {'gold/match_gold'}
