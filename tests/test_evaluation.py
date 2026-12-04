import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

import staticlm
from staticlm import StaticLMConfig, StaticLMForCausalLM
from staticlm.data_collator import PackedCausalLMCollator
from staticlm.evaluation import (
    EvaluationResult,
    NoBlocksError,
    PerBlockMetrics,
    bootstrap_interval,
    causal_lm_metrics,
    evaluate_language_model,
    token_cross_entropy,
)
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG
from tests.text_data import save_tokenizer


def test_bootstrap_interval_brackets_the_mean() -> None:
    values = np.random.default_rng(0).normal(2.0, 0.5, size=400)
    result = bootstrap_interval(values, num_samples=500, seed=0)
    assert result['mean'] == pytest.approx(values.mean())
    assert result['ci_low'] < result['mean'] < result['ci_high']
    assert result == bootstrap_interval(values, num_samples=500, seed=0)


@pytest.mark.parametrize('size', [7, 400])
def test_bootstrap_interval_matches_the_prelim_definition(size: int) -> None:
    """Same draws and percentiles as `boot` in the preliminary `sd.py`, so reported intervals stay comparable."""
    values = np.random.default_rng(1).exponential(1.0, size=size)
    means = values[np.random.default_rng(5).integers(0, size, (300, size))].mean(axis=1)

    result = bootstrap_interval(values, num_samples=300, seed=5)

    assert result['ci_low'] == pytest.approx(np.percentile(means, 2.5), abs=1e-12)
    assert result['ci_high'] == pytest.approx(np.percentile(means, 97.5), abs=1e-12)


# (seed, size, ci_low, ci_high) from the scipy.stats.bootstrap call (percentile, 1000 resamples) that bootstrap_interval
# made before it used numpy alone, on scipy 1.18.1 and numpy 2.5.5.
SCIPY_INTERVALS = [
    (0, 2, 2.842450352879882, 4.289755802327751),
    (0, 7, 3.5435862454499807, 4.714669036887855),
    (0, 100, 3.8470955137056753, 4.234647323032599),
    (0, 1000, 3.978354888605412, 4.105491872213988),
    (1, 2, 1.9653745181681272, 3.2098475000369855),
    (1, 7, 3.1634115044971103, 4.8370763943628825),
    (1, 100, 3.7327148355186948, 4.17762294708063),
    (1, 1000, 3.87964846737852, 4.014234183116139),
    (2, 2, 4.625729398257151, 6.1643253589526665),
    (2, 7, 3.645356939071747, 5.135911468345843),
    (2, 100, 3.714369089758606, 4.14346839353265),
    (2, 1000, 3.8667999954585603, 3.9854897203248094),
    (3, 2, 2.720215876024887, 5.1033480291669076),
    (3, 7, 2.9651697735817564, 4.6401251143419),
    (3, 100, 3.8023938281669167, 4.193004476378309),
    (3, 1000, 3.966456872355147, 4.085360119066883),
    (4, 2, 4.560200519473495, 4.5621166546881184),
    (4, 7, 3.826121122546519, 5.103802893455237),
    (4, 100, 3.962602697619403, 4.329498643494511),
    (4, 1000, 3.9147926957289125, 4.0441829512545295),
    (5, 2, 3.936545792314246, 5.249213110183949),
    (5, 7, 3.974223922173593, 5.1547652421483745),
    (5, 100, 3.7701136927219276, 4.171788015730135),
    (5, 1000, 3.9664614177090813, 4.08862561877311),
    (6, 2, 4.324253785961501, 4.882619297140012),
    (6, 7, 3.6084432366620356, 4.808098139877231),
    (6, 100, 3.773588004668366, 4.1345838629165605),
    (6, 1000, 3.937119187551055, 4.0590270115408655),
    (7, 2, 2.112400612829779, 4.379668974885706),
    (7, 7, 2.971111929073764, 4.673714417933325),
    (7, 100, 3.7789469567134755, 4.208466544718152),
    (7, 1000, 3.9781859961865362, 4.0958497642921525),
    (8, 2, 4.0513697101168225, 6.924817391145659),
    (8, 7, 3.316635088583993, 5.653284424363324),
    (8, 100, 3.831469243008756, 4.327393885676587),
    (8, 1000, 3.9428270974670188, 4.066643751132122),
    (9, 2, 4.833140346684322, 5.117796892306862),
    (9, 7, 3.5913662508095454, 4.764293440327503),
    (9, 100, 3.79638059076398, 4.148037541275431),
    (9, 1000, 3.9466893216626837, 4.070975678067731),
    (10, 2, 4.136084111102889, 4.251865559690158),
    (10, 7, 3.563457132262977, 4.594744503649886),
    (10, 100, 3.9037348348870564, 4.296727572553478),
    (10, 1000, 3.9051113931393373, 4.029993430686882),
    (11, 2, 3.1613431002879357, 3.692562161799247),
    (11, 7, 3.568263830934864, 5.083238679966411),
    (11, 100, 3.8243024346611234, 4.201730454875254),
    (11, 1000, 3.974249854276427, 4.1022511346124055),
    (12, 2, 2.6697322994348505, 4.938362751094855),
    (12, 7, 3.2050826861690838, 4.898731119896678),
    (12, 100, 3.7643989960785746, 4.162239237892356),
    (12, 1000, 3.962360686395693, 4.085255078030407),
    (13, 2, 4.527565476345879, 5.593866727441622),
    (13, 7, 3.560554857129491, 5.854522768235982),
    (13, 100, 3.8648403092786827, 4.277890525379933),
    (13, 1000, 3.9459045903338605, 4.0701822306491575),
    (14, 2, 3.148051800782333, 4.212625495716008),
    (14, 7, 3.490576251818506, 4.628926050967528),
    (14, 100, 3.8561076297758197, 4.2429343708550835),
    (14, 1000, 3.957951361107747, 4.08183578172896),
    (15, 2, 2.036798015847595, 5.026888607242498),
    (15, 7, 3.032443492918489, 4.462058117996333),
    (15, 100, 3.7625368149538923, 4.105284817019163),
    (15, 1000, 3.9019067827730027, 4.022200739116849),
    (16, 2, 3.3520234182293747, 4.032344946162442),
    (16, 7, 3.3730038909562237, 4.716217388856272),
    (16, 100, 3.6977378407229295, 4.0615792127873975),
    (16, 1000, 3.900155533955985, 4.020484358504415),
    (17, 2, 3.999961578508906, 4.907325363468351),
    (17, 7, 3.4781239137166433, 4.813695010240229),
    (17, 100, 3.9478889480534933, 4.281832446271927),
    (17, 1000, 3.9450542241102347, 4.069930522244201),
    (18, 2, 3.4666456836826107, 4.481508615091537),
    (18, 7, 3.0174377790366806, 4.168037135137623),
    (18, 100, 3.8132070176470516, 4.273054557722304),
    (18, 1000, 3.994851485644712, 4.112126830881089),
    (19, 2, 3.1769643760903383, 5.7938121907771105),
    (19, 7, 3.551834812318077, 4.81786818983191),
    (19, 100, 3.8015917870482547, 4.192853562924405),
    (19, 1000, 3.9423175709910483, 4.069104659578434),
]


@pytest.mark.parametrize(('seed', 'size', 'ci_low', 'ci_high'), SCIPY_INTERVALS)
def test_bootstrap_interval_matches_scipy(seed: int, size: int, ci_low: float, ci_high: float) -> None:
    values = np.random.default_rng(100 + seed).normal(4.0, 1.0, size)

    result = bootstrap_interval(values, num_samples=1000, seed=seed)

    assert result['ci_low'] == pytest.approx(ci_low, rel=1e-12, abs=0)
    assert result['ci_high'] == pytest.approx(ci_high, rel=1e-12, abs=0)


def test_bootstrap_of_one_window_has_no_width() -> None:
    assert bootstrap_interval(np.array([2.5])) == {'mean': 2.5, 'ci_low': 2.5, 'ci_high': 2.5}


def test_bootstrap_rejects_no_values() -> None:
    with pytest.raises(ValueError, match=r'non-empty 1-D array.*got shape \(0,\)'):
        bootstrap_interval(np.array([]))


@pytest.mark.parametrize('shape', [(4, 3), ()])
def test_bootstrap_rejects_values_that_are_not_one_dimensional(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r'non-empty 1-D array.*got shape'):
        bootstrap_interval(np.ones(shape))


def test_bootstrap_of_a_constant_has_no_width() -> None:
    assert bootstrap_interval(np.full(10, 3.0)) == {'mean': 3.0, 'ci_low': 3.0, 'ci_high': 3.0}


def test_token_cross_entropy_of_uniform_logits_is_log_vocab() -> None:
    ce = token_cross_entropy(torch.zeros(2, 5, 7), torch.zeros(2, 5, dtype=torch.long))
    assert ce.shape == (2, 5)
    torch.testing.assert_close(ce, torch.full((2, 5), float(np.log(7))))


def _model() -> StaticLMForCausalLM:
    torch.manual_seed(0)
    text_config = DEFAULT_TEXT_CONFIG | {'n_embd': 16, 'n_positions': 16}
    return StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=text_config), torch.randn(20, 4)
    ).eval()


def _rows(count: int = 10) -> list[dict[str, list[int]]]:
    return [{'input_ids': row} for row in np.random.default_rng(0).integers(0, 20, (count, 16)).tolist()]


def test_a_model_built_in_memory_is_scored_on_rows_of_input_ids() -> None:
    model, rows = _model(), _rows()

    result = evaluate_language_model(model, rows, batch_size=3, bootstrap_samples=50)

    blocks = torch.tensor([row['input_ids'] for row in rows])
    with torch.no_grad():
        loss = model(blocks, labels=blocks).loss
    assert result.metrics['ce']['mean'] == pytest.approx(loss.item(), rel=1e-5)
    assert (result.num_blocks, result.block_size, result.device) == (10, 16, 'cpu')
    assert result.model_name_or_path is None and result.dataset_name is None
    assert result.staticlm_version == staticlm.__version__


def test_the_cross_entropy_is_that_of_each_position_against_the_next_token_to_the_bit(tmp_path: Path) -> None:
    model, rows = _model(), _rows()
    blocks = torch.tensor([row['input_ids'] for row in rows])
    packed = [{'input_ids': row['input_ids'][:13], 'seq_lengths': [5, 1, 7]} for row in rows]
    packer = PackedCausalLMCollator(save_tokenizer(tmp_path, 20))
    batch = packer(packed)
    with torch.no_grad():
        ce = token_cross_entropy(model(blocks).logits[:, :-1], blocks[:, 1:]).mean(dim=1)
        labels = batch['labels'][:, 1:]
        losses = token_cross_entropy(
            model(batch['input_ids'], document_ids=batch['document_ids']).logits[:, :-1], labels
        )
        packed_ce = losses.sum(dim=1) / (labels != -100).sum(dim=1)

    assert torch.equal(next(causal_lm_metrics(model, blocks))[1], ce)
    result = evaluate_language_model(model, rows, batch_size=len(rows), bootstrap_samples=50)
    assert result.metrics['ce'] == bootstrap_interval(ce.numpy(), 50, seed=42)
    result = evaluate_language_model(model, packed, batch_size=len(rows), bootstrap_samples=50, data_collator=packer)
    assert result.metrics['ce'] == bootstrap_interval(packed_ce.numpy(), 50, seed=42)


def test_metrics_replace_the_cross_entropy_or_add_to_it() -> None:
    model, rows = _model(), _rows()

    def lengths(input_ids: torch.Tensor) -> PerBlockMetrics:
        yield 'length', torch.full((len(input_ids),), float(input_ids.shape[1]))

    def ce_and_firsts(input_ids: torch.Tensor) -> PerBlockMetrics:
        yield from causal_lm_metrics(model, input_ids)
        yield 'first', input_ids[:, 0].float()

    replaced = evaluate_language_model(model, rows, batch_size=4, metrics=lengths)
    added = evaluate_language_model(model, rows, batch_size=4, metrics=ce_and_firsts)

    assert replaced.metrics == {'length': {'mean': 16.0, 'ci_low': 16.0, 'ci_high': 16.0}}
    assert list(added.metrics) == ['ce', 'first']
    assert added.metrics['ce'] == evaluate_language_model(model, rows, batch_size=4).metrics['ce']
    assert added.metrics['first']['mean'] == pytest.approx(np.mean([row['input_ids'][0] for row in rows]))


def test_an_empty_dataset_is_refused() -> None:
    with pytest.raises(NoBlocksError, match='holds no block to score'):
        evaluate_language_model(_model(), [])


def test_packed_rows_refuse_other_metrics(tmp_path: Path) -> None:
    packer = PackedCausalLMCollator(save_tokenizer(tmp_path, 20))
    with pytest.raises(ValueError, match='packed rows are scored on their ce alone'):
        evaluate_language_model(_model(), _rows(), data_collator=packer, metrics=lambda input_ids: iter([]))


def test_packed_rows_need_a_static_lm_model(tmp_path: Path) -> None:
    gpt2 = GPT2LMHeadModel(GPT2Config(vocab_size=20, n_embd=16, n_layer=1, n_head=2, n_positions=16))
    packer = PackedCausalLMCollator(save_tokenizer(tmp_path, 20))
    with pytest.raises(
        ValueError, match=r'packing supports static_lm models \(StaticLMForCausalLM\), not GPT2LMHeadModel'
    ):
        evaluate_language_model(gpt2, _rows(), data_collator=packer)


def test_the_result_has_a_json_schema_and_leaves_out_unset_packing_fields() -> None:
    schema = EvaluationResult.model_json_schema()
    assert {'num_blocks', 'staticlm_version', 'metrics'} <= set(schema['required'])
    assert {'packing_strategy', 'packing_mask_document_starts'} <= set(schema['properties'])

    result = evaluate_language_model(_model(), _rows(), batch_size=4)
    written = json.loads(result.model_dump_json())
    assert 'packing_strategy' not in written and written['validation_file'] is None
    assert EvaluationResult.model_validate(written) == result


def test_a_model_in_training_mode_is_scored_in_eval_mode_and_given_back_in_its_modes() -> None:
    dropout = {'resid_pdrop': 0.5, 'embd_pdrop': 0.5, 'attn_pdrop': 0.5}
    torch.manual_seed(0)
    text_config = DEFAULT_TEXT_CONFIG | {'n_embd': 16, 'n_positions': 16} | dropout
    model = StaticLMForCausalLM(
        StaticLMConfig(vocab_size=20, embedding_size=4, text_config=text_config), torch.randn(20, 4)
    )
    expected = evaluate_language_model(model.eval(), _rows())
    model.train()
    model.lm_head.eval()
    modes = [module.training for module in model.modules()]

    result = evaluate_language_model(model, _rows())

    assert result == expected  # no dropout
    assert [module.training for module in model.modules()] == modes


def test_the_modes_are_given_back_after_an_error() -> None:
    model = _model().train()
    with pytest.raises(ValueError, match='at least 2 tokens'):
        evaluate_language_model(model, [{'input_ids': [3]}])
    assert all(module.training for module in model.modules())


def test_packed_rows_from_another_data_collator_are_refused(tmp_path: Path) -> None:
    # Wrapped, the collator is not recognized, and its rows would be scored across their texts.
    packer = PackedCausalLMCollator(save_tokenizer(tmp_path, 20))
    rows = [{**row, 'seq_lengths': [8, 8]} for row in _rows()]
    with pytest.raises(ValueError, match='with a PackedCausalLMCollator as data_collator'):
        evaluate_language_model(_model(), rows, data_collator=lambda examples: packer(examples))


@pytest.mark.parametrize('dataset', [torch.zeros(4, 16, dtype=torch.long), [torch.zeros(16, dtype=torch.long)]])
def test_rows_without_input_ids_are_refused(dataset: Any) -> None:
    with pytest.raises(TypeError, match='each row must be a mapping with input_ids, such as a dict, got Tensor'):
        evaluate_language_model(_model(), dataset)


@pytest.mark.parametrize('batch_size', [1, 4])
def test_blocks_of_different_lengths_are_refused(batch_size: int) -> None:
    rows = [{'input_ids': list(range(16))}, {'input_ids': list(range(12))}]
    with pytest.raises(ValueError, match=r'one length, got \[12, 16\].*PackedCausalLMCollator'):
        evaluate_language_model(_model(), rows, batch_size=batch_size)


def test_blocks_of_one_token_are_refused() -> None:
    with pytest.raises(ValueError, match='at least 2 tokens to score the next one, got 1'):
        evaluate_language_model(_model(), [{'input_ids': [3]}])


def test_the_callers_random_state_is_restored() -> None:
    model, rows = _model(), _rows()
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)

    evaluate_language_model(model, rows, seed=0)

    torch.testing.assert_close(torch.rand(3), expected)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='needs MPS')
def test_the_callers_mps_random_state_is_restored() -> None:
    model, rows = _model(), _rows()
    torch.mps.manual_seed(123)
    expected = torch.mps.get_rng_state()

    evaluate_language_model(model, rows, seed=0)

    assert torch.equal(torch.mps.get_rng_state(), expected)
