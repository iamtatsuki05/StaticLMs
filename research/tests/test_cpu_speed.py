import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from staticlm import StaticLMConfig, StaticLMForCausalLM
from staticlm.models.mixer_body.modeling_mixer_body import CHUNK, MixerStep, dplr_step
from staticlm_research.scaling import SIZE, Family

sys.path.insert(0, str(Path(__file__).parents[1] / 'tools'))
import cpu_speed

V = 13


def onnx_extra() -> None:
    for module in ('onnx', 'onnxruntime', 'onnxscript'):
        pytest.importorskip(module)


def tiny_rwkv7() -> StaticLMForCausalLM:
    """A small RWKV-7 StaticLM, its body moved off its initialisation (some weights start at zero)."""
    torch.manual_seed(0)
    text = {'model_type': 'mixer_body', 'mixers': ['rwkv7'] * 2, 'hidden_size': 32, 'head_dim': 16,
            'intermediate_size': 24, 'ffn': 'rwkv', 'lora_rank': 4}  # fmt: skip
    config = StaticLMConfig(vocab_size=V, embedding_size=4, input_embedding='static', text_config=text)
    model = StaticLMForCausalLM(config, torch.randn(V, 4)).eval()
    with torch.no_grad():
        for p in model.model.text_model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return model


@pytest.mark.parametrize('length', [CHUNK, 3 * CHUNK])
def test_the_chunk_recurrence_from_a_state_is_the_step_recurrence(length: int) -> None:
    generator = torch.Generator().manual_seed(0)

    def r(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator)

    q, k, v = r(2, 3, length, 8), r(2, 3, length, 8) / 8**0.5, r(2, 3, length, 8)
    log_w = -0.6 * torch.sigmoid(r(2, 3, length, 8))
    removal = torch.nn.functional.normalize(r(2, 3, length, 8), dim=-1)
    a, b = -removal, removal * torch.sigmoid(r(2, 3, length, 8))
    start = r(2, 3, 8, 8) * 0.3
    state, expected = start, []
    for t in range(length):
        out, state = dplr_step(state, q[:, :, t], k[:, :, t], v[:, :, t], log_w[:, :, t], a[:, :, t], b[:, :, t])
        expected.append(out)
    got, last = cpu_speed.dplr_chunk_from(start, q, k, v, log_w, a, b)
    torch.testing.assert_close(got, torch.stack(expected, 2), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(last, state, rtol=1e-4, atol=1e-4)


def sessions(tmp_path: Path, model: StaticLMForCausalLM, lengths: tuple[int, ...]) -> tuple[Any, dict[int, Any]]:
    import onnxruntime as ort
    from mixer_step_onnx import export_step

    step = MixerStep(model).eval()
    export_step(step, tmp_path / 'step.onnx')
    chunks = {}
    for length in lengths:
        cpu_speed.export_chunk(cpu_speed.mixer_chunk(model), step, tmp_path / f'chunk{length}.onnx', length)
        chunks[length] = ort.InferenceSession(str(tmp_path / f'chunk{length}.onnx'))
    body = MixerStep(model).eval()
    cpu_speed.export_body(cpu_speed.mixer_body_step(body), body, tmp_path / 'body.onnx')
    chunks[0] = ort.InferenceSession(str(tmp_path / 'body.onnx'))
    return ort.InferenceSession(str(tmp_path / 'step.onnx')), chunks


def test_a_prompt_read_in_chunks_scores_and_continues_as_one_read_token_by_token(tmp_path: Path) -> None:
    onnx_extra()
    model = tiny_rwkv7()
    step, chunks = sessions(tmp_path, model, (2 * CHUNK, CHUNK))
    # Two calls of 32 tokens, one of 16, 2 steps; then one step.
    ids = torch.randint(0, V, (1, 5 * CHUNK + 3)).numpy()
    body = chunks.pop(0)
    stepwise = cpu_speed.RecurrentRunner(step)
    chunked = cpu_speed.RecurrentRunner(step, chunks, body)
    by_body = cpu_speed.RecurrentRunner(step, body=body)
    with torch.no_grad():
        whole = model(torch.from_numpy(ids)).logits.numpy()
    np.testing.assert_allclose(chunked.prompt(ids[:, :-1]), whole[:, -2], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(stepwise.prompt(ids[:, :-1]), whole[:, -2], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(chunked.step(ids[:, -1:]), whole[:, -1], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(by_body.prompt(ids[:, :-1]), whole[:, -2], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(by_body.step(ids[:, -1:]), whole[:, -1], rtol=1e-4, atol=1e-4)
    # Greedy generation is the same either way, and stops at the count.
    _, _, a = cpu_speed.generate(stepwise, ids[:, :40], 12)
    _, _, b = cpu_speed.generate(chunked, ids[:, :40], 12)
    assert a == b and len(a) == 12


def test_the_memory_probe_decodes_a_recurrent_step_graph(tmp_path: Path) -> None:
    onnx_extra()
    from staticlm_research import ort_probe

    model = tiny_rwkv7()
    step, _ = sessions(tmp_path, model, ())
    ids = torch.randint(0, V, (1, 9))
    scores, state_bytes = ort_probe.decode(step, ids.numpy())
    with torch.no_grad():
        np.testing.assert_allclose(scores, model(ids).logits[:, -1].numpy(), rtol=1e-4, atol=1e-4)
    assert state_bytes == sum(s.numel() * 4 for s in MixerStep(model).initial_states(1))


def templates(tmp_path: Path) -> dict[str, Path]:
    """A saved model of each compared model at 128 x 2, as a trained run's directory holds it."""
    out = {}
    for model, (body, input_layer) in cpu_speed.MODELS.items():
        if body == 'rwkv7':
            text = SIZE['S0'].arch2_text_config('rwkv7') | {'max_position_embeddings': 2048, 'rwkv7_kernel': 'fla'}
        else:
            text = json.loads((Path(__file__).parents[1] / 'config' / 'model' / 'lm_llama.json').read_text())
            text = text['text_config'] | cpu_speed.size_fields(model, 'S0') | {'max_position_embeddings': 2048}
        config = StaticLMConfig(vocab_size=29528, embedding_size=256, input_embedding=input_layer, text_config=text)
        out[model] = tmp_path / model
        StaticLMForCausalLM(config, torch.zeros(29528, 256)).save_pretrained(out[model])
    return out


def test_models_built_at_a_size_train_the_counts_of_the_grid_and_keep_the_table(tmp_path: Path) -> None:
    saved = templates(tmp_path)
    for model, (body, input_layer) in cpu_speed.MODELS.items():
        config = cpu_speed.model_config(json.loads((saved[model] / 'config.json').read_text()), model, 'S2')
        directory = tmp_path / f'{model}_S2'
        cpu_speed.write_model(directory, config, saved[model])
        counts = cpu_speed.parameter_counts(directory)
        assert counts['trained_parameters'] == Family(input_layer).trainable(SIZE['S2'], body)
        table = 29528 * 256 if input_layer == 'static' else 0
        assert counts['stored_parameters'] == counts['trained_parameters'] + table
    rwkv7 = json.loads((tmp_path / 'rwkv7_S2' / 'config.json').read_text())
    committed = json.loads((Path(__file__).parents[1] / 'config' / 'model' / 'arch2' / 'lm_rwkv7_S2.json').read_text())
    assert rwkv7['text_config']['intermediate_size'] == committed['text_config']['intermediate_size']
    # A trained run differs from the built model only in what does not change the computation.
    trained = rwkv7 | {'text_config': rwkv7['text_config'] | {'pad_token_id': 0, 'rwkv7_kernel': 'dplr_chunked'}}
    assert cpu_speed.architecture(trained) == cpu_speed.architecture(rwkv7)
    wider = rwkv7 | {'text_config': rwkv7['text_config'] | {'intermediate_size': 866}}
    assert cpu_speed.architecture(wider) != cpu_speed.architecture(rwkv7)


def test_a_template_of_another_body_or_input_is_refused(tmp_path: Path) -> None:
    saved = templates(tmp_path)
    with pytest.raises(ValueError, match='template of staticlm'):
        cpu_speed.model_config(json.loads((saved['rwkv7'] / 'config.json').read_text()), 'staticlm', 'S2')


def test_composition_adds_the_steps_after_the_prompt() -> None:
    steps = [float(t) for t in range(cpu_speed.CONTEXT)]
    assert cpu_speed.composed(100.0, steps, 5, 1) == 100.0
    assert cpu_speed.composed(100.0, steps, 5, 3) == 100.0 + 5 + 6
    curve = cpu_speed.composed_curve(100.0, steps, 5)
    assert len(curve) == cpu_speed.CONTEXT - 5
    assert [curve[g - 1] for g in (1, 3, 50)] == [cpu_speed.composed(100.0, steps, 5, g) for g in (1, 3, 50)]


def test_crossovers_by_count() -> None:
    fast = np.array([5.0, 6, 7, 8, 9])
    slow = np.array([1.0, 6, 8, 9, 10])
    assert cpu_speed.wins_from(fast, slow) == 3  # below from 3 generated tokens on
    assert cpu_speed.wins_until(slow, fast) == 1  # the other below up to 1
    assert cpu_speed.wins_from(slow, fast) is None
    assert cpu_speed.wins_until(fast, slow) is None
    assert cpu_speed.wins_from(fast - 10, slow) == 1


def test_the_grid_stays_within_the_context() -> None:
    cells = cpu_speed.grid_cells()
    assert all(p + g <= cpu_speed.CONTEXT and g >= 1 for p, g in cells)
    assert (1984, 64) in cells and (1, 2047) in cells and (1984, 256) not in cells


def test_the_report_composes_generations_as_measured(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    raw = tmp_path / 'raw'
    raw.mkdir()
    conditions = {'size': 'S0', 'threads': 1, 'reps': 2, 'seconds': 1.0, 'versions': {'commit': 'x'},
                  'start': {'cpu': 'c', 'affinity': [0], 'load_1min': 0.1}, 'end': {'load_1min': 0.2}}  # fmt: skip
    lines = [json.dumps({'conditions': conditions})]
    for name, mode, per_token in (('staticlm', 'step', 1e-3), ('llama', 'call', 2e-3)):
        for rep in range(2):
            token = list(per_token + 1e-5 * rng.random(cpu_speed.CONTEXT))
            prompt = {str(p): per_token * p / 2 for p in cpu_speed.PROMPTS}
            generated = {f'{p}_{g}': [prompt[str(p)], cpu_speed.composed(prompt[str(p)], token, p, g)]
                         for p, g in cpu_speed.GENERATIONS}  # fmt: skip
            lines.append(json.dumps({'entry': f'{name}|int8-output|{mode}', 'rep': rep, 'step_s': token,
                                     'token_s': token, 'prompt_s': prompt, 'generate_s': generated}))  # fmt: skip
    (raw / 'S0_t1.jsonl').write_text('\n'.join(lines) + '\n')
    (tmp_path / 'models').mkdir()
    cpu_speed.report(tmp_path)
    import csv

    def read(name: str) -> list[dict[str, str]]:
        with open(tmp_path / 'report' / f'{name}.csv') as f:
            return list(csv.DictReader(f))

    generate = read('generate')
    assert generate and all(abs(float(r['measured_ms']) - float(r['composed_ms'])) < 1e-9 for r in generate)
    cross = read('crossover')
    assert {r['faster_from_g_median'] for r in cross} == {'1'}
    decode = [r for r in read('decode') if r['range'] == 'all']
    tokens_per_s = sorted(float(r['tokens_per_s']) for r in decode if r['time'] == 'token')
    assert tokens_per_s == pytest.approx([500, 1000], rel=0.01)


@pytest.mark.parametrize('kind', cpu_speed.TABLE_KINDS)
def test_a_graph_with_its_table_stored_smaller_scores_as_the_model_reading_that_table(
    tmp_path: Path, kind: str
) -> None:
    onnx_extra()
    import onnxruntime as ort

    from staticlm_research.analyses import TABLE_KEY, stored_table

    model = tiny_rwkv7()
    sessions(tmp_path, model, ())
    cpu_speed.store_table(tmp_path / 'step.onnx', tmp_path / 'stored.onnx', kind, V)
    state = model.state_dict()
    _, read_back = stored_table(state[TABLE_KEY], kind)
    model.load_state_dict(state | {TABLE_KEY: read_back})
    ids = torch.randint(0, V, (1, 9))
    runner = cpu_speed.RecurrentRunner(ort.InferenceSession(str(tmp_path / 'stored.onnx')))
    scores = np.stack([runner.step(ids[:, t : t + 1].numpy()) for t in range(9)], 1)
    with torch.no_grad():
        np.testing.assert_allclose(scores, model(ids).logits.numpy(), rtol=1e-4, atol=1e-4)


def test_a_graph_without_one_table_of_that_many_rows_is_refused(tmp_path: Path) -> None:
    onnx_extra()
    sessions(tmp_path, tiny_rwkv7(), ())
    with pytest.raises(ValueError, match='not one'):
        cpu_speed.store_table(tmp_path / 'step.onnx', tmp_path / 'stored.onnx', 'int8', V + 1)


class CountingRunner:
    """A runner that records its calls and scores token 3 highest."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def reset(self) -> None:
        self.calls.append(('reset', 0))

    def _scores(self) -> np.ndarray:
        scores = np.zeros((1, V), dtype=np.float32)
        scores[0, 3] = 1
        return scores

    def prompt(self, ids: np.ndarray) -> np.ndarray:
        self.calls.append(('prompt', ids.shape[1]))
        return self._scores()

    def step(self, ids: np.ndarray) -> np.ndarray:
        self.calls.append(('step', int(ids[0, 0])))
        return self._scores()


def test_generation_reads_the_prompt_once_and_feeds_back_each_chosen_token_but_the_last() -> None:
    runner = CountingRunner()
    _, _, tokens = cpu_speed.generate(runner, np.zeros((1, 7), dtype=np.int64), 4)
    assert tokens == [3, 3, 3, 3]
    assert runner.calls == [('reset', 0), ('prompt', 7), ('step', 3), ('step', 3), ('step', 3)]


def test_a_decode_pass_times_one_step_per_given_token() -> None:
    runner = CountingRunner()
    steps, tokens = cpu_speed.decode_pass(runner, np.arange(5, dtype=np.int64)[None])
    assert runner.calls == [('reset', 0), *(('step', t) for t in range(5))]
    assert len(steps) == len(tokens) == 5 and all(s <= t for s, t in zip(steps, tokens, strict=True))


def test_training_macs_add_up_and_match_the_grid_s_own_count() -> None:
    for size in ('S0', 'S2', 'S7'):
        for model in cpu_speed.MODELS:
            row = cpu_speed.training_macs(model, size)
            parts = row['input_macs'] + row['body_weight_macs'] + row['body_context_macs'] + row['output_macs']
            assert row['forward_macs'] == parts
            assert row['train_flops_per_token'] == cpu_speed.TRAIN_FLOPS_PER_FORWARD_MAC * parts
        # The grid's training FLOPs of RWKV-7 (scaling.Size.flops_per_token: 6 x the products, the recurrence in its
        # step form) for StaticLM's `static` input.
        static = cpu_speed.training_macs('staticlm', size)
        grid = SIZE[size].flops_per_token('rwkv7', 'static', small_width=0)
        assert 6 * static['forward_macs'] == grid


def test_the_built_graph_holds_the_counted_weight_products(tmp_path: Path) -> None:
    onnx_extra()
    saved = templates(tmp_path)
    for model in cpu_speed.MODELS:
        config = cpu_speed.model_config(json.loads((saved[model] / 'config.json').read_text()), model, 'S0')
        directory = tmp_path / f'{model}_S0'
        cpu_speed.write_model(directory, config, saved[model])
        if model == 'llama':
            cpu_speed.build_llama(directory)
        else:
            from mixer_step_onnx import export_step

            directory_model = StaticLMForCausalLM.from_pretrained(directory).eval()
            export_step(MixerStep(directory_model).eval(), cpu_speed.graph_path(directory, 'float'))
        row = cpu_speed.training_macs(model, 'S0')
        assert cpu_speed.weight_macs(cpu_speed.graph_path(directory, 'float')) == (
            row['input_macs'] + row['body_weight_macs'] + row['output_macs']
        )


def test_a_random_weight_model_exports_the_graph_of_a_trained_one(tmp_path: Path) -> None:
    onnx_extra()
    from mixer_step_onnx import export_step

    saved = templates(tmp_path)
    config = cpu_speed.model_config(json.loads((saved['staticlm'] / 'config.json').read_text()), 'staticlm', 'S0')
    cpu_speed.write_model(tmp_path / 'random', config, saved['staticlm'])
    fresh = StaticLMForCausalLM.from_pretrained(saved['staticlm']).eval()
    trained = StaticLMForCausalLM.from_pretrained(saved['staticlm']).eval()
    with torch.no_grad():
        for p in trained.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    random = StaticLMForCausalLM.from_pretrained(tmp_path / 'random').eval()
    graphs = {}
    for name, model in (('fresh', fresh), ('trained', trained), ('random', random)):
        export_step(MixerStep(model).eval(), tmp_path / f'{name}.onnx')
        graphs[name] = cpu_speed.op_counts(tmp_path / f'{name}.onnx')
    assert graphs['random'] == graphs['trained']
    # Why the noise is there: a freshly initialised model exports fewer nodes.
    assert sum(graphs['fresh'].values()) < sum(graphs['trained'].values())


def test_the_body_step_drops_the_output_layer_and_nothing_else(tmp_path: Path) -> None:
    onnx_extra()
    from mixer_step_onnx import export_step

    model = tiny_rwkv7()
    step = MixerStep(model).eval()
    export_step(step, tmp_path / 'step.onnx')
    cpu_speed.export_body(cpu_speed.mixer_body_step(step), step, tmp_path / 'body.onnx')
    output_layer = model.config.get_text_config().hidden_size * V
    assert (
        cpu_speed.weight_macs(tmp_path / 'body.onnx') == cpu_speed.weight_macs(tmp_path / 'step.onnx') - output_layer
    )
    assert cpu_speed.output_names(tmp_path / 'body.onnx')[-1] == 'hidden'


def test_the_llama_rows_count_attention_over_the_positions_a_causal_token_reads() -> None:
    row = cpu_speed.training_macs('llama', 'S2')
    d, layers, f = 256, 4, round(8 * 256 / 3)
    assert row['body_weight_macs'] == layers * (4 * d * d + 3 * d * f)
    assert row['body_context_macs'] == layers * 2 * d * (cpu_speed.CONTEXT + 1) // 2
    assert row['output_macs'] == d * 29528 and row['input_macs'] == 0
