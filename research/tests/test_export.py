import csv
import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from staticlms import StaticLMForCausalLM
from staticlms_research.export import export, flag_values, parameters_by_part
from tests.text_data import save_tokenizer


def make_run(outputs: Path, name: str, tmp_path: Path) -> StaticLMForCausalLM:
    static_model = tmp_path / 'static_model'
    if not static_model.exists():
        static_model.mkdir()
        rows = np.random.default_rng(0).standard_normal((40, 8)).astype(np.float32)
        save_file({'embeddings': rows}, static_model / 'model.safetensors')
        save_tokenizer(static_model, 40)
    gpt2 = {'model_type': 'gpt2', 'n_embd': 16, 'n_layer': 1, 'n_head': 2, 'n_positions': 32, 'vocab_size': 1}
    gpt2 |= {'bos_token_id': None, 'eos_token_id': None}
    gpt2 |= dict.fromkeys(('resid_pdrop', 'embd_pdrop', 'attn_pdrop', 'summary_first_dropout'), 0.0)
    model = StaticLMForCausalLM.from_model2vec(
        str(static_model), text_config=gpt2, input_embedding='static_small', embedding_size=8
    )
    out = outputs / name
    model.save_pretrained(out)
    args = '--learning_rate 3e-3 --per_device_train_batch_size 128 --per_device_train_batch_size 32 --seed 1'
    args += ' --lr_scheduler_type warmup_stable_decay --lr_scheduler_kwargs {"num_decay_steps":3230}'
    (out / 'run_record.txt').write_text(
        f'name={name}\ngroup=p1-pilot\nargs={args}\ngpu=NVIDIA A100\ncommit=abc\njob=11\n'
    )
    (out / 'stages.txt').write_text('job_start 0\ntrain_start 100\ntrain_end 160\n')
    (out / 'run_stats.json').write_text(json.dumps({'steps': 300, 'tokens_seen': 1000, 'wandb_run_id': 'v10j1'}))
    (out / 'eval.json').write_text(
        json.dumps(
            {'metrics': {'ce': {'mean': 4.2, 'ci_low': 4.1, 'ci_high': 4.3}}, 'num_blocks': 10, 'block_size': 512}
        )
    )
    logs = [
        {'loss': 9.0, 'tokens_per_second': 100.0},
        {'loss': 8.0, 'tokens_per_second': 300.0, 'max_memory_allocated_gib': 2.5},
        {'loss': 7.0, 'tokens_per_second': 500.0},
        {'train_runtime': 55.0},
    ]
    (out / 'train.log').write_text('INFO a line\n' + ''.join(f'{entry}\n' for entry in logs))
    (out / 'downstream_p1.json').write_text(
        json.dumps({'tasks': {'sciq_0shot': {'acc': 0.3, 'acc_stderr': 0.01, 'seconds': 2.0}}})
    )
    return model


def test_the_table_has_a_row_per_finished_run_with_its_counts_and_scores(tmp_path: Path) -> None:
    outputs = tmp_path / 'root' / 'outputs'
    model = make_run(outputs, 'p0_S0_a100', tmp_path)
    (outputs / 'p0_S1_a100').mkdir()  # unfinished: no eval.json

    path = export(tmp_path / 'root', tmp_path / 'paper', 'p0', 'p0_*')

    assert path == tmp_path / 'paper' / 'data' / 'p0.csv'
    [row] = list(csv.DictReader(path.open()))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert int(row['params_trainable']) == trainable
    assert int(row['params_frozen']) == 40 * 8
    assert int(row['params_position']) == 32 * 16
    assert int(row['params_output']) == model.lm_head.weight.numel() + model.lm_head.bias.numel()
    assert row['per_device_train_batch_size'] == '32' and row['seed'] == '1'
    assert (row['lr_scheduler_type'], row['lr_scheduler_kwargs']) == (
        'warmup_stable_decay',
        '{"num_decay_steps":3230}',
    )
    # The tokens of the two steady intervals over their time: 2 / (1/300 + 1/500).
    assert float(row['tokens_per_sec_steady']) == pytest.approx(375.0)
    assert float(row['max_memory_allocated_gib']) == 2.5
    assert (row['dev_ce'], row['dev_tokens'], row['sciq_0shot/acc']) == ('4.2', '5110', '0.3')
    assert row['wandb_run_id'] == 'v10j1' and row['gpu'] == 'NVIDIA A100'


def test_a_run_split_into_jobs_counts_every_job(tmp_path: Path) -> None:
    outputs = tmp_path / 'root' / 'outputs'
    make_run(outputs, 'p1_S0', tmp_path)
    out = outputs / 'p1_S0'
    # A second job resumed the run: run10 appends its stages, log and record.
    with (out / 'stages.txt').open('a') as file:
        file.write('job_start 1000\ntrain_start 1010\ntrain_end 1110\n')
    with (out / 'train.log').open('a') as file:
        for entry in (
            {'loss': 6.0, 'tokens_per_second': 50.0},
            {'loss': 5.0, 'tokens_per_second': 700.0},
            {'train_runtime': 95.0},
        ):
            file.write(f'{entry}\n')
    with (out / 'run_record.txt').open('a') as file:
        file.write('name=p1_S0\ncommit=abc\njob=12\n')

    [row] = list(csv.DictReader(export(tmp_path / 'root', tmp_path / 'paper', 't').open()))

    assert float(row['train_wall_sec']) == 60 + 100
    assert float(row['train_runtime_sec']) == 55 + 95
    # Each job's first interval (torch.compile's warm-up) is left out: 300, 500 and 700.
    assert float(row['tokens_per_sec_steady']) == pytest.approx(3 / (1 / 300 + 1 / 500 + 1 / 700))
    assert (row['jobs'], row['slurm_job_ids'], row['code_commits']) == ('2', '11;12', 'abc')


def test_a_run_without_its_weights_takes_its_counts_from_params_by_part(tmp_path: Path) -> None:
    outputs = tmp_path / 'root' / 'outputs'
    make_run(outputs, 'p1lr_S0', tmp_path)
    out = outputs / 'p1lr_S0'
    expected = parameters_by_part(out / 'model.safetensors')
    (out / 'params_by_part.json').write_text(json.dumps(expected))
    (out / 'model.safetensors').unlink()
    [row] = list(csv.DictReader(export(tmp_path / 'root', tmp_path / 'paper', 't').open()))
    assert int(row['params_trainable']) == expected['params_trainable']


def test_the_table_says_which_data_path_a_run_read(tmp_path: Path) -> None:
    outputs = tmp_path / 'root' / 'outputs'
    make_run(outputs, 'text_run', tmp_path)
    make_run(outputs, 'blocks_run', tmp_path)
    record = outputs / 'blocks_run' / 'run_record.txt'
    record.write_text(record.read_text().replace('args=', 'args=--train_blocks data/token_blocks/fineweb_000 '))
    rows = {row['run']: row for row in csv.DictReader(export(tmp_path / 'root', tmp_path / 'paper', 't').open())}
    assert (rows['text_run']['data'], rows['blocks_run']['data']) == ('text', 'token_blocks')


def test_a_killed_job_keeps_the_other_jobs_times_and_rates(tmp_path: Path) -> None:
    outputs = tmp_path / 'root' / 'outputs'
    make_run(outputs, 'p1_S0', tmp_path)
    out = outputs / 'p1_S0'
    # Job 2 was killed in training (no train_end, no train_runtime); job 3 resumed after hours in the queue.
    with (out / 'stages.txt').open('a') as file:
        file.write('job_start 1000\ntrain_start 1010\njob_start 9000\ntrain_start 9010\ntrain_end 9110\n')
    with (out / 'train.log').open('a') as file:
        file.write('=== job 12 start\n')
        file.write(f'{ {"loss": 6.0, "tokens_per_second": 50.0} }\n')
        file.write('=== job 13 start\n')
        for entry in (
            {'loss': 5.0, 'tokens_per_second': 60.0},  # warm-up after the restart
            {'loss': 4.0, 'tokens_per_second': 700.0},
            {'eval_sciq_0shot/acc': 0.3, 'eval_downstream_seconds': 9.0},
            {'loss': 3.9, 'tokens_per_second': 30.0},  # holds the evaluation's time
            {'loss': 3.8, 'tokens_per_second': 700.0},
            {'train_runtime': 95.0},
        ):
            file.write(f'{entry}\n')
    with (out / 'run_record.txt').open('a') as file:
        file.write('commit=abc\njob=12\ncommit=abd\njob=13\n')
    (out / 'downstream_check.json').write_text(
        json.dumps({'limit': 20, 'tasks': {'sciq_0shot': {'acc': 0.99, 'seconds': 1.0}}})
    )

    [row] = list(csv.DictReader(export(tmp_path / 'root', tmp_path / 'paper', 't').open()))

    assert float(row['train_wall_sec']) == 60 + 100  # not 9110 - 1010
    assert row['killed_jobs'] == '1'
    assert float(row['train_runtime_sec']) == 55 + 95
    assert float(row['tokens_per_sec_steady']) == pytest.approx(4 / (1 / 300 + 1 / 500 + 2 / 700))
    assert row['sciq_0shot/acc'] == '0.3'  # not the subset check's 0.99
    assert (row['jobs'], row['code_commits']) == ('3', 'abc;abd')


def test_a_run_whose_config_file_names_the_blocks_reads_token_blocks(tmp_path: Path) -> None:
    outputs = tmp_path / 'root' / 'outputs'
    make_run(outputs, 'r', tmp_path)
    (tmp_path / 'root' / 'blocks.yaml').write_text('train_blocks: [data/token_blocks/fineweb_000]\n')
    record = outputs / 'r' / 'run_record.txt'
    record.write_text(record.read_text() + 'train_config=blocks.yaml\n')
    [row] = list(csv.DictReader(export(tmp_path / 'root', tmp_path / 'paper', 't').open()))
    assert row['data'] == 'token_blocks'


def test_a_rows_flags_tell_the_control_families_apart() -> None:
    args = (
        '--config_overrides input_embedding=static_small,output_embedding=learned --static_model_name_or_path '
        'data/static_tables/potion-base-8M-normperm20-s0 --input_lr_multiplier 4 --data_seed 1 --seed 0 '
        '--output_static_model_name_or_path minishlab/potion-base-2M'
    )
    values = flag_values(args)
    assert values['static_model_name_or_path'] == 'data/static_tables/potion-base-8M-normperm20-s0'
    assert values['output_static_model_name_or_path'] == 'minishlab/potion-base-2M'
    assert (values['input_lr_multiplier'], values['data_seed'], values['seed']) == ('4', '1', '0')


def test_the_analyses_of_a_run_join_its_row_and_one_that_does_not_apply_adds_nothing(tmp_path: Path) -> None:
    outputs = tmp_path / 'root' / 'outputs'
    make_run(outputs, 'p1_S0', tmp_path)
    out = outputs / 'p1_S0'
    tokens = {'analysis': 'tokens', 'applies': True, 'metrics': {'unk_share': 0.01, 'ce_rank1-10': 2.5}}
    (out / 'analysis_tokens.json').write_text(json.dumps(tokens | {'conditions': {}}))
    table = {'analysis': 'table', 'applies': False, 'metrics': {}, 'conditions': {}}
    (out / 'analysis_table.json').write_text(json.dumps(table))

    [row] = list(csv.DictReader(export(tmp_path / 'root', tmp_path / 'paper', 't').open()))

    assert (row['tokens/unk_share'], row['tokens/ce_rank1-10']) == ('0.01', '2.5')
    assert not any(column.startswith('table/') for column in row)


def test_the_conditions_of_an_analysis_join_its_metrics(tmp_path: Path) -> None:
    outputs = tmp_path / 'root' / 'outputs'
    for name, cpu in (('p1_S0', 'AMD EPYC 7313P'), ('p1_S1', 'Intel Xeon')):
        make_run(outputs, name, tmp_path)
        latency = {
            'analysis': 'latency',
            'applies': True,
            'metrics': {'fp32_t1_ctx1-64_ms_per_token': 1.0},
            'conditions': {'cpu': cpu, 'usable_cpus': 4, 'threads': [1, 4], 'step_time': 'call'},
        }
        (outputs / name / 'analysis_latency.json').write_text(json.dumps(latency))

    rows = list(csv.DictReader(export(tmp_path / 'root', tmp_path / 'paper', 't').open()))

    assert {row['latency/conditions/cpu'] for row in rows} == {'AMD EPYC 7313P', 'Intel Xeon'}
    assert {(row['latency/conditions/step_time'], row['latency/conditions/threads']) for row in rows} == {
        ('call', '[1, 4]')
    }
