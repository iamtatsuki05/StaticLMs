import csv
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from staticlm import StaticLMForCausalLM
from staticlm_research.export import export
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
    (out / 'run_record.txt').write_text(f'name={name}\ngroup=p1-pilot\nargs={args}\ngpu=NVIDIA A100\ncommit=abc\n')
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
    assert float(row['tokens_per_sec_steady']) == 400.0 and float(row['max_memory_allocated_gib']) == 2.5
    assert (row['dev_ce'], row['dev_tokens'], row['sciq_0shot/acc']) == ('4.2', '5110', '0.3')
    assert row['wandb_run_id'] == 'v10j1' and row['gpu'] == 'NVIDIA A100'
