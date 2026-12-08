import copy
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from staticlms import StaticLMConfig, StaticLMForCausalLM
from staticlms_research import ReScanConfig, ReScanDecoder
from staticlms_research.train import build_trainer, check_autotp
from staticlms_research.training_args import ResearchTrainingArguments
from tests.cli.conftest import Parse
from tests.text_configs import SMALL_GPT2
from tests.text_data import FIRST_WORD_ID, write_text

from research_distributed_worker import run_research_workers  # isort: skip

CONFIG_DIR = Path(__file__).parents[1] / 'config'
AUTOTP = {
    'zero_optimization': {'stage': 0, 'stage3_gather_16bit_weights_on_model_save': True},
    'tensor_parallel': {'autotp_size': 2},
}


@pytest.mark.parametrize(
    ('world_size', 'deepspeed', 'expected'),
    [(None, None, 1), ('4', None, 1), ('2', AUTOTP, 2)],
    ids=['single process', 'torchrun x4', 'AutoTP over both processes'],
)
def test_autotp_ranks_read_one_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    world_size: str | None,
    deepspeed: dict[str, Any] | None,
    expected: int,
) -> None:
    monkeypatch.delenv('WORLD_SIZE', raising=False)
    args = ResearchTrainingArguments(output_dir=str(tmp_path), use_cpu=True)
    # Set after the arguments exist: a WORLD_SIZE above 1 at construction would make accelerate initialize
    # torch.distributed for the rest of the process, and a deepspeed setting would need DeepSpeed installed.
    if world_size is not None:
        monkeypatch.setenv('WORLD_SIZE', world_size)
    args.deepspeed = deepspeed
    assert args.tensor_parallel_size() == expected


@pytest.mark.parametrize(
    ('model', 'message'),
    [
        ({'backbone': 'gru'}, "backbone='gru'"),
        ({'num_hidden_layers': 0}, 'num_hidden_layers=0'),
        ({'num_attention_heads': 3, 'hidden_size': 48}, r'num_attention_heads \(3\)'),
    ],
    ids=['recurrent', 'zero layers', 'heads not divisible'],
)
def test_autotp_rejects_models_it_cannot_split(model: dict[str, Any], message: str) -> None:
    decoder = ReScanDecoder(ReScanConfig(**{'vocab_size': 40, 'embedding_size': 8, 'hidden_size': 32} | model))
    check_autotp(decoder, None)
    with pytest.raises(ValueError, match=message):
        check_autotp(decoder, AUTOTP)


def test_autotp_is_refused_for_the_language_models() -> None:
    model = StaticLMForCausalLM(StaticLMConfig(vocab_size=40, embedding_size=8, text_config=SMALL_GPT2))
    with pytest.raises(ValueError, match="only been checked with the rescan decoder, not model_type='static_lm'"):
        check_autotp(model, AUTOTP)


@pytest.mark.parametrize('gather', [None, 'auto', False])
def test_autotp_without_weight_gathering_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gather: str | bool | None
) -> None:
    monkeypatch.setenv('WORLD_SIZE', '2')
    zero: dict[str, Any] = {'stage': 0}
    if gather is not None:  # "auto" would be filled in as false
        zero['stage3_gather_16bit_weights_on_model_save'] = gather
    deepspeed = {'tensor_parallel': {'autotp_size': 2}, 'zero_optimization': zero}
    with pytest.raises(ValueError, match='stage3_gather_16bit_weights_on_model_save'):
        ResearchTrainingArguments(output_dir=str(tmp_path), use_cpu=True, deepspeed=deepspeed)


@pytest.mark.parametrize(('world_size', 'autotp_size'), [('4', 2), ('1', 2), ('2', 0)])
def test_autotp_must_span_every_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, world_size: str, autotp_size: int
) -> None:
    # accelerate puts all processes in one tensor-parallel group, so 2-way AutoTP on 4 processes would repeat batches.
    monkeypatch.setenv('WORLD_SIZE', world_size)
    deepspeed = {**AUTOTP, 'tensor_parallel': {'autotp_size': autotp_size}}
    with pytest.raises(ValueError, match='autotp_size'):
        ResearchTrainingArguments(output_dir=str(tmp_path), use_cpu=True, deepspeed=deepspeed)


def test_autotp_config_splits_every_transformer_linear_layer() -> None:
    specs = json.loads((CONFIG_DIR / 'train/ds_config/ds_zero0_tp.json').read_text())['tensor_parallel'][
        'partition_config'
    ]
    model = ReScanDecoder(ReScanConfig(vocab_size=40, embedding_size=8, hidden_size=32, num_hidden_layers=2))
    split: dict[str, str] = {}
    for name, _ in model.named_parameters():
        matches = [
            spec['partition_type'] for spec in specs['layer_specs'] if any(re.match(p, name) for p in spec['patterns'])
        ]
        assert len(matches) <= 1, name
        if matches:
            split[name] = matches[0]
    expected: dict[str, str] = {}
    for layer in range(2):
        prefix = f'backbone.layers.{layer}'
        expected |= {
            f'{prefix}.attn.qkv.weight': 'column',
            f'{prefix}.attn.out.weight': 'row',
            f'{prefix}.mlp.0.weight': 'column',
            f'{prefix}.mlp.2.weight': 'row',
        }
    assert split == expected
    # vocab_parallel_lm_head only takes an nn.Linear whose name ends in lm_head or embed_out.
    assert type(model.lm_head).__name__ == 'Linear'
    assert model.get_input_embeddings() is model.token_embedding


@pytest.mark.parametrize('dispatch_batches', [True, False], ids=['rank 0 reads', 'every rank reads'])
def test_ddp_splits_the_global_batch_without_duplicates(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatch_batches: bool
) -> None:
    # Distinct blocks: random words, so equal ids mean the same block was read twice.
    write_text(Path(train_config['train_file']), np.random.default_rng(1).integers(FIRST_WORD_ID, 40, (200, 100)))
    del train_config['per_device_train_batch_size']
    train_config.update(
        global_batch_size=16,
        max_steps=4,
        logging_steps=1,
        accelerator_config={'dispatch_batches': dispatch_batches},
    )
    del train_config['validation_file']

    monkeypatch.delenv('WORLD_SIZE', raising=False)
    single = build_trainer(parse(copy.deepcopy(train_config)))
    reference = []
    for batch in single.get_train_dataloader():
        reference.append(batch['input_ids'].tolist())
        if len(reference) == 3:
            break
    single.train()
    single_losses = [entry['loss'] for entry in single.state.log_history if 'loss' in entry]

    ranks = run_research_workers(train_config, tmp_path, nproc=2, num_batches=3)

    assert [rank['per_device_train_batch_size'] for rank in ranks] == [8, 8]
    for step, global_batch in enumerate(reference):
        first, second = ranks[0]['batches'][step], ranks[1]['batches'][step]
        assert not {tuple(w) for w in first} & {tuple(w) for w in second}
        assert first + second == global_batch
    losses = [entry['loss'] for entry in ranks[0]['log_history'] if 'loss' in entry]
    assert losses == pytest.approx(single_losses, abs=1e-5)
