from pathlib import Path
from typing import Any

import numpy as np
import pytest

V, D = 40, 8


@pytest.fixture
def train_config(tmp_path: Path) -> dict[str, Any]:
    """A tiny CPU run: a repeating token pattern the decoder can learn in a few dozen steps."""
    rng = np.random.default_rng(0)
    np.save(tmp_path / 'table.npy', rng.standard_normal((V, D)).astype(np.float32))
    np.tile(np.arange(V, dtype=np.uint16), 200).tofile(tmp_path / 'train.bin')
    np.tile(np.arange(V, dtype=np.uint16), 5).tofile(tmp_path / 'valid.bin')
    return {
        'model': {
            'architecture': 'rescan',
            'hidden_size': 32,
            'num_hidden_layers': 1,
            'max_position_embeddings': 8,
            'conditioning': 'residual',
        },
        'table': {'source': 'npy', 'path': str(tmp_path / 'table.npy')},
        'data': {'train_file': str(tmp_path / 'train.bin'), 'eval_file': str(tmp_path / 'valid.bin')},
        'training': {
            'output_dir': str(tmp_path / 'out'),
            'max_steps': 40,
            'per_device_train_batch_size': 16,
            'learning_rate': 3e-3,
            'warmup_steps': 4,
            'custom_lr_scheduler': 'prelim_cosine',
            'decay_all_parameters': True,
            'logging_steps': 5,
            'save_strategy': 'no',
            'report_to': 'none',
            'use_cpu': True,
            'seed': 0,
        },
    }
