from enum import StrEnum
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file


class TableSource(StrEnum):
    """Where a static table is read from."""

    NPY = 'npy'
    MODEL2VEC = 'model2vec'


def resolve_model_file(repo_or_dir: str, filename: str) -> Path:
    """Return a file of a model given either a local directory or a Hugging Face Hub repository id.

    Args:
        repo_or_dir: Local directory, or Hub repository such as `minishlab/potion-base-8M`.
        filename: File inside it.

    Returns:
        Local path to the file, downloaded if needed.
    """
    local = Path(repo_or_dir)
    if local.is_dir():
        return local / filename
    return Path(hf_hub_download(repo_or_dir, filename))


def load_model2vec_table(repo_or_dir: str) -> np.ndarray:
    """Read the embedding matrix of a model2vec model.

    Args:
        repo_or_dir: Local directory or Hub repository holding `model.safetensors`.

    Returns:
        `(V, D)` float32 matrix.
    """
    return load_file(resolve_model_file(repo_or_dir, 'model.safetensors'))['embeddings'].astype(np.float32)


def load_static_table(source: str, path: str | Path, random_seed: int | None = None) -> torch.Tensor:
    """Load a static table and scale it so that the median row norm is 1.

    Args:
        source: A `TableSource` value.
        path: `.npy` file for `npy`; local directory or Hub repository id for `model2vec`.
        random_seed: If set, replace the values with standard normal noise of the same shape,
            drawn from this seed. This is the random-table control.

    Returns:
        `(V, D)` float32 table.
    """
    match TableSource(source):
        case TableSource.NPY:
            table = torch.from_numpy(np.load(path)).float()
        case TableSource.MODEL2VEC:
            table = torch.from_numpy(load_model2vec_table(str(path)))
    if random_seed is not None:
        table = torch.randn(table.shape, generator=torch.Generator().manual_seed(random_seed))
    return table / table.norm(dim=1).median()
