import hashlib
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file


class StaticModelFile(NamedTuple):
    """The `model.safetensors` of a model2vec model, and where it came from."""

    path: Path
    model_id: str | None
    """The Hub repository, or `None` for a local directory."""
    revision: str | None
    """The commit that the requested Hub revision resolved to, or `None` for a local directory."""

    def sha256(self) -> str:
        """SHA-256 of the file, the digest the Hub shows for it."""
        with self.path.open('rb') as file:
            return hashlib.file_digest(file, 'sha256').hexdigest()


def static_model_file(model_name_or_path: str | Path, revision: str | None = None) -> StaticModelFile:
    """Find the `model.safetensors` of a model2vec model, downloading it from the Hub if needed.

    Args:
        model_name_or_path: Local directory or Hub repository (such as `minishlab/potion-base-8M`) holding
            `model.safetensors`.
        revision: Branch, tag or commit of the Hub repository. `None` reads the default branch.

    Raises:
        ValueError: When `revision` is given with a local directory, which has no revisions.
    """
    local = Path(model_name_or_path)
    if local.is_dir():
        if revision is not None:
            raise ValueError(f'{model_name_or_path} is a local directory, so revision={revision!r} cannot apply to it')
        return StaticModelFile(local / 'model.safetensors', None, None)
    model_id = str(model_name_or_path)
    # The download writes refs/<revision> into the cache, which a later offline run resolves the revision with.
    path = Path(hf_hub_download(model_id, 'model.safetensors', revision=revision))
    # The cache keeps each file under snapshots/<commit>/, so the path names the commit the revision resolved to.
    commit = path.parent.name
    if path.parent.parent.name != 'snapshots' or not re.fullmatch('[0-9a-f]{40}', commit):
        raise ValueError(f'cannot tell the commit of {model_id} from the cached file {path.name} in {commit!r}')
    return StaticModelFile(path, model_id, commit)


def read_static_table(file: Path, random_seed: int | None = None) -> torch.Tensor:
    """Read the embedding matrix of a model2vec `model.safetensors` and scale it so that the median row norm is 1.

    Args:
        file: The `model.safetensors` (`static_model_file(...).path`).
        random_seed: If set, replace the values with standard normal noise of the same shape, drawn from this seed.
            This is the random-table control.

    Returns:
        `(V, D)` float32 table.
    """
    table = torch.from_numpy(load_file(file)['embeddings'].astype(np.float32))
    if random_seed is not None:
        table = torch.randn(table.shape, generator=torch.Generator().manual_seed(random_seed))
    return table / table.norm(dim=1).median()


def load_static_table(
    model_name_or_path: str | Path, revision: str | None = None, random_seed: int | None = None
) -> torch.Tensor:
    """Load the embedding matrix of a model2vec model and scale it so that the median row norm is 1.

    Args:
        model_name_or_path (`str` or `os.PathLike`):
            Local directory or Hub repository (such as `minishlab/potion-base-8M`) holding `model.safetensors`.
        revision (`str`, *optional*):
            Branch, tag or commit of the Hub repository. `None` reads the default branch.
        random_seed (`int`, *optional*):
            If set, replace the values with standard normal noise of the same shape, drawn from this seed. This is the
            random-table control.

    Returns:
        `torch.Tensor`: `(V, D)` float32 table.

    Raises:
        ValueError: When `revision` is given with a local directory, which has no revisions.
    """
    return read_static_table(static_model_file(model_name_or_path, revision).path, random_seed)
