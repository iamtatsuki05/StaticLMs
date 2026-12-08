import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.numpy import load_file

if TYPE_CHECKING:
    from transformers import PreTrainedConfig

    from staticlms.models.static_lm.modeling_static_lm import TableSlot


def file_sha256(path: Path) -> str:
    """Compute the hex SHA-256 digest of `path`."""
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


class StaticModelFile(NamedTuple):
    """Resolved `model.safetensors` path and Hub provenance of a model2vec model."""

    path: Path
    model_id: str | None
    """Hub repository ID, or `None` for a local directory."""
    revision: str | None
    """Resolved commit hash for a Hub repository, or `None` for a local directory."""

    def sha256(self) -> str:
        """Compute the hex SHA-256 digest of `self.path`."""
        return file_sha256(self.path)

    def record(self, config: 'PreTrainedConfig', slot: 'TableSlot') -> None:
        """Write Hub ID, commit hash, and SHA-256 digest into the provenance fields for `slot` on `config`."""
        setattr(config, slot.field('id'), self.model_id)
        setattr(config, slot.field('revision'), self.revision)
        setattr(config, slot.field('sha256'), self.sha256())


def static_model_file(model_name_or_path: str | Path, revision: str | None = None) -> StaticModelFile:
    """Resolve `model.safetensors` of a model2vec model, downloading it from Hugging Face Hub if needed.

    Args:
        model_name_or_path: Local directory or Hub repository ID (such as `minishlab/potion-base-8M`) containing
            `model.safetensors`.
        revision: Hub branch, tag, or commit hash. `None` uses the default branch.

    Raises:
        ValueError: If `revision` is set when `model_name_or_path` is a local directory.
    """
    local = Path(model_name_or_path)
    if local.is_dir():
        if revision is not None:
            raise ValueError(f'{model_name_or_path} is a local directory, so revision={revision!r} cannot apply to it')
        return StaticModelFile(local / 'model.safetensors', None, None)
    model_id = str(model_name_or_path)
    # The download writes refs/<revision> into the cache, which a later offline run resolves the revision with.
    hf_hub_download(model_id, 'model.safetensors', revision=revision)
    cached = hf_hub_download(model_id, 'model.safetensors', revision=revision, dry_run=True, local_files_only=True)
    return StaticModelFile(Path(cached.local_path), model_id, cached.commit_hash)


def static_table_rows(file: Path) -> int:
    """Read the vocabulary row count of a model2vec `model.safetensors` file from its tensor headers."""
    with safe_open(file, 'np') as tensors:
        name = 'mapping' if 'mapping' in tensors.keys() else 'embeddings'  # noqa: SIM118  safe_open is not a mapping
        return int(tensors.get_slice(name).get_shape()[0])


def read_static_table(file: Path, random_seed: int | None = None, rows: int | None = None) -> torch.Tensor:
    """Load token vectors from a model2vec `model.safetensors` file and normalize them to median L2 norm 1.

    Reconstructs per-token vectors as `embeddings[mapping[t]] * weights[t]` when vocabulary quantization (`mapping`)
    or per-token scaling (`weights`) tensors are present.

    Args:
        file: Path to `model.safetensors`.
        random_seed: Replace the loaded vectors with standard normal noise drawn from this seed before median-norm
            scaling.
        rows: Keep the first `rows` vocabulary entries before computing the median norm.

    Returns:
        `(V, D)` float32 tensor with one row per token ID.

    Raises:
        ValueError: If the file contains unexpected tensor keys, invalid `mapping` or `weights` shapes/dtypes, or
            fewer than `rows` entries.
    """
    tensors = load_file(file)
    others = sorted(tensors.keys() - {'embeddings', 'weights', 'mapping'})
    if others:
        raise ValueError(
            f'{file} holds {others}, which StaticLMs does not read; it reads a model2vec table from embeddings, '
            'weights and mapping'
        )
    vectors = tensors['embeddings'].astype(np.float32)
    mapping = tensors.get('mapping')
    if mapping is not None:
        if mapping.ndim != 1 or mapping.dtype.kind not in 'iu' or ((mapping < 0) | (mapping >= len(vectors))).any():
            raise ValueError(
                f'mapping in {file} must give each token a row of the {len(vectors)} embeddings, got {mapping.dtype} of '
                f'shape {mapping.shape}'
            )
        vectors = vectors[mapping]
    weights = tensors.get('weights')
    if weights is not None:
        if weights.shape != (len(vectors),) or weights.dtype.kind != 'f':
            raise ValueError(
                f'weights in {file} must give each of the {len(vectors)} tokens a float weight, got {weights.dtype} of '
                f'shape {weights.shape}'
            )
        vectors *= weights.astype(np.float32)[:, None]  # vectors is a copy: astype and indexing copy
    if rows is not None:
        if rows > len(vectors):
            raise ValueError(f'{file} has {len(vectors)} rows, fewer than the {rows} asked for')
        vectors = vectors[:rows]
    table = torch.from_numpy(vectors)
    if random_seed is not None:
        table = torch.randn(table.shape, generator=torch.Generator().manual_seed(random_seed))
    return table.div_(table.norm(dim=1).median())


def load_static_table(
    model_name_or_path: str | Path, revision: str | None = None, random_seed: int | None = None
) -> torch.Tensor:
    """Load a model2vec token embedding table and scale it so the median row L2 norm is 1.

    Expands model2vec vocabulary quantization (`mapping`) and per-token weights (`weights`) into one float32 vector per
    token ID (`embeddings[mapping[t]] * weights[t]`), then divides all rows by the median row norm.

    Args:
        model_name_or_path (`str` or `os.PathLike`):
            Local directory or Hugging Face Hub repository ID (such as `minishlab/potion-base-8M`) containing
            `model.safetensors`.
        revision (`str`, *optional*):
            Hub branch, tag, or commit hash. `None` reads the default branch.
        random_seed (`int`, *optional*):
            Replace the loaded vectors with standard normal noise of the same shape drawn from this seed before
            median-norm scaling, for random-table baseline experiments.

    Returns:
        `torch.Tensor`: `(V, D)` float32 tensor with one row per token ID.

    Raises:
        ValueError: If `revision` is passed with a local directory, or if `model.safetensors` contains invalid tensor
            keys, shapes, or dtypes.
    """
    return read_static_table(static_model_file(model_name_or_path, revision).path, random_seed)
