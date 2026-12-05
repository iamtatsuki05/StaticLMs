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

    from staticlm.models.static_lm.modeling_static_lm import TableSlot


def file_sha256(path: Path) -> str:
    """SHA-256 of the file, the digest the Hub shows for it."""
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


class StaticModelFile(NamedTuple):
    """The `model.safetensors` of a model2vec model, and where it came from."""

    path: Path
    model_id: str | None
    """The Hub repository, or `None` for a local directory."""
    revision: str | None
    """The commit that the requested Hub revision resolved to, or `None` for a local directory."""

    def sha256(self) -> str:
        """SHA-256 of the file, the digest the Hub shows for it."""
        return file_sha256(self.path)

    def record(self, config: 'PreTrainedConfig', slot: 'TableSlot') -> None:
        """Write where the file came from into the fields of `config` that record the table of `slot`."""
        setattr(config, slot.field('id'), self.model_id)
        setattr(config, slot.field('revision'), self.revision)
        setattr(config, slot.field('sha256'), self.sha256())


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
    hf_hub_download(model_id, 'model.safetensors', revision=revision)
    cached = hf_hub_download(model_id, 'model.safetensors', revision=revision, dry_run=True, local_files_only=True)
    return StaticModelFile(Path(cached.local_path), model_id, cached.commit_hash)


def static_table_rows(file: Path) -> int:
    """The tokens a model2vec `model.safetensors` has a row for (the length of `mapping` when it has one), read from
    the file's header without its values."""
    with safe_open(file, 'np') as tensors:
        name = 'mapping' if 'mapping' in tensors.keys() else 'embeddings'  # noqa: SIM118  safe_open is not a mapping
        return int(tensors.get_slice(name).get_shape()[0])


def read_static_table(file: Path, random_seed: int | None = None, rows: int | None = None) -> torch.Tensor:
    """Read the token vectors of a model2vec `model.safetensors` and scale them so that the median row norm is 1.

    Row `t` is the vector model2vec gives token `t` alone: `embeddings[mapping[t]] * weights[t]`, where a file without
    `mapping` (model2vec's vocabulary quantization) has one row of `embeddings` per token, and one without `weights`
    weighs every token 1.

    Args:
        file: The `model.safetensors` (`static_model_file(...).path`).
        random_seed: If set, replace the values with standard normal noise of the same shape, drawn from this seed.
            This is the random-table control.
        rows: If set, keep only the first `rows` tokens' rows; the median is that of the rows kept.

    Returns:
        `(V, D)` float32 table, one row per token id.

    Raises:
        ValueError: The file holds a tensor other than `embeddings`, `weights` and `mapping`, or a `mapping` or
            `weights` that does not give each token one row and one weight, or fewer tokens than `rows`.
    """
    tensors = load_file(file)
    others = sorted(tensors.keys() - {'embeddings', 'weights', 'mapping'})
    if others:
        raise ValueError(
            f'{file} holds {others}, which StaticLM does not read; it reads a model2vec table from embeddings, '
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
    """Load the token vectors of a model2vec model and scale them so that the median row norm is 1.

    Row `t` is the vector model2vec gives token `t` alone, with the model's `weights` and vocabulary `mapping` when
    it has them (see `read_static_table`).

    Args:
        model_name_or_path (`str` or `os.PathLike`):
            Local directory or Hub repository (such as `minishlab/potion-base-8M`) holding `model.safetensors`.
        revision (`str`, *optional*):
            Branch, tag or commit of the Hub repository. `None` reads the default branch.
        random_seed (`int`, *optional*):
            If set, replace the values with standard normal noise of the same shape, drawn from this seed. This is the
            random-table control.

    Returns:
        `torch.Tensor`: `(V, D)` float32 table, one row per token id.

    Raises:
        ValueError: When `revision` is given with a local directory, which has no revisions, or the file holds
            tensors `read_static_table` refuses.
    """
    return read_static_table(static_model_file(model_name_or_path, revision).path, random_seed)
