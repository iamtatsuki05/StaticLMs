from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file


def load_static_table(
    model_name_or_path: str | Path, revision: str | None = None, random_seed: int | None = None
) -> torch.Tensor:
    """Load the embedding matrix of a model2vec model and scale it so that the median row norm is 1.

    Args:
        model_name_or_path: Local directory or Hub repository (such as `minishlab/potion-base-8M`) holding
            `model.safetensors`.
        revision: Branch, tag or commit of the Hub repository. `None` reads the default branch.
        random_seed: If set, replace the values with standard normal noise of the same shape,
            drawn from this seed. This is the random-table control.

    Returns:
        `(V, D)` float32 table.

    Raises:
        ValueError: When `revision` is given with a local directory, which has no revisions.
    """
    local = Path(model_name_or_path)
    if local.is_dir():
        if revision is not None:
            raise ValueError(f'{model_name_or_path} is a local directory, so revision={revision!r} cannot apply to it')
        file = local / 'model.safetensors'
    else:
        file = Path(hf_hub_download(str(model_name_or_path), 'model.safetensors', revision=revision))
    table = torch.from_numpy(load_file(file)['embeddings'].astype(np.float32))
    if random_seed is not None:
        table = torch.randn(table.shape, generator=torch.Generator().manual_seed(random_seed))
    return table / table.norm(dim=1).median()
