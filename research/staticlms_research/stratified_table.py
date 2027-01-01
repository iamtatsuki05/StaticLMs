"""Write a static model whose rows are permuted only among tokens of similar row length: the norm-stratified control
of the scaling paper (E3).

The tokens are sorted by the length of their row (scaled as the model reads it, median length 1; ties by id) and cut
into `--bins` strata of equal token count (`numpy.array_split`: the first strata take one token more when the count
does not divide). Within each stratum, the rows are shuffled among its tokens with `--seed`: token `t` reads the row of
token `permutation[t]`, a token of its own stratum. So every token keeps a row of about its own length, as the uniform
shuffle does not. A random shuffle can leave some rows in place.

Use `--derange_non_special` instead of `--bins` to shuffle across all ordinary token IDs, regardless of row length.
Special tokens in `tokenizer.json` keep their rows. Every other ID gets a different row index.

The output is a model2vec directory: the static model's files, with `model.safetensors` holding the permuted rows as
`embeddings`, plus `stratified_table.json` (the source, its commit and SHA-256, the bins, the seed and the
permutation). `staticlms train --static_model_name_or_path OUTPUT_DIR` reads it like any static model, and the model
saves the permuted table with its weights.

Usage:
    PYTHONPATH=src:research python -m staticlms_research.stratified_table --static_model minishlab/potion-base-8M \
        --revision <commit> --bins 20 --seed 0 OUTPUT_DIR
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from safetensors.numpy import save_file
from tokenizers import Tokenizer

from staticlms.static_table import file_sha256, read_static_table, static_model_file


def stratified_permutation(lengths: np.ndarray, bins: int, seed: int) -> np.ndarray:
    """`permutation[t]`: the token whose row token `t` reads, a token of `t`'s stratum of row length.

    Raises:
        ValueError: `bins` is below 1 or above the number of tokens.
    """
    if not 1 <= bins <= len(lengths):
        raise ValueError(f'bins must be between 1 and the {len(lengths)} tokens, got {bins}')
    rng = np.random.default_rng(seed)
    permutation = np.arange(len(lengths))
    for stratum in strata(lengths, bins):
        permutation[stratum] = rng.permutation(stratum)
    return permutation


def strata(lengths: np.ndarray, bins: int) -> list[np.ndarray]:
    """The token ids of each stratum, from the shortest rows to the longest."""
    return np.array_split(np.lexsort((np.arange(len(lengths)), lengths)), bins)


def derangement(size: int, special_ids: list[int], seed: int) -> np.ndarray:
    """Sample a uniform permutation of ordinary token IDs conditioned on moving every one."""
    ids = np.arange(size)
    ordinary = np.delete(ids, special_ids)
    if len(ordinary) < 2:
        raise ValueError('derangement needs at least two ordinary tokens')
    rng = np.random.default_rng(seed)
    while True:
        shuffled = rng.permutation(ordinary)
        if np.all(shuffled != ordinary):
            ids[ordinary] = shuffled
            return ids


def write(static_model: str, revision: str | None, bins: int | None, seed: int, output_dir: Path) -> np.ndarray:
    """Write the permuted static model (a Hub id at `revision`, or a local directory) to `output_dir` and return the
    permutation. With `bins=None`, move every non-special ID instead of stratifying by norm."""
    source = static_model_file(static_model, revision)
    table = read_static_table(source.path).numpy()
    local = Path(static_model)
    snapshot = local if local.is_dir() else Path(snapshot_download(static_model, revision=source.revision))
    if bins is None:
        if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
            raise ValueError('choose a new or empty output directory for the shuffled table')
        path = snapshot / 'tokenizer.json'
        tokenizer = Tokenizer.from_file(str(path))
        if set(tokenizer.get_vocab().values()) != set(range(len(table))):
            raise ValueError('token IDs must match the rows of the static table')
        special_ids = sorted(i for i, token in tokenizer.get_added_tokens_decoder().items() if token.special)
        permutation = derangement(len(table), special_ids, seed)
    else:
        permutation = stratified_permutation(np.linalg.norm(table, axis=1), bins, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    for file in snapshot.iterdir():
        if file.is_file() and file.name != 'model.safetensors':
            shutil.copyfile(file, output_dir / file.name)
    save_file({'embeddings': np.ascontiguousarray(table[permutation])}, str(output_dir / 'model.safetensors'))
    record = {
        # A local directory by its name only: the path is the machine's.
        'static_model': local.name if local.is_dir() else static_model,
        'revision': source.revision,
        'sha256': source.sha256(),
        'bins': bins,
        'seed': seed,
        'permutation': permutation.tolist(),
    }
    if bins is None:
        record.update(special_ids=special_ids, tokenizer_sha256=file_sha256(path))
    (output_dir / 'stratified_table.json').write_text(json.dumps(record) + '\n')
    return permutation


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--static_model', required=True)
    parser.add_argument('--revision', help='The commit of a Hub model; none for a local directory.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--bins', type=int, default=20)
    mode.add_argument(
        '--derange_non_special', action='store_true', help='Move every non-special row across the vocabulary.'
    )
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    bins = None if args.derange_non_special else args.bins
    permutation = write(args.static_model, args.revision, bins, args.seed, args.output_dir)
    moved = int((permutation != np.arange(len(permutation))).sum())
    groups = '' if bins is None else f' in {bins} strata'
    print(f"{len(permutation)} tokens{groups}; {moved} read another token's row")


if __name__ == '__main__':
    main()
