"""Tokenize a text corpus with a model2vec tokenizer and write the static table next to it.

Outputs, in `output_dir`:
    table.npy: `(V, D)` float32 embedding matrix of the static model (not normalized).
    <split>.bin: uint16 token ids of every non-empty line, concatenated in corpus order.
"""

import logging
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer
from transformers import HfArgumentParser
from transformers.hf_argparser import DataClassType

from staticlm.models.static_table import load_model2vec_table, resolve_model_file
from staticlm.train.arguments import read_arguments

logger = logging.getLogger(__name__)

TOKEN_DTYPE = np.uint16


@dataclass
class PrepareArguments:
    """Settings for `prepare`.

    Attributes:
        output_dir: Directory to write `table.npy` and the `.bin` files to.
        static_model: model2vec model (Hub id or local directory) giving the tokenizer and table.
        dataset_name: Name passed to `datasets.load_dataset`.
        dataset_config: Configuration name passed to `datasets.load_dataset`.
        data_files: Optional `data_files` for `datasets.load_dataset`, for local corpora.
        splits: Output file stem -> dataset split.
        text_column: Column holding the text.
        batch_size: Lines per tokenizer call.
        add_special_tokens: Keep the special tokens the tokenizer puts around every text (`[CLS]` and `[SEP]` for
            the potion tokenizers), so that a model sees where a document starts and ends. This is what
            transformers' `run_clm.py` does. `False` writes the text tokens only.
    """

    output_dir: str
    static_model: str = 'minishlab/potion-base-8M'
    dataset_name: str = 'Salesforce/wikitext'
    dataset_config: str | None = 'wikitext-103-raw-v1'
    data_files: dict[str, str] | None = None
    splits: dict[str, str] = field(default_factory=lambda: {'train': 'train', 'valid': 'validation', 'test': 'test'})
    text_column: str = 'text'
    batch_size: int = 20000
    add_special_tokens: bool = False


def tokenize_lines(
    tokenizer: Tokenizer, lines: Iterable[str], batch_size: int, add_special_tokens: bool = False
) -> np.ndarray:
    """Tokenize non-empty lines and concatenate the ids.

    Args:
        tokenizer: Tokenizer with padding and truncation disabled.
        lines: Text lines. Lines that are empty after stripping are skipped.
        batch_size: Lines per `encode_batch` call.
        add_special_tokens: Keep the special tokens the tokenizer adds around each line. Their ids are looked up
            in the vocabulary by name.

    Returns:
        1-D uint16 array of token ids.

    Raises:
        ValueError: A special token the tokenizer adds is not in its vocabulary.
    """
    kept = [line for line in lines if line.strip()]
    chunks = [np.zeros(0, dtype=TOKEN_DTYPE)]
    for start in range(0, len(kept), batch_size):
        for encoding in tokenizer.encode_batch(kept[start : start + batch_size], add_special_tokens=add_special_tokens):
            ids = np.asarray(encoding.ids, dtype=TOKEN_DTYPE)
            # A model2vec tokenizer keeps the post-processor of the model it was distilled from, whose special
            # token ids are those of the old vocabulary (101 and 102 for potion, where [CLS] and [SEP] are 2 and 3).
            for position in np.flatnonzero(encoding.special_tokens_mask):
                token_id = tokenizer.token_to_id(encoding.tokens[position])
                if token_id is None:
                    raise ValueError(f'special token {encoding.tokens[position]!r} is not in the vocabulary')
                ids[position] = token_id
            chunks.append(ids)
    return np.concatenate(chunks)


def prepare(args: PrepareArguments) -> dict[str, int]:
    """Write `table.npy` and one `.bin` file per split.

    Args:
        args: Settings.

    Returns:
        Number of tokens written per split.

    Raises:
        ValueError: If the vocabulary does not fit in uint16 or the table and tokenizer disagree.
    """
    table = load_model2vec_table(args.static_model)
    tokenizer = Tokenizer.from_file(str(resolve_model_file(args.static_model, 'tokenizer.json')))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    if table.shape[0] != tokenizer.get_vocab_size() or table.shape[0] > np.iinfo(TOKEN_DTYPE).max:
        raise ValueError(f'table rows {table.shape[0]} vs vocab {tokenizer.get_vocab_size()} (must match and fit uint16)')

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / 'table.npy', table)
    counts = {}
    for name, split in args.splits.items():
        dataset = load_dataset(args.dataset_name, args.dataset_config, data_files=args.data_files, split=split)
        ids = tokenize_lines(tokenizer, dataset[args.text_column], args.batch_size, args.add_special_tokens)
        ids.tofile(output_dir / f'{name}.bin')
        counts[name] = len(ids)
        logger.info(f'{name}: {len(ids)} tokens')
    return counts


def parse_arguments(argv: list[str]) -> PrepareArguments:
    """Parse `[CONFIG_FILE] [--flag value ...]` into `PrepareArguments`; see `staticlm.train.arguments.read_arguments`.

    `data_files` and `splits` are mappings, so only the config file can set them.
    """
    parser = HfArgumentParser(DataClassType(PrepareArguments))
    (args,) = parser.parse_dict(read_arguments(parser, argv)[1])
    return args


def main(argv: list[str] | None = None) -> None:
    """`staticlm-prepare [CONFIG_FILE] [--flag value ...]`: prepare data from a flat YAML/JSON file plus flags."""
    args = parse_arguments(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logging.getLogger('staticlm').setLevel(logging.INFO)
    prepare(args)
