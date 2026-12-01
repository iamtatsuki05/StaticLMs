"""A word-level tokenizer and text files for the tests: word `w<i>` is token id `i + 5`, after five special tokens."""

from collections.abc import Iterable
from pathlib import Path

from transformers import BertTokenizer

SPECIAL_TOKENS = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']
FIRST_WORD_ID = len(SPECIAL_TOKENS)


def save_tokenizer(directory: Path, vocab_size: int) -> BertTokenizer:
    """Save a `BertTokenizer` over the special tokens and the words `w0`, `w1`, ... to `directory`."""
    vocab = SPECIAL_TOKENS + [f'w{i}' for i in range(vocab_size - FIRST_WORD_ID)]
    tokenizer = BertTokenizer(vocab={token: i for i, token in enumerate(vocab)})
    tokenizer.save_pretrained(directory)
    return tokenizer


def write_text(path: Path, lines: Iterable[Iterable[int]]) -> Path:
    """Write one line of words per sequence of word token ids (each at least `FIRST_WORD_ID`)."""
    path.write_text(''.join(' '.join(f'w{i - FIRST_WORD_ID}' for i in line) + '\n' for line in lines))
    return path
