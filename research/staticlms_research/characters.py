"""The characters of the text the post-training evaluation scores, so that runs of different tokenizers compare in bits
per character.

    python -m staticlms_research.characters --tokenizer RUN_DIR --validation_file DEV.parquet --block_size 2048 \
        --max_eval_samples 4033 > characters_potion8m.json

The evaluation (`staticlms eval` or `staticlms_research.evaluate` on a `validation_file`) tokenises the texts, cuts each
batch of tokenised texts into blocks of `block_size`, drops the rest of the batch, keeps the first
`max_eval_samples` blocks, and scores every position of a block but the first. This cuts the same blocks (and checks
that they are the library's, token for token) and adds up the characters of the scored tokens. A token's characters are
those of the original text from the end of the token before it in the same text to its own end, so whitespace counts
towards the token after it and a text's tokens add up to its length up to the end of its last word; a special token
has none. The text that the cut drops, and the first token of each block, are in neither the loss nor the count. For a
run scored on these blocks, with eval.json's mean block cross-entropy `ce` (nats per token):

    bits per character = ce x (block_size - 1) x blocks / (ln 2 x scored_characters)

`staticlms_research.export --characters` adds that column to each run whose tokenizer the file was made with. The
file is read whole, so give the evaluation's own extract (the run roots score `fineweb-007-first3000.parquet`, the
first 3,000 documents of the held-out file); `token_characters` and `text_characters` then describe all of it, the
first a check (equal to the second up to trailing whitespace), `scored_characters` the scored part.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from datasets import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from staticlms.data import DataArguments, first_blocks, load_raw_dataset, tokenize_into_blocks, vocabulary_sha256


def _token_characters(
    tokenizer: PreTrainedTokenizerBase, texts: list[str], add_special_tokens: bool
) -> dict[str, list[list[int]]]:
    encoded = tokenizer(
        texts,
        add_special_tokens=add_special_tokens,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    characters = []
    for offsets, special in zip(encoded['offset_mapping'], encoded['special_tokens_mask'], strict=True):
        end, lengths = 0, []
        for (_, token_end), is_special in zip(offsets, special, strict=True):
            lengths.append(0 if is_special else token_end - end)
            end = end if is_special else token_end
        characters.append(lengths)
    return {'input_ids': encoded['input_ids'], 'characters': characters}


def _blocks(rows: dict[str, list[list[int]]], block_size: int) -> dict[str, list[list[int]]]:
    # `staticlms.data.group_texts`: a batch's tokens joined and cut, the rest of the batch dropped.
    joined = {name: [value for row in rows[name] for value in row] for name in ('input_ids', 'characters')}
    whole = len(joined['input_ids']) // block_size * block_size
    return {
        name: [values[start : start + block_size] for start in range(0, whole, block_size)]
        for name, values in joined.items()
    }


def character_counts(
    tokenizer: PreTrainedTokenizerBase, data_args: DataArguments, block_size: int, count: int | None
) -> dict[str, Any]:
    """The scored blocks of `data_args.validation_file` and the characters of their scored tokens.

    Raises:
        ValueError: The blocks differ from those the library cuts (the evaluation's batching changed).
    """
    raw = load_raw_dataset(data_args, 'validation')
    assert isinstance(raw, Dataset)  # a file read whole: the evaluation's `streaming: false`
    column = 'text' if 'text' in raw.column_names else raw.column_names[0]
    texts = raw.map(
        lambda batch: _token_characters(
            tokenizer, [t for t in batch[column] if t.strip()], data_args.add_special_tokens
        ),
        batched=True,
        remove_columns=raw.column_names,
    )
    blocks = first_blocks(texts.map(lambda rows: _blocks(rows, block_size), batched=True), count)
    library = first_blocks(tokenize_into_blocks(raw, tokenizer, block_size, data_args), count)
    assert isinstance(blocks, Dataset) and isinstance(library, Dataset)
    if blocks['input_ids'] != library['input_ids']:
        raise ValueError('the blocks differ from those staticlms cuts from the file; this count no longer applies')
    every_token = sum(sum(row) for row in texts['characters'])
    return {
        'vocab_sha256': vocabulary_sha256(tokenizer),
        'vocab_size': len(tokenizer),
        'validation_file': Path(str(data_args.validation_file)).name,
        'block_size': block_size,
        'blocks': len(blocks),
        'add_special_tokens': data_args.add_special_tokens,
        'max_eval_samples': count,
        'scored_tokens': len(blocks) * (block_size - 1),
        'scored_characters': sum(sum(row[1:]) for row in blocks['characters']),
        'token_characters': every_token,
        'text_characters': sum(len(text) for text in raw[column] if text.strip()),
    }


def scored_on(evaluation: dict[str, Any], counts: dict[str, Any]) -> bool:
    """Whether a run's `eval.json` (`evaluation`) scored the blocks `counts` describes: cut from the text of a file of
    the same name (not read from token directories, nor packed) into as many blocks of the same size. The count's
    `add_special_tokens` and `max_eval_samples` are a record only: `eval.json` holds neither, so they are not
    compared, and two extracts of one name are not told apart."""
    from_text = all(
        evaluation.get(name) is None for name in ('validation_blocks', 'join_token_blocks', 'packing_strategy')
    )
    return (
        from_text
        and Path(str(evaluation.get('validation_file'))).name == counts['validation_file']
        and (evaluation['block_size'], evaluation['num_blocks']) == (counts['block_size'], counts['blocks'])
    )


def bits_per_character(evaluation: dict[str, Any], counts: dict[str, Any]) -> float:
    """Bits per character of a run's `eval.json` (`evaluation`) on the blocks `counts` describes.

    Raises:
        ValueError: The run was scored on other blocks (`scored_on`).
    """
    if not scored_on(evaluation, counts):
        raise ValueError(
            f'the run scored {evaluation["num_blocks"]} blocks of {evaluation["block_size"]} of '
            f'{evaluation.get("validation_file") or evaluation.get("validation_blocks")}; the count is of '
            f'{counts["blocks"]} blocks of {counts["block_size"]} cut from {counts["validation_file"]}'
        )
    nats = evaluation['metrics']['ce']['mean'] * counts['scored_tokens']
    return float(nats / (math.log(2) * counts['scored_characters']))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--tokenizer', required=True, help="A run directory (its saved tokenizer) or a tokenizer's id."
    )
    parser.add_argument('--revision', help='Branch, tag or commit of a Hub tokenizer.')
    parser.add_argument('--validation_file', required=True, help='The texts the evaluation scores.')
    parser.add_argument('--block_size', type=int, required=True)
    parser.add_argument('--max_eval_samples', type=int, help="The evaluation's max_eval_samples.")
    parser.add_argument('--add_special_tokens', choices=('true', 'false'), default='true')
    args = parser.parse_args(argv)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
    data_args = DataArguments(
        validation_file=args.validation_file,
        add_special_tokens=args.add_special_tokens == 'true',
        block_size=args.block_size,
    )
    json.dump(character_counts(tokenizer, data_args, args.block_size, args.max_eval_samples), sys.stdout, indent=2)
    print()


if __name__ == '__main__':
    main()
