"""`restore_case`: `postprocess` hook restoring capitalization to completions from lower-casing tokenizers.

Requires the `truecase` extra (`pip install 'staticlm[truecase]'`). Loads the statistical truecaser model lazily on
first use (or when `staticlm serve` validates `--postprocess staticlm.truecasing:restore_case`).
"""

import functools
import re
from typing import Any

TRUECASE_INSTALL = "staticlm.truecasing needs the truecase package: pip install 'staticlm[truecase]'"

try:
    from truecase import TrueCaser
except ImportError as error:
    raise ImportError(TRUECASE_INSTALL) from error


@functools.cache
def _caser() -> Any:
    try:
        caser = TrueCaser()
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f'the truecase package has no model file ({error.filename}); reinstall it: '
            "pip install --force-reinstall 'staticlm[truecase]'"
        ) from error
    # restore_case capitalizes sentence starts itself: TrueCaser's str.capitalize lowers the rest of the word
    # ('USA' -> 'Usa'), and the first token it sees is not a sentence start when the prompt runs on.
    caser.first_token_case = lambda token: token
    return caser


_TOKEN = re.compile(r'\w+|[^\w\s]')
_SENTENCE_ENDS = frozenset('.!?')
_ABBREVIATIONS = frozenset({'mr.', 'mrs.', 'ms.', 'dr.', 'prof.', 'sr.', 'jr.', 'vs.', 'etc.', 'e.g.', 'i.e.', 'u.s.'})
_ABBREVIATION_TOKENS = tuple(tuple(_TOKEN.findall(abbr)) for abbr in sorted(_ABBREVIATIONS))


def _is_abbreviation_dot(tokens: list[str], index: int) -> bool:
    """Whether `tokens[index]` (`'.'`) belongs to one of `_ABBREVIATIONS`."""
    lowered = [token.lower() for token in tokens]
    for abbr in _ABBREVIATION_TOKENS:
        n = len(abbr)
        for pos, part in enumerate(abbr):
            if (
                part == '.'
                and 0 <= index - pos <= len(lowered) - n
                and tuple(lowered[index - pos : index - pos + n]) == abbr
            ):
                return True
    return False


def _is_sentence_end(tokens: list[str], index: int) -> bool:
    token = tokens[index]
    if token not in _SENTENCE_ENDS:
        return False
    if token == '.':
        # WordPiece decodes 2.0 as '2. 0': a full stop between numbers does not end a sentence.
        if 0 < index < len(tokens) - 1 and tokens[index - 1].isdigit() and tokens[index + 1].isdigit():
            return False
        if _is_abbreviation_dot(tokens, index):
            return False
    return True


def restore_case(prompt: str, completion: str) -> str:
    """Restore English capitalization in `completion` as a `postprocess` hook for `StaticLMTextGenerator` or `serve`.

    Applies the statistical truecaser from `truecase` (Lita et al., 2003) sentence by sentence. Capitalizes the first
    alphabetic token of each sentence, treating the start of `completion` as a new sentence only when `prompt` is empty
    or ends a sentence (exempting common abbreviations in `_ABBREVIATIONS` and decimal dots). Preserves whitespace,
    punctuation, and character lengths, and is thread-safe across concurrent calls.
    """
    caser = _caser()
    words = _TOKEN.findall(prompt)
    if not words or _is_sentence_end(words, len(words) - 1):
        context: list[str] = []
    elif words[-1] == '.' and len(words) >= 2:
        context = [t.lower() for t in words[-2:]]
    else:
        context = [words[-1].lower()]
    matches = list(_TOKEN.finditer(completion))
    tokens = [match.group() for match in matches]
    cased: list[str] = []
    start = 0
    ends = [i + 1 for i in range(len(tokens)) if _is_sentence_end(tokens, i)]
    for end in [*ends, len(tokens)]:
        if start == end:
            continue
        sentence = context + tokens[start:end]
        best = caser.get_true_case_from_tokens(sentence, out_of_vocabulary_token_option='as-is')[len(context) :]
        if not context:
            first = next((i for i, token in enumerate(best) if any(c.isalpha() for c in token)), None)
            if first is not None:
                best[first] = best[first][:1].upper() + best[first][1:]
        cased += best
        context, start = [], end
    text = list(completion)
    for match, new in zip(matches, cased, strict=True):
        # Only the case changes; a casing of another length (a rare Unicode one) is left out.
        if len(new) == len(match.group()) and new.lower() == match.group().lower():
            text[match.start() : match.end()] = new
    return ''.join(text)
