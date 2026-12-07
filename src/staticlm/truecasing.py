"""`restore_case`: `postprocess` hook restoring capitalization to completions from lower-casing tokenizers.

Requires the `truecase` extra (`pip install 'staticlm[truecase]'`). Loads the statistical truecaser model lazily on
first use (or when `staticlm serve` validates `--postprocess staticlm.truecasing:restore_case`).
"""

import re
import threading
from typing import Any

TRUECASE_INSTALL = "staticlm.truecasing needs the truecase package: pip install 'staticlm[truecase]'"

try:
    from truecase import TrueCaser
except ImportError as error:
    raise ImportError(TRUECASE_INSTALL) from error

_CASER_LOCK = threading.Lock()
_CASER: Any = None


def _caser() -> Any:
    global _CASER
    if _CASER is not None:
        return _CASER
    with _CASER_LOCK:
        if _CASER is not None:
            return _CASER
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
        _CASER = caser
        return caser


_SENTENCE_ENDS = frozenset('.!?')
_ABBREVIATIONS = frozenset({'mr.', 'mrs.', 'ms.', 'dr.', 'prof.', 'sr.', 'jr.', 'vs.', 'etc.', 'e.g.', 'i.e.', 'u.s.'})
_ABBREVIATION_RE = (
    r'\b(?:'
    + '|'.join(
        r'\s*\.\s*'.join(re.escape(part) for part in abbr[:-1].split('.')) + r'\s*\.'
        for abbr in sorted(_ABBREVIATIONS, key=len, reverse=True)
    )
    + r')'
)
_TOKEN = re.compile(rf'{_ABBREVIATION_RE}|\w+|[^\w\s]', re.IGNORECASE)


def _compact(token: str) -> str:
    return re.sub(r'\s+', '', token)


def _apply_case(raw: str, cased_token: str) -> str:
    raw_compact = _compact(raw)
    if len(cased_token) != len(raw_compact) or cased_token.lower() != raw_compact.lower():
        return raw
    chars = iter(cased_token)
    return ''.join(ch if ch.isspace() else next(chars) for ch in raw)


def _is_sentence_end(tokens: list[str], index: int) -> bool:
    token = tokens[index]
    if token not in _SENTENCE_ENDS:
        return False
    # WordPiece decodes 2.0 as '2. 0': a full stop between numbers does not end a sentence.
    return not (
        token == '.' and 0 < index < len(tokens) - 1 and tokens[index - 1].isdigit() and tokens[index + 1].isdigit()
    )


def restore_case(prompt: str, completion: str) -> str:
    """Restore English capitalization in `completion` as a `postprocess` hook for `StaticLMTextGenerator` or `serve`.

    Applies the statistical truecaser from `truecase` (Lita et al., 2003) sentence by sentence. Capitalizes the first
    alphabetic token of each sentence, treating the start of `completion` as a new sentence only when `prompt` is empty
    or ends a sentence (exempting common abbreviations in `_ABBREVIATIONS` and decimal dots). Preserves whitespace,
    punctuation, and character lengths, and is thread-safe across concurrent calls.
    """
    caser = _caser()
    words = [_compact(match.group()) for match in _TOKEN.finditer(prompt)]
    context: list[str] = [] if not words or _is_sentence_end(words, len(words) - 1) else [words[-1].lower()]
    matches = list(_TOKEN.finditer(completion))
    tokens = [_compact(match.group()) for match in matches]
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
        text[match.start() : match.end()] = _apply_case(match.group(), new)
    return ''.join(text)
