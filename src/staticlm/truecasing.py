"""`restore_case`, a `postprocess` that puts back the capital letters a lower-casing tokenizer takes away.

It needs the `truecase` extra (`pip install 'staticlm[truecase]'`). Importing this module loads the truecaser's model
(about 0.9 s and about 520 MB of memory), so that `staticlm serve --postprocess staticlm.truecasing:restore_case`
loads it when it reads its arguments, and a missing package or model stops the start with the argument's name.
"""

import re

TRUECASE_INSTALL = "staticlm.truecasing needs the truecase package: pip install 'staticlm[truecase]'"

try:
    from truecase import TrueCaser
except ImportError as error:
    raise ImportError(TRUECASE_INSTALL) from error

try:
    _CASER = TrueCaser()
except FileNotFoundError as error:
    raise FileNotFoundError(
        f'the truecase package has no model file ({error.filename}); reinstall it: '
        "pip install --force-reinstall 'staticlm[truecase]'"
    ) from error
# restore_case capitalizes sentence starts itself: TrueCaser's str.capitalize lowers the rest of the word ('USA' ->
# 'Usa'), and the first token it sees is not a sentence start when the prompt runs on.
_CASER.first_token_case = lambda token: token

_TOKEN = re.compile(r'\w+|[^\w\s]')
_SENTENCE_ENDS = frozenset('.!?')


def restore_case(prompt: str, completion: str) -> str:
    """Restore the capital letters of an English `completion` that a lower-casing tokenizer took away, as a
    `postprocess` of `StaticLMTextGenerator` or `staticlm serve`.

    Each word takes the casing that the statistical truecaser of the `truecase` package (after Lita et al., 2003,
    with the model the package ships) finds most likely from the words around it. The first word of each sentence
    is capitalized; the first word of the completion only when `prompt` ends a sentence (with `.`, `!` or `?`) or is
    blank, and otherwise the last word of `prompt` is the context of the first sentence. Only the case of letters
    changes: spaces, punctuation and the accents the tokenizer removed stay as they are. Calls from several threads
    at once are safe: they only read the model.
    """
    words = _TOKEN.findall(prompt)
    context = [] if not words or words[-1] in _SENTENCE_ENDS else [words[-1].lower()]
    matches = list(_TOKEN.finditer(completion))
    tokens = [match.group() for match in matches]
    cased: list[str] = []
    start = 0
    ends = [
        i + 1
        for i, token in enumerate(tokens)
        # WordPiece decodes 2.0 as '2. 0': a full stop between numbers does not end a sentence.
        if token in _SENTENCE_ENDS
        and not (token == '.' and 0 < i < len(tokens) - 1 and tokens[i - 1].isdigit() and tokens[i + 1].isdigit())
    ]
    for end in [*ends, len(tokens)]:
        if start == end:
            continue
        sentence = context + tokens[start:end]
        best = _CASER.get_true_case_from_tokens(sentence, out_of_vocabulary_token_option='as-is')[len(context) :]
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
