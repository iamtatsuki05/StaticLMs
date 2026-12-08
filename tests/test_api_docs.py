"""The English API pages are written by hand: each public name must have one autodoc directive there."""

import re
from collections import Counter
from pathlib import Path

import staticlms

API_PAGES = Path(__file__).resolve().parents[1] / 'docs' / 'en' / 'api'
# Only directives in an {eval-rst} block are rendered; one in another code block or an HTML comment is not.
EVAL_RST = re.compile(r'^```\{eval-rst\}\n(.*?)^```$', re.MULTILINE | re.DOTALL)
COMMENT = re.compile(r'<!--.*?-->', re.DOTALL)
DIRECTIVE = re.compile(r'^\.\. auto\w+:: (\S+)$', re.MULTILINE)


def test_every_public_name_is_documented_once() -> None:
    blocks = [
        block
        for page in sorted(API_PAGES.glob('*.md'))
        for block in EVAL_RST.findall(COMMENT.sub('', page.read_text()))
    ]
    documented = Counter(name for block in blocks for name in DIRECTIVE.findall(block))
    assert documented == Counter(f'staticlms.{name}' for name in staticlms.__all__)
