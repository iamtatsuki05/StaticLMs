"""The English API pages are written by hand: each public name must have one autodoc directive there."""

import re
from collections import Counter
from pathlib import Path

import staticlm

API_PAGES = Path(__file__).resolve().parents[1] / 'docs' / 'en' / 'api'
DIRECTIVE = re.compile(r'^\.\. auto\w+:: (\S+)$', re.MULTILINE)


def test_every_public_name_is_documented_once() -> None:
    pages = sorted(API_PAGES.glob('*.md'))
    documented = Counter(name for page in pages for name in DIRECTIVE.findall(page.read_text()))
    assert documented == Counter(f'staticlm.{name}' for name in staticlm.__all__)
