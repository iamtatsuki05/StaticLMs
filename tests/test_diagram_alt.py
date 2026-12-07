"""Every page that shows a diagram gives it the alt text of `docs/_static/brand/diagrams/ALT.md`, in its language."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALT_FILE = ROOT / 'docs' / '_static' / 'brand' / 'diagrams' / 'ALT.md'
PAGES = sorted(
    [
        ROOT / 'README.md',
        ROOT / 'README_JA.md',
        *(ROOT / 'docs' / 'en').rglob('*.md'),
        *(ROOT / 'docs' / 'ja').rglob('*.md'),
    ]
)
IMAGE = re.compile(r'<img alt="([^"]*)" src="[^"]*diagrams/([a-z]+)-light\.svg"')


def alt_texts() -> dict[tuple[str, str], str]:
    """`(diagram, language)` -> the alt text as an HTML attribute: code spans plain, quotes escaped."""
    texts = {}
    for section in re.split(r'^## ', ALT_FILE.read_text(), flags=re.MULTILINE)[1:]:
        name = section.split('\n', 1)[0].strip()
        for language, text in re.findall(r'^- (en|ja): (.*)$', section, re.MULTILINE):
            texts[name, language] = text.replace('`', '').replace('"', '&quot;')
    return texts


def language(page: Path) -> str:
    return 'ja' if page.name == 'README_JA.md' or 'ja' in page.relative_to(ROOT).parts[:2] else 'en'


@pytest.mark.parametrize('page', PAGES, ids=lambda page: str(page.relative_to(ROOT)))
def test_a_diagram_has_the_alt_text_of_alt_md(page: Path) -> None:
    texts = alt_texts()
    for alt, diagram in IMAGE.findall(page.read_text()):
        assert alt == texts[diagram, language(page)], f'{diagram} in {page.relative_to(ROOT)}'


def test_the_pages_show_every_diagram() -> None:
    shown = {(diagram, language(page)) for page in PAGES for _, diagram in IMAGE.findall(page.read_text())}
    assert shown == set(alt_texts())
