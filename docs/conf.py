"""Sphinx configuration shared by the English (docs/en) and Japanese (docs/ja) sites.

scripts/build_docs.sh builds each directory as its own project with this file (`-c docs`) and `-D language=en` or
`ja`, so that each site has its own `<html lang>`, search index and previous / next links. The API pages are
written by hand in docs/en/api/; the Japanese site links to them.
"""

import dataclasses
import inspect
import json
import sys
from pathlib import Path
from typing import Any

from sphinx.application import Sphinx
from sphinx.config import Config
from sphinx.errors import ConfigError
from sphinx.pycode import ModuleAnalyzer

project = 'StaticLMs'
author = 'The StaticLMs authors'
copyright = '2026, The StaticLMs authors'

# No intersphinx: it downloads inventories at build time, and with --fail-on-warning a network
# failure would fail an otherwise good build.
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'myst_parser',
]

autodoc_member_order = 'bysource'
# The docstrings state each argument's type in the Hugging Face form, as transformers' docs show them.
autodoc_typehints = 'none'
# Without this, every undocumented `forward` shows torch's generic `nn.Module.forward` text.
autodoc_inherit_docstrings = False

# The docstrings mark names and values with single backticks; render them as inline code, not reST's default
# italic title reference.
default_role = 'code'

myst_heading_anchors = 3
# The API pages head each name with a heading; without this, the page's contents would repeat every object and member.
toc_object_entries = False

html_theme = 'furo'
html_title = 'StaticLMs'
html_static_path = ['_static']
html_css_files = ['brand.css']
templates_path = ['_templates']
html_favicon = '_static/brand/favicon/favicon.svg'


def _furo_colours(c: dict[str, str]) -> dict[str, str]:
    """furo's variables in the brand tokens. The accent is a graphic colour only; text and links take `link`."""
    admonitions = {
        'note': 'note',
        'seealso': 'note',
        'important': 'note',
        'tip': 'tip',
        'hint': 'tip',
        'warning': 'warning',
        'caution': 'warning',
        'attention': 'warning',
        'danger': 'danger',
        'error': 'danger',
    }
    variables = {
        'color-brand-primary': c['link'],
        'color-brand-content': c['link'],
        'color-brand-visited': c['link'],
        'color-foreground-primary': c['fg'],
        'color-foreground-secondary': c['muted'],
        'color-background-primary': c['page'],
        'color-background-secondary': c['surface'],
        'color-background-border': c['line'],
        'color-sidebar-link-text--top-level': c['fg'],
        'color-highlight-on-target': f'color-mix(in srgb, {c["accent"]} 12%, {c["page"]})',
        'color-code-background': c['code_bg'],
        'color-code-foreground': c['fg'],
        'color-inline-code-background': c['code_bg'],
        'slm-accent': c['accent'],
    }
    for name, role in admonitions.items():
        variables[f'color-admonition-title--{name}'] = c[role]
        variables[f'color-admonition-title-background--{name}'] = f'color-mix(in srgb, {c[role]} 9%, {c["page"]})'
    return variables


# One palette for the docs, the README images and the diagrams: tools/brand/build.py writes tokens.json from it.
_tokens = json.loads((Path(__file__).parent / '_static/brand/tokens/tokens.json').read_text())
html_theme_options = {
    'source_repository': 'https://github.com/iamtatsuki05/StaticLMs',
    'source_branch': 'main',
    'source_directory': 'docs/',
    'light_logo': 'brand/logo/lockup-light.svg',
    'dark_logo': 'brand/logo/lockup-dark.svg',
    'sidebar_hide_name': True,
    'light_css_variables': {
        **_furo_colours(_tokens['color']['light']),
        'font-stack': _tokens['font']['sans'],
        'font-stack--headings': _tokens['font']['sans'],
        'font-stack--monospace': _tokens['font']['mono'],
    },
    'dark_css_variables': _furo_colours(_tokens['color']['dark']),
}


def _own_fields(
    app: Sphinx, what: str, name: str, obj: Any, options: Any, signature: str | None, return_annotation: str | None
) -> tuple[str, str | None] | None:
    # A config or training-arguments dataclass also takes every field of its transformers base, which transformers'
    # docs describe: the signature shows the fields staticlms declares, then **kwargs for the rest.
    if what != 'class' or not dataclasses.is_dataclass(obj):
        return None
    own = {
        field
        for cls in obj.__mro__
        if cls.__module__.startswith('staticlms.')
        for field in inspect.get_annotations(cls)
    }
    parameters = inspect.signature(obj).parameters.values()
    if all(parameter.name in own for parameter in parameters):
        return None
    shown = [
        p.replace(kind=inspect.Parameter.KEYWORD_ONLY, annotation=inspect.Parameter.empty)
        for p in parameters
        if p.name in own
    ]
    kwargs = inspect.Parameter('kwargs', inspect.Parameter.VAR_KEYWORD)
    return str(inspect.Signature([*shown, kwargs])), return_annotation


def _reexported_data_docstring(app: Sphinx, what: str, name: str, obj: Any, options: Any, lines: list[str]) -> None:
    # autodoc reads a variable's docstring in the module the directive names, and `staticlms` only re-exports its
    # registries: read the docstring in the module that assigns the variable.
    if what != 'data':
        return
    attribute = name.rpartition('.')[2]
    for module in sorted(module for module in sys.modules if module.startswith('staticlms.')):
        docstring = ModuleAnalyzer.for_module(module).find_attr_docs().get(('', attribute))
        if docstring and getattr(sys.modules[module], attribute, None) is obj:
            lines[:] = list(docstring)
            return


LANGUAGES = {'en': 'English', 'ja': '日本語'}


def _language_site(app: Sphinx, config: Config) -> None:
    # The two sites share page paths, so the language switch links to the same path in the other site, or to its
    # top page when it has no such page (docs/ja has no api/).
    if config.language != Path(app.srcdir).name or config.language not in LANGUAGES:
        raise ConfigError(
            f'build docs/<language> with -D language=<language>, one of {sorted(LANGUAGES)}; got language '
            f'{config.language!r} for {app.srcdir}'
        )
    other = next(language for language in LANGUAGES if language != config.language)
    other_dir = Path(app.srcdir).parent / other
    config.html_theme_options['source_directory'] = f'docs/{config.language}/'
    # furo draws its announcement bar, which _templates/page.html fills with the switch, only when this is set.
    config.html_theme_options['announcement'] = LANGUAGES[other]
    config.html_context['languages'] = LANGUAGES
    # Sphinx writes a search page and an index in each site.
    config.html_context['other_pages'] = {'search', 'genindex'} | {
        path.relative_to(other_dir).with_suffix('').as_posix() for path in other_dir.rglob('*.md')
    }


def setup(app: Sphinx) -> None:
    app.connect('config-inited', _language_site)
    app.connect('autodoc-process-signature', _own_fields)
    app.connect('autodoc-process-docstring', _reexported_data_docstring)
