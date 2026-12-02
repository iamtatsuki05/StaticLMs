"""Sphinx configuration for the staticlm documentation site.

scripts/build_docs.sh regenerates docs/api/ from src/staticlm with sphinx-apidoc and then builds this
directory; the Markdown guides here and in docs/ja/ are read by myst-parser as they are.
"""

import dataclasses
import inspect
import json
import typing
from pathlib import Path
from typing import Any

from sphinx.application import Sphinx
from sphinx.util.typing import stringify_annotation

project = 'staticlm'
author = 'The staticlm authors'
copyright = '2026, The staticlm authors'

# No intersphinx: it downloads inventories at build time, and with --fail-on-warning a network
# failure would fail an otherwise good build.
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'myst_parser',
]

autodoc_member_order = 'bysource'
autodoc_typehints = 'description'
# Without this, every undocumented `forward` shows torch's generic `nn.Module.forward` text.
autodoc_inherit_docstrings = False
# Render `Attributes:` sections as a field list. As attribute entries they would repeat the dataclass fields
# autodoc already lists, and Sphinx warns about each duplicate.
napoleon_use_ivar = True

# The docstrings mark names and values with single backticks; render them as inline code, not reST's default
# italic title reference.
default_role = 'code'

myst_heading_anchors = 3

exclude_patterns = ['_build']

html_theme = 'furo'
html_title = 'staticlm'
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
    'source_repository': 'https://github.com/iamtatsuki05/staticlm',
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


def _types_without_field_info(app: Sphinx, what: str, name: str, obj: Any, *args: Any) -> None:
    # The argument dataclasses declare their fields as Annotated[T, Field(description=...)], whose FieldInfo repr
    # autodoc would print as the type of the parameters and the attributes. Show T alone; this changes the classes
    # only in the process that builds the docs, after pydantic has built them.
    if what != 'class' or not dataclasses.is_dataclass(obj) or not hasattr(obj, '__pydantic_fields__'):
        return
    hints = typing.get_type_hints(obj)
    obj.__annotations__ = {field: hints[field] for field in inspect.get_annotations(obj)}
    annotations = app.env.current_document.autodoc_annotations.get(name, {})
    for field, hint in hints.items():
        if field in annotations:
            annotations[field] = stringify_annotation(hint, 'smart')


def setup(app: Sphinx) -> None:
    app.connect('autodoc-process-signature', _types_without_field_info)
