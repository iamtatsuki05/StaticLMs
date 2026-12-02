"""Sphinx configuration for the staticlm documentation site.

scripts/build_docs.sh regenerates docs/api/ from src/staticlm with sphinx-apidoc and then builds this
directory; the Markdown guides here and in docs/ja/ are read by myst-parser as they are.
"""

import json
from pathlib import Path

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
