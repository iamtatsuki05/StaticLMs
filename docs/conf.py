"""Sphinx configuration for the staticlm documentation site.

scripts/build_docs.sh regenerates docs/api/ from src/staticlm with sphinx-apidoc and then builds this
directory; the Markdown guides here and in docs/ja/ are read by myst-parser as they are.
"""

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
# Render `Attributes:` sections as a field list. As attribute entries they would repeat the dataclass and
# pydantic fields autodoc already lists, and Sphinx warns about each duplicate.
napoleon_use_ivar = True

# The docstrings mark names and values with single backticks; render them as inline code, not reST's default
# italic title reference.
default_role = 'code'

myst_heading_anchors = 3

exclude_patterns = ['_build']

html_theme = 'furo'
html_title = 'staticlm'
html_theme_options = {
    'source_repository': 'https://github.com/iamtatsuki05/staticlm',
    'source_branch': 'main',
    'source_directory': 'docs/',
}
