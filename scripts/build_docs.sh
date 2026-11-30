#!/bin/sh
# Build the documentation site into docs/_build/html.
# sphinx-apidoc rewrites the API reference stubs (docs/api/, gitignored) from src/staticlm on every build, so
# they cannot drift from the code.
set -eu
cd "$(dirname "$0")/.."
uv run --group docs sphinx-apidoc -f -o docs/api src/staticlm
uv run --group docs sphinx-build -b html --fail-on-warning docs docs/_build/html
echo "docs built at docs/_build/html/index.html"
