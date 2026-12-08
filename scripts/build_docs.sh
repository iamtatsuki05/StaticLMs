#!/bin/sh
# Build the documentation into docs/_build/html: the English site in en/, the Japanese site in ja/, and an index.html
# that sends the site's root to en/. Each language is its own Sphinx project with the shared docs/conf.py, so that
# each has its own <html lang>, search index and previous / next links.
set -eu
cd "$(dirname "$0")/.."
# $0 can resolve to the wrong directory (for example when the script is read from stdin), so check that this is
# the repository root before deleting anything.
if [ ! -f docs/conf.py ] || [ ! -d src/staticlms ]; then
    echo "build_docs.sh: $(pwd) is not the staticlms repository root" >&2
    exit 1
fi
rm -rf docs/_build/html
for language in en ja; do
    uv run --group docs sphinx-build -b html --fail-on-warning --nitpicky -c docs -D language="$language" \
        "docs/$language" "docs/_build/html/$language"
done
# The pages draw the diagrams with raw <picture> HTML, whose paths Sphinx does not rewrite. They point at
# docs/_static from the Markdown file, which on the site is _static at the root, next to en/ and ja/.
mkdir -p docs/_build/html/_static/brand/diagrams
cp docs/_static/brand/diagrams/*.svg docs/_build/html/_static/brand/diagrams/
cat > docs/_build/html/index.html <<'EOF'
<!doctype html>
<meta charset="utf-8">
<meta http-equiv="refresh" content="0; url=en/">
<title>StaticLMs</title>
<a href="en/">StaticLMs documentation</a>
EOF
echo "docs built at docs/_build/html/en/index.html and docs/_build/html/ja/index.html"
