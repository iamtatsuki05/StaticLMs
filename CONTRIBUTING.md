# Contributing

## Set up

```bash
git clone https://github.com/iamtatsuki05/staticlm.git
cd staticlm
uv sync
```

Python 3.12 or later and [uv](https://docs.astral.sh/uv/) are required.

## Check a change

```bash
uv run tox                  # ruff check, ruff format --check, mypy, mypy on research/ (lint-research), pytest -n auto, docs build
uv run ruff format .        # format
sh scripts/build_docs.sh    # docs only, into docs/_build/html
```

CI runs the same tox environments, one job each: `py` on Python 3.12, 3.13, 3.14 and 3.15, and `lint`, `lint-research` and `docs` on 3.12. `uv run tox -e lint` runs one of them locally. The sdist leaves `research/` out, so check it with `uv run tox -e py,lint,docs`.

The docs build fails on any Sphinx warning. A change to a research model (`research/staticlm_research`) must keep the match with the preliminary prototype within 1e-5 (`research/tests/test_prelim_parity.py`, and `research/tools/check_prelim_parity.py` when the prototype is at hand; see `research/README.md`).

The DeepSpeed tests need Linux, two CUDA GPUs and the `distributed` extra, and are skipped elsewhere.

## Pull requests

- One pull request per change that makes sense on its own and passes `uv run tox`.
- Title in the form `type(scope): subject`, for example `fix(eval): keep one-window intervals`.
- In the description, say why, what changed, how you checked it (commands and numbers), and what you did not check.
- Update the English and Japanese docs together (`docs/en/` and `docs/ja/`, `README.md` and `README_JA.md`).
- Add an entry under the next version in `CHANGELOG.md`.
