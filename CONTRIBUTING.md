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

CI runs the same tox environments, one job each: `py` on Python 3.12, 3.13, 3.14 and 3.15, and `lint`, `lint-research` and `docs` on 3.12. `uv run tox -e lint` runs one of them locally. The sdist leaves `research/` out, so check it with `uv run tox -e py,lint,docs`. One more job, `newest-dependencies`, does not use tox or the lock: it installs the built wheel with the `onnx` extra at the newest versions that `pyproject.toml` allows, as a user's install does, and runs `tests/` against it. It can turn red on a new release of a dependency without any change here; that is what it is for, so fix StaticLM (and move the lock) rather than pin the dependency below the release.

The docs build fails on any Sphinx warning. A change to a research model (`research/staticlm_research`) must keep the match with the preliminary prototype within 1e-5 (`research/tests/test_prelim_parity.py`, which reads stored references). The prototype is kept at the tag `archive/prelim-2026-12-04`, not on `main`; `research/README.md` gives the command that runs `research/tools/check_prelim_parity.py` against it and regenerates the references.

The DeepSpeed tests need Linux, two CUDA GPUs and the `distributed` extra, and are skipped elsewhere.

## Pull requests

- One pull request per change that makes sense on its own and passes `uv run tox`.
- Title in the form `type(scope): subject`, for example `fix(eval): keep one-window intervals`.
- In the description, say why, what changed, how you checked it (commands and numbers), and what you did not check.
- Update the English and Japanese docs together (`docs/en/` and `docs/ja/`, `README.md` and `README_JA.md`).
- Add an entry under the next version in `CHANGELOG.md`.

## Docs site and releases

The repository has two publishing workflows. `deploy-pages.yml` publishes the documentation to GitHub Pages and is switched on: the site is at `https://iamtatsuki05.github.io/staticlm/`. `publish-pypi.yml` uploads the package to PyPI and has not run yet. This section lists what is set up by hand before a workflow's first run, and how a release goes after that.

### Before the first PyPI release: the package name

The name `staticlm` was free on PyPI when the project took it (checked 2026-11-30). PyPI reserves a name only at the first upload, so check again before you publish. If the name is taken by then, set another distribution name as `[project].name` in `pyproject.toml`. The import name (`import staticlm`) can stay. The name also appears in `importlib.metadata.version('staticlm')` in `src/staticlm/__init__.py`, in the `pip install` commands of the READMEs, and in the PyPI settings below. `publish-pypi.yml` reads the name from `pyproject.toml`, so the workflow itself needs no change.

### Build and check locally

```bash
sh scripts/build_docs.sh          # en/ and ja/ with sphinx-build --fail-on-warning --nitpicky
uv build                          # dist/*.whl and dist/*.tar.gz
uvx twine check dist/*            # the metadata check PyPI applies
```

`scripts/build_docs.sh` builds `docs/en` and `docs/ja` as two Sphinx projects into `docs/_build/html/en/` and `docs/_build/html/ja/`, copies the diagrams to `docs/_build/html/_static/`, and writes a `docs/_build/html/index.html` that sends the site's root to `en/`. `deploy-pages.yml` runs the same script and publishes `docs/_build/html` as it is. `uv run tox` also builds the docs (the `docs` environment), so a warning fails the same check as a failing test.

### One-time setup

#### GitHub Actions

Both workflows need GitHub Actions to run on this repository. Check the Actions settings and the billing of the account first.

#### GitHub Pages

1. In the repository settings, open **Pages** and set **Source** to **GitHub Actions**. This also creates the `github-pages` environment the workflow deploys to.
2. Run the workflow by hand: on the **Actions** tab, choose **Deploy docs to GitHub Pages** and **Run workflow**, or run `gh workflow run deploy-pages.yml`.
3. The site appears at `https://iamtatsuki05.github.io/staticlm/`, the `Documentation` URL in `pyproject.toml`, which opens the English site at `en/`; the Japanese one is at `ja/`.

The workflow then runs on every push to `main`, so a merge rebuilds the site, and it can still be started by hand.

#### PyPI Trusted Publishing

`publish-pypi.yml` uploads with [Trusted Publishing](https://docs.pypi.org/trusted-publishers/): PyPI trusts this repository's workflow through OIDC, and no API token is stored in GitHub.

1. On PyPI, under [your account's publishing settings](https://pypi.org/manage/account/publishing/), add a **pending publisher** for the new project name with:
   - Owner: `iamtatsuki05`
   - Repository name: `staticlm`
   - Workflow name: `publish-pypi.yml`
   - Environment name: `pypi`
2. In the repository settings, open **Environments** and create `pypi`. A job that names a missing environment creates it on its first run, but creating it first lets you add protection rules before anything is uploaded, such as required reviewers and a deployment rule that allows only `main` and tags `v*`.

The first successful run creates the project on PyPI under your account.

### Releasing a version

1. In `CHANGELOG.md`, replace `Unreleased` in the heading of the version with the release date. Later changes go under a new `## [Unreleased]` heading.
2. Set the same version in `[project].version` of `pyproject.toml`. It is the only place the version is written: `staticlm.__version__` reads it from the installed metadata, and `tests/test_version.py` checks that the two agree.
3. Merge to `main`.
4. Publish a GitHub release with the tag `v<version>`.

Publishing the release runs `publish-pypi.yml`. It runs the test suite (the same `tests.yml` as CI), then builds and uploads only if that version is not on PyPI yet, and skips the upload otherwise. You can also start it by hand from the **Actions** tab. A manual run uploads only from `main` or a tag, never from another branch.
