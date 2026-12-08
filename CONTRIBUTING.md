# Contributing

## Set up

```bash
git clone https://github.com/iamtatsuki05/StaticLMs.git
cd StaticLMs
uv sync
```

Development requires Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

## Check a change

```bash
uv run tox                  # ruff check, ruff format --check, mypy, mypy on research/ (lint-research), pytest -n auto, docs build
uv run ruff format .        # format
sh scripts/build_docs.sh    # docs only, into docs/_build/html
```

CI runs each tox environment as a separate job: `py` on Python 3.12, 3.13, 3.14, and 3.15, plus `lint`, `lint-research`, and `docs` on Python 3.12. Pass `-e` to run one environment on your machine, such as `uv run tox -e lint`. Because the source distribution (`sdist`) excludes `research/`, run `uv run tox -e py,lint,docs` to verify package checks without `research/`. One more job, `newest-dependencies`, uses neither tox nor the lock: it installs the built wheel with the `onnx` extra at the newest versions that `pyproject.toml` allows, as a user's install does, and runs `tests/` against it. It can turn red when a dependency releases a new version, with no change in this repository; that is its purpose, so fix StaticLMs (and move the lock) rather than pin the dependency below the release.

Sphinx treats any documentation warning as a build failure. Changes to research models (`research/staticlms_research`) must keep numerical parity with the preliminary prototype within `1e-5`, verified against stored reference outputs by `research/tests/test_prelim_parity.py`. That prototype code lives on the git tag `archive/prelim-2026-12-04` rather than `main`; see `research/README.md` for the command that runs `research/tools/check_prelim_parity.py` against the tag and regenerates the reference outputs.

DeepSpeed tests require Linux, two CUDA GPUs, and the `distributed` extra; `pytest` skips them on other setups.

## Pull requests

- Keep each pull request focused on one self-contained change that passes `uv run tox`.
- Format the title as `type(scope): subject`, for example `fix(eval): keep one-window intervals`.
- State the motivation, what changed, how you verified it (commands and numbers), and what you did not test.
- Update English and Japanese documentation together (`docs/en/` and `docs/ja/`, `README.md` and `README_JA.md`).
- Add an entry under the next version in `CHANGELOG.md`.

## Docs site and releases

Two GitHub Actions workflows handle publishing. `deploy-pages.yml` is active and deploys the documentation site to `https://iamtatsuki05.github.io/StaticLMs/`. `publish-pypi.yml` uploads releases to PyPI and has not run yet. The sections below cover one-time manual setup before the first run and the release workflow that follows.

### Before the first PyPI release: the package name

The distribution name `staticlms` was free on PyPI when checked on 2026-11-30. Because PyPI reserves a name only at the first upload, check availability again before publishing. If another project has claimed `staticlms` by then, set a new distribution name in `[project].name` in `pyproject.toml`; the Python import name (`import staticlms`) can stay unchanged. Update the distribution name in `importlib.metadata.version('staticlms')` in `src/staticlms/__init__.py`, in the `pip install` commands of the READMEs, and in the PyPI settings below. `publish-pypi.yml` reads the name from `pyproject.toml` and needs no changes.

### Build and check locally

```bash
sh scripts/build_docs.sh          # en/ and ja/ with sphinx-build --fail-on-warning --nitpicky
uv build                          # dist/*.whl and dist/*.tar.gz
uvx twine check dist/*            # the metadata check PyPI applies
```

`scripts/build_docs.sh` builds `docs/en` and `docs/ja` as separate Sphinx projects into `docs/_build/html/en/` and `docs/_build/html/ja/`, copies the brand diagrams into `docs/_build/html/_static/`, and writes a root `docs/_build/html/index.html` that redirects to `en/`. `deploy-pages.yml` runs the same script and deploys `docs/_build/html`. `uv run tox` also runs the `docs` environment, so any Sphinx warning fails the test suite.

### One-time setup

#### GitHub Actions

Ensure GitHub Actions can run on this repository and check account billing settings before starting either workflow.

#### GitHub Pages

1. In the repository settings, open **Pages** and set **Source** to **GitHub Actions**. Saving this setting also creates the `github-pages` environment used by the workflow.
2. Trigger the first deployment: open the **Actions** tab, select **Deploy docs to GitHub Pages**, and click **Run workflow**, or run `gh workflow run deploy-pages.yml`.
3. Verify the site at `https://iamtatsuki05.github.io/StaticLMs/` (the `Documentation` URL in `pyproject.toml`), which redirects to the English docs at `en/`; the Japanese docs are at `ja/`.

After setup, every push to `main` rebuilds and deploys the site, and you can still trigger the workflow by hand.

#### PyPI Trusted Publishing

`publish-pypi.yml` authenticates with [Trusted Publishing](https://docs.pypi.org/trusted-publishers/) over OIDC, so GitHub stores no PyPI API token.

1. On PyPI, open [your account's publishing settings](https://pypi.org/manage/account/publishing/) and add a **pending publisher** for the project name:
   - Owner: `iamtatsuki05`
   - Repository name: `StaticLMs`
   - Workflow name: `publish-pypi.yml`
   - Environment name: `pypi`
2. In the repository settings, open **Environments** and create `pypi`. Although a job referencing a missing environment creates it on first run, creating `pypi` ahead of time lets you configure protection rules before any upload occurs, such as required reviewers and a branch/tag rule allowing `main` and `v*` tags only.

The first successful workflow run creates the PyPI project under your account.

### Releasing a version

1. In `CHANGELOG.md`, replace `Unreleased` in the version heading with the release date, and add a new `## [Unreleased]` heading above it for subsequent changes.
2. Set the matching version in `[project].version` in `pyproject.toml`. `pyproject.toml` is the single source of truth for the version: `staticlms.__version__` reads installed package metadata, and `tests/test_version.py` verifies that both match.
3. Merge the release commit to `main`.
4. Publish a GitHub release with the tag `v<version>`.

Publishing the GitHub release starts `publish-pypi.yml`. The workflow runs the full CI test suite (`tests.yml`), then builds and uploads the package only if that version is not on PyPI yet (otherwise it skips both). You can also run `publish-pypi.yml` from the **Actions** tab; manual runs upload from `main` or a tag, and a run from any other branch runs the tests and skips the upload.
