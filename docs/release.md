# Docs site and releases

The repository has two workflows that are ready but not switched on: `deploy-pages.yml` publishes this documentation to GitHub Pages, and `publish-pypi.yml` uploads the package to PyPI. Neither has run yet. This page lists what you set up by hand before their first run, and how a release goes after that.

## Before the first PyPI release: the package name

The name `staticlm` was free on PyPI when the project took it (checked 2026-11-30). PyPI reserves a name only at the first upload, so check again before you publish. If the name is taken by then, set another distribution name as `[project].name` in `pyproject.toml`. The import name (`import staticlm`) can stay. The name also appears in `importlib.metadata.version('staticlm')` in `src/staticlm/__init__.py`, in the `pip install` commands of the READMEs, and in the PyPI settings below. `publish-pypi.yml` reads the name from `pyproject.toml`, so the workflow itself needs no change.

## Build and check locally

```bash
sh scripts/build_docs.sh          # sphinx-apidoc, then sphinx-build with --fail-on-warning
uv build                          # dist/*.whl and dist/*.tar.gz
uvx twine check dist/*            # the metadata check PyPI applies
```

`uv run tox` also builds the docs (the `docs` environment), so a warning fails the same check as a failing test.

## One-time setup

### GitHub Actions

Both workflows need GitHub Actions to run on this repository. Check the Actions settings and the billing of the account first.

### GitHub Pages

1. In the repository settings, open **Pages** and set **Source** to **GitHub Actions**. This also creates the `github-pages` environment the workflow deploys to.
2. Run the workflow by hand: on the **Actions** tab, choose **Deploy docs to GitHub Pages** and **Run workflow**, or run `gh workflow run deploy-pages.yml`.
3. The site appears at `https://iamtatsuki05.github.io/staticlm/`, the `Documentation` URL in `pyproject.toml`.

The workflow runs only by hand. Pages for a private repository needs a paid plan, and on most plans the site is public even when the repository is private, so a push trigger could publish the docs before the code is meant to be public. Once the repository is public, add `push: branches: [main]` to its `on:` block to rebuild the site on every merge.

### PyPI Trusted Publishing

`publish-pypi.yml` uploads with [Trusted Publishing](https://docs.pypi.org/trusted-publishers/): PyPI trusts this repository's workflow through OIDC, and no API token is stored in GitHub.

1. On PyPI, under [your account's publishing settings](https://pypi.org/manage/account/publishing/), add a **pending publisher** for the new project name with:
   - Owner: `iamtatsuki05`
   - Repository name: `staticlm`
   - Workflow name: `publish-pypi.yml`
   - Environment name: `pypi`
2. In the repository settings, open **Environments** and create `pypi`. A job that names a missing environment creates it on its first run, but creating it first lets you add protection rules before anything is uploaded, such as required reviewers and a deployment rule that allows only `main` and tags `v*`.

The first successful run creates the project on PyPI under your account.

## Releasing a version

1. In `CHANGELOG.md`, replace `Unreleased` in the heading of the version with the release date. Later changes go under a new `## [Unreleased]` heading.
2. Set the same version in `[project].version` of `pyproject.toml`. It is the only place the version is written: `staticlm.__version__` reads it from the installed metadata, and `tests/staticlm/test_version.py` checks that the two agree.
3. Merge to `main`.
4. Publish a GitHub release with the tag `v<version>`.

Publishing the release runs `publish-pypi.yml`. It runs the test suite (the same `tests.yml` as CI), then builds and uploads only if that version is not on PyPI yet, and skips the upload otherwise. You can also start it by hand from the **Actions** tab. A manual run uploads only from `main` or a tag, never from another branch.
