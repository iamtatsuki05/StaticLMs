# ドキュメントのサイトとリリース

リポジトリには、用意だけして有効にしていない workflow が 2 つあります。`deploy-pages.yml` はこのドキュメントを GitHub Pages に公開し、`publish-pypi.yml` はパッケージを PyPI にアップロードします。どちらもまだ一度も動かしていません。このページでは、初回の実行の前に手で行う設定と、その後のリリースの手順を説明します。

## PyPI に初めて公開する前に: パッケージ名

`staticlm` という名前は、この名前に決めた時点(2026-11-30)では PyPI で空いていました。PyPI で名前が確保されるのは最初のアップロードのときなので、公開の前にもう一度確認してください。そのとき使われていた場合は、別の配布名を `pyproject.toml` の `[project].name` に設定します。import 名(`import staticlm`)は変えなくて構いません。配布名は、`src/staticlm/__init__.py` の `importlib.metadata.version('staticlm')`、README の `pip install` のコマンド、下の PyPI の設定にも出てきます。`publish-pypi.yml` は名前を `pyproject.toml` から読むので、workflow 自体を直す必要はありません。

## 手元でのビルドと確認

```bash
sh scripts/build_docs.sh          # sphinx-apidoc の後に、--fail-on-warning を付けて sphinx-build
uv build                          # dist/*.whl と dist/*.tar.gz
uvx twine check dist/*            # PyPI が行うのと同じメタデータの確認
```

`uv run tox` もドキュメントをビルドします(`docs` 環境)。警告が 1 つでも出れば、テストの失敗と同じく検査が落ちます。

## 最初に一度だけ行う設定

### GitHub Actions

どちらの workflow も、このリポジトリで GitHub Actions が動くことが前提です。先に Actions の設定とアカウントの課金を確認してください。

### GitHub Pages

1. リポジトリの設定で **Pages** を開き、**Source** を **GitHub Actions** にします。workflow のデプロイ先になる `github-pages` 環境もこのとき作られます。
2. workflow を手で実行します。**Actions** タブで **Deploy docs to GitHub Pages** を選んで **Run workflow** を押すか、`gh workflow run deploy-pages.yml` を実行します。
3. サイトは `https://iamtatsuki05.github.io/staticlm/` に公開されます。`pyproject.toml` の `Documentation` の URL です。

この workflow が動くのは、手で実行したときだけです。private のリポジトリで Pages を使うには有料のプランが必要で、多くのプランではリポジトリが private でもサイトは公開されます。そのため push で動くようにしておくと、コードより先にドキュメントが公開されかねません。リポジトリを public にしたら、`on:` に `push: branches: [main]` を足せば、merge のたびにサイトが更新されます。

### PyPI の Trusted Publishing

`publish-pypi.yml` は [Trusted Publishing](https://docs.pypi.org/trusted-publishers/) でアップロードします。PyPI がこのリポジトリの workflow を OIDC で信頼する仕組みで、API トークンを GitHub に保存する必要はありません。

1. PyPI の[アカウントの publishing の設定](https://pypi.org/manage/account/publishing/)で、新しいプロジェクト名に対する **pending publisher** を次の内容で追加します。
   - Owner: `iamtatsuki05`
   - Repository name: `staticlm`
   - Workflow name: `publish-pypi.yml`
   - Environment name: `pypi`
2. リポジトリの設定で **Environments** を開き、`pypi` を作ります。存在しない環境を指定した job は初回の実行時にその環境を作りますが、先に作っておけば、アップロードの前に保護のルールを足せます。たとえば、承認者の指定や、`main` とタグ `v*` だけを許すデプロイのルールです。

初回の実行が成功すると、PyPI にあなたのアカウントでプロジェクトが作られます。

## リリースの手順

1. `CHANGELOG.md` で、リリースする版の見出しにある `Unreleased` をリリースの日付に置き換えます。その後の変更は、新しく作る `## [Unreleased]` の見出しの下に書きます。
2. `pyproject.toml` の `[project].version` に同じ版を書きます。版を書くのはここだけです。`staticlm.__version__` はインストール済みのメタデータからこの値を読み、`tests/staticlm/test_version.py` が両者の一致を確かめます。
3. `main` に merge します。
4. タグ `v<版>` で GitHub の release を公開します。

release を公開すると `publish-pypi.yml` が動きます。まず CI と同じ `tests.yml` でテストを回し、その版が PyPI にまだ無いときだけビルドしてアップロードします。すでにあればアップロードを飛ばします。**Actions** タブから手で実行することもできます。手で実行したときにアップロードするのは `main` かタグからだけで、ほかの branch からは公開しません。
