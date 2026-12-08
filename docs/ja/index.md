# StaticLMs

StaticLMs は static 埋め込み(model2vec)を用いた小さな文生成モデルのライブラリです。中心となるのは、入力埋め込みを static な表に固定するか学習可能な表にするかを選べる因果言語モデルです。モデルは Hugging Face の `PreTrainedModel` を継承しており、`transformers.Trainer` でそのまま学習できます。

研究用のモデル 2 つはパッケージには含めず、リポジトリの [research/](https://github.com/iamtatsuki05/StaticLMs/tree/main/research) ディレクトリに分離しています。文中のトークンの static 埋め込みの和(文ベクトル)から文を復元する ReScan デコーダと、区間ごとの和ベクトルを予測してからトークンを生成する二段の言語モデルがこれにあたります。API リファレンスは英語版のページを参照してください。

```{toctree}
:maxdepth: 1
:caption: はじめに

installation
quickstart
```

```{toctree}
:maxdepth: 1
:caption: ガイド

guides/configuration
guides/training
guides/generation
guides/serving
guides/tracking
guides/distributed
guides/extending
```

```{toctree}
:maxdepth: 1
:caption: 解説

conceptual/positioning
conceptual/architecture
```
