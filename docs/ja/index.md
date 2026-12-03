# StaticLM

StaticLM は、static 埋め込み(model2vec)を土台にした小さな文生成モデルのライブラリです。主となるモデルは、入力の埋め込みを学習するか static な表に固定する因果言語モデルです。Hugging Face の `PreTrainedModel` で、`transformers.Trainer` で学習します。研究用のモデル 2 つはパッケージには含めず、リポジトリの [research/](https://github.com/iamtatsuki05/staticlm/tree/main/research) ディレクトリに置いています。文ベクトル(文中のトークンの static 埋め込みの和)から文を生成する ReScan デコーダと、区間ごとの和のベクトルを先に計画してからトークンを出す二段の言語モデルです。API リファレンスは英語版のページを見てください。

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
