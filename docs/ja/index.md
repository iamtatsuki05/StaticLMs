# staticlm(日本語)

staticlm は、static 埋め込み(model2vec)を土台にした小さな文生成モデルのライブラリです。主となるモデルは、入力の埋め込みを学習するか static な表に固定する因果言語モデルです。研究用のモデルが 2 つ `staticlm.experimental` に入っています。文ベクトル(文中のトークンの static 埋め込みの和)から文を生成する ReScan デコーダと、区間ごとの和のベクトルを先に計画してからトークンを出す二段の言語モデルです。どれも Hugging Face の `PreTrainedModel` で、`transformers.Trainer` で学習します。API リファレンスは英語版のページを見てください。

```{toctree}
:maxdepth: 1

architecture
configuration
training
records
tracking
distributed
reproduce
extending
release
```
