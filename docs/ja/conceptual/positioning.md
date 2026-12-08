# StaticLMs と model2vec、sentence-transformers

`minishlab/potion-base-8M` のような [model2vec](https://github.com/MinishLab/model2vec) のモデルはトークン id ごとに固定のベクトルを 1 つずつ持つ static な埋め込みの表です。model2vec、sentence-transformers、StaticLMs はいずれもこの表を読み込みますが、そこから計算するものが異なります。

- **model2vec の `StaticModel`**
  - 計算するもの: テキスト中のトークンに対応する行の平均。モデルで `normalize` が有効なら長さ 1 に正規化します。推論時に Transformer は使いません。
  - 得られるもの: テキストごとに 1 つのベクトル。
- **sentence-transformers の `StaticEmbedding`**
  - 計算するもの: 同じ平均処理を `SentenceTransformer` のモジュールとして実行します。推論時に Transformer は使いません。
  - 得られるもの: テキストごとに 1 つのベクトル。
- **StaticLMs**
  - 計算するもの: 表の行を入力埋め込み(`input_embedding`)として受け取る Transformer と、表の行との内積で次のトークンのスコアを計算できる出力層(`output_embedding`)。推論時に Transformer を実行します。
  - 得られるもの: `StaticLMForCausalLM` からは次のトークンのスコアと生成テキスト。`StaticLMForMaskedLM` からは masked language model が得られ、本体の `StaticLMModel` はテキストをトークンごとのベクトルに変換します。

つまり model2vec と `StaticEmbedding` が表をそのまま文埋め込みとして使うのに対し、StaticLMs は表をベースに言語モデルを構築します。StaticLMs から文のベクトルを取り出す方法は 2 通りあります。1 つは学習済み masked language model の本体の出力を sentence-transformers で pooling する方法、もう 1 つは StaticLM のモデルの各トークンの入力ベクトルを model2vec 形式で書き出して平均する方法です。

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="StaticLMs と周辺ライブラリの関係図です。StaticLMs は静的な表を model2vec から読み込み(load_static_table)、各トークンの行を model2vec モデルの形式で書き出せます(to_static_model)。sentence-transformers は masked LM の学習済み本体(StaticLMModel)を文埋め込みモデルとして読み込み、全体は Transformers(PreTrainedModel、AutoModel、Trainer、GPT-2・BERT の本体)を基盤としています。" src="../../_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>

以下の例を実行するには model2vec と sentence-transformers が必要です。StaticLMs 本体と一緒にはインストールされないため、個別に追加してください([インストール](../installation.md) を参照)。

```bash
pip install 'staticlms[model2vec] @ git+https://github.com/iamtatsuki05/StaticLMs.git'
pip install sentence-transformers
```

## model2vec から StaticLMs へ、StaticLMs から model2vec へ

`from_model2vec` は model2vec モデルの埋め込み表から StaticLM のモデルを構築するメソッドです。逆方向の変換には `to_static_model` を使い、各トークンから Transformer の入力へ渡されるベクトルを model2vec 形式で書き出せます。書き出したモデルは model2vec と sentence-transformers の `StaticEmbedding` の双方で読み込み可能です。

```python
import staticlms  # static_lm を transformers の Auto クラスに登録する
from model2vec import StaticModel
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, pipeline

from staticlms import StaticLMForCausalLM

name = 'minishlab/potion-base-8M'
tokenizer = AutoTokenizer.from_pretrained(name)
model = StaticLMForCausalLM.from_model2vec(name, input_embedding='static')
model.save_pretrained('my_lm')
# from_model2vec は tokenizer を保存しない。
tokenizer.save_pretrained('my_lm')

generator = pipeline('text-generation', model='my_lm')
# add_special_tokens=False を省くと prompt が [CLS] ... [SEP] になり、
# [SEP] によって続きではなく新しい文書が始まってしまう。未学習のモデルなので、
# 生成される文字列はまだ意味をなさない。
generated = generator(
    'the cat sat on',
    max_new_tokens=8,
    add_special_tokens=False,
)
print(generated[0]['generated_text'])

model.to_static_model(tokenizer).save_pretrained('my_lm_rows')
text = ['the cat sat on the mat']
rows = StaticModel.from_pretrained('my_lm_rows').encode(text)  # (1, 256)
# 未知トークンを含まないテキストなら StaticEmbedding でも同じ平均になる。
same = SentenceTransformer('my_lm_rows').encode(text)
```

書き出されるのは入力埋め込み側のみで、Transformer 本体と出力層は含まれません。また、`input_embedding='static'` の場合に書き出される各行は元の表の行そのままではなく、学習された射影を掛けた後のベクトルです([学習と評価](../guides/training.md#トークンの行を-model2vec-に書き出す) を参照)。なお、未知トークン `[UNK]` の扱いはライブラリ間で異なり、model2vec は `[UNK]` を平均から除外するのに対し、`StaticEmbedding` は `[UNK]` の行も平均に含めます。そのため未知トークンを含むテキストでは両者のベクトルが一致しません。

## masked language model を sentence-transformers で使う

`StaticLMForMaskedLM` の本体は sentence-transformers の `Transformer` モジュールとして読み込めます。出力されるトークンごとのベクトルを平均で pooling すると、テキストごとに 1 つのベクトルが得られます。

```python
from sentence_transformers.sentence_transformer.modules import (
    Pooling,
    Transformer,
)

from staticlms import StaticLMForMaskedLM

bert = {
    'model_type': 'bert',
    'hidden_size': 256,
    'num_hidden_layers': 1,
    'num_attention_heads': 4,
    'intermediate_size': 1024,
    'vocab_size': 1,  # BERT 自体のトークン埋め込み表は staticlms 側で除去される
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
}
masked = StaticLMForMaskedLM.from_model2vec(
    name,
    input_embedding='static',
    text_config=bert,
)
masked.save_pretrained('my_mlm')
tokenizer.save_pretrained('my_mlm')

# 512 は BERT の max_position_embeddings に合わせた値。
body = Transformer('my_mlm', max_seq_length=512)
pooling = Pooling(body.get_embedding_dimension(), 'mean')
SentenceTransformer(modules=[body, pooling]).save_pretrained('my_encoder')
encoder = SentenceTransformer('my_encoder')
embeddings = encoder.encode(['the cat sat on the mat', 'a dog barked'])
```

文埋め込みに使う前に masked language model を学習してください([学習と評価](../guides/training.md#masked-language-model))。[examples/train_masked_lm.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/train_masked_lm.py) では masked language model の学習からこの形式での保存までを一通り実行できます。

## 組み合わせるときに必要なこと

- **`staticlms` を最初に import する。** transformers と sentence-transformers に `model_type: static_lm` が登録されるのは `import staticlms` の実行後です。import せずに保存済みの StaticLM モデルを読み込むと、未知のモデル型として transformers の `ValueError` が発生します。StaticLMs は `auto_map` を保存しないため、`trust_remote_code` を指定しても読み込めません。
- **tokenizer をモデルと同じディレクトリに保存する。** `staticlms train` は tokenizer も自動で保存しますが、`from_model2vec` で構築したモデルの保存先ディレクトリには、元の model2vec モデルの tokenizer を明示的に保存する必要があります。
- **sentence-transformers に最大長を渡す。** `Transformer` モジュールは最大長をモデルの config ではなく tokenizer から取得しますが、potion 系モデルの tokenizer は上限が 100 万トークンになっています。そのままではテキストが切り詰められず、Transformer の `max_position_embeddings` を超える入力で `ValueError` になります。上の例のように一度 `max_seq_length` を渡して保存すれば、`save_pretrained` が `tokenizer_config.json` の `model_max_length` にその値を記録し、以降は `SentenceTransformer(directory)` で読み継がれます。
- **必要に応じて長さ 1 に正規化する。** `to_static_model(tokenizer, normalize=True)` を呼ぶと model2vec の config に `normalize` が書き込まれます。これを読み込む際、model2vec と `SentenceTransformer(directory)`(内部で `Normalize` モジュールを追加)は各ベクトルを長さ 1 に正規化しますが、`StaticEmbedding.from_model2vec(directory)` 単体では正規化されません。

## 測ったこと、測っていないこと

測定条件とともに計測済みなのは、学習済みの重みを使った CPU での生成速度([CPU での速い生成](../guides/generation.md#backend-の選び方))と、`staticlms eval` が出力する言語モデルの dev の CE([構成](architecture.md#言語モデル) に実行例あり)です。

一方、StaticLMs から得られる文ベクトルの品質は未検証です。masked language model の本体から得たベクトルも、`to_static_model` で書き出した行から得たベクトルも、ベンチマーク評価や model2vec・`StaticEmbedding` との精度比較は行っていません。StaticLMs の masked language model はマスクしたトークンの予測 loss のみで学習しており、文ベクトルのための対照学習は含みません。また、masked language model の本体から作る埋め込みモデルはトークンごとに Transformer の順伝播を実行するため、表の行を平均するだけの手法より 1 テキストあたりの計算量が増えますが、その実行時間もこのドキュメントでは計測していません。手元の埋め込みモデルを評価する際は、sentence-transformers の evaluator で STS-B の Spearman 相関を算出する [examples/evaluate_embeddings.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/evaluate_embeddings.py) を利用してください。
