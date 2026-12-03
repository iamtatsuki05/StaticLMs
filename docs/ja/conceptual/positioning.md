# StaticLM と model2vec、sentence-transformers

`minishlab/potion-base-8M` のような [model2vec](https://github.com/MinishLab/model2vec) のモデルは、トークンの id ごとに固定のベクトルを 1 つずつ持つ、static な埋め込みの表です。model2vec、sentence-transformers、StaticLM はどれもこの表を読みますが、表を使って計算するものがそれぞれ違います。

- **model2vec の `StaticModel`**
  - 計算するもの: テキストのトークンの行の平均。モデルが `normalize` を指定していれば長さ 1 にそろえる。推論で Transformer は使わない。
  - 得られるもの: テキストごとに 1 つのベクトル。
- **sentence-transformers の `StaticEmbedding`**
  - 計算するもの: 同じ平均を、`SentenceTransformer` のモジュールとして計算する。推論で Transformer は使わない。
  - 得られるもの: テキストごとに 1 つのベクトル。
- **StaticLM**
  - 計算するもの: 表の行を入力の埋め込みとして読む Transformer(`input_embedding`)と、次のトークンを表の行と照らして採点できる出力層(`output_embedding`)。推論で Transformer を使う。
  - 得られるもの: `StaticLMForCausalLM` からは次のトークンのスコアと生成した文。`StaticLMForMaskedLM` からは masked language model が得られ、その本体の `StaticLMModel` はテキストをトークンごとのベクトルにする。

model2vec と `StaticEmbedding` は表をそのまま文の埋め込みとして使い、StaticLM は表を土台に言語モデルを作ります。StaticLM から文のベクトルを得る方法は 2 つあります。masked language model の本体の出力を sentence-transformers で pooling する方法と、StaticLM のモデルのトークンの行を model2vec の形式で書き出し、model2vec の表と同じく平均する方法です。

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="中央が StaticLM です。静的な表を model2vec から読み込み(load_static_table)、トークンごとの行を model2vec のモデルとして書き出せます(to_static_model)。sentence-transformers は、masked LM の本体(StaticLMModel)を文の埋め込みのモデルとして読み込みます。全体は Transformers(PreTrainedModel、AutoModel、Trainer、GPT-2 と BERT の本体)の上に作られています。" src="../../_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>

以下の例には model2vec と sentence-transformers が必要です。どちらも StaticLM と一緒には入らないので、別に入れてください([インストール](../installation.md) を参照)。

```bash
pip install 'staticlm[model2vec] @ git+https://github.com/iamtatsuki05/staticlm.git'
pip install sentence-transformers
```

## model2vec から StaticLM へ、StaticLM から model2vec へ

`from_model2vec` は、model2vec のモデルの表の上に StaticLM のモデルを作ります。逆向きは `to_static_model` で、各トークンが Transformer の入力に渡すベクトルを model2vec のモデルとして書き出します。書き出したものは model2vec と sentence-transformers の `StaticEmbedding` で読めます。

```python
import staticlm  # static_lm を transformers の Auto クラスに登録する
from model2vec import StaticModel
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, pipeline

from staticlm import StaticLMForCausalLM

name = 'minishlab/potion-base-8M'
tokenizer = AutoTokenizer.from_pretrained(name)
model = StaticLMForCausalLM.from_model2vec(name, input_embedding='static')
model.save_pretrained('my_lm')
# from_model2vec は tokenizer を保存しない。
tokenizer.save_pretrained('my_lm')

generator = pipeline('text-generation', model='my_lm')
# add_special_tokens=False がないと prompt は [CLS] ... [SEP] になり、
# [SEP] のせいで続きではなく新しい文書が始まる。学習前のモデルなので、
# 出てくる文は意味をなさない。
generated = generator(
    'the cat sat on',
    max_new_tokens=8,
    add_special_tokens=False,
)
print(generated[0]['generated_text'])

model.to_static_model(tokenizer).save_pretrained('my_lm_rows')
text = ['the cat sat on the mat']
rows = StaticModel.from_pretrained('my_lm_rows').encode(text)  # (1, 256)
# 未知のトークンを含まないテキストなら、StaticEmbedding でも同じ平均になる。
same = SentenceTransformer('my_lm_rows').encode(text)
```

書き出されるのは入力側だけで、Transformer と出力層は含まれません。また、`input_embedding='static'` で書き出される行は表の行そのものではなく、表の行に学習した射影をかけたものです([学習と評価](../guides/training.md#トークンの行を-model2vec-に書き出す) を参照)。model2vec は未知のトークン `[UNK]` を平均から外しますが、`StaticEmbedding` はその行も平均に入れます。そのため、未知のトークンを含むテキストでは 2 つのベクトルが一致しません。

## masked language model を sentence-transformers で使う

`StaticLMForMaskedLM` の本体は sentence-transformers の `Transformer` モジュールとして読めます。トークンごとのベクトルを平均で pooling すると、テキストごとに 1 つのベクトルになります。

```python
from sentence_transformers.sentence_transformer.modules import (
    Pooling,
    Transformer,
)

from staticlm import StaticLMForMaskedLM

bert = {
    'model_type': 'bert',
    'hidden_size': 256,
    'num_hidden_layers': 1,
    'num_attention_heads': 4,
    'intermediate_size': 1024,
    'vocab_size': 1,  # BERT のトークンの表は staticlm が外す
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

# 512 は BERT の max_position_embeddings。
body = Transformer('my_mlm', max_seq_length=512)
pooling = Pooling(body.get_embedding_dimension(), 'mean')
SentenceTransformer(modules=[body, pooling]).save_pretrained('my_encoder')
encoder = SentenceTransformer('my_encoder')
embeddings = encoder.encode(['the cat sat on the mat', 'a dog barked'])
```

本体を使う前に、masked language model を学習してください([学習と評価](../guides/training.md#masked-language-model))。[examples/train_masked_lm.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/train_masked_lm.py) は、masked language model を学習し、この形で埋め込みモデルを保存します。

## 組み合わせるときに必要なこと

- **`staticlm` を先に import する。** transformers と sentence-transformers が `model_type: static_lm` を知るのは `import staticlm` のあとです。import しないと、保存した StaticLM のモデルを読むときに、未知のモデルの型を示す transformers の `ValueError` になります。StaticLM は `auto_map` を保存しないので、`trust_remote_code` を付けても読めません。
- **tokenizer をモデルと同じディレクトリに保存する。** `staticlm train` は保存します。`from_model2vec` で作ったモデルのディレクトリには、model2vec のモデルの tokenizer を保存するまで tokenizer がありません。
- **sentence-transformers に最大長を渡す。** `Transformer` は最大長をモデルの config ではなく tokenizer から読み、potion のモデルの tokenizer は 100 万トークンまで許します。そのため sentence-transformers はテキストを切り詰めず、Transformer の `max_position_embeddings` より長いテキストは `ValueError` になります。上の例のように `max_seq_length` を一度渡せば、`save_pretrained` が tokenizer の `model_max_length` として `tokenizer_config.json` に記録し、`SentenceTransformer(directory)` がそれを読みます。
- **必要なら長さ 1 にそろえる。** `to_static_model(tokenizer, normalize=True)` は model2vec の config に `normalize` を書きます。このとき model2vec と `SentenceTransformer(directory)` は各ベクトルを長さ 1 にそろえます(後者は `Normalize` モジュールを追加します)。`StaticEmbedding.from_model2vec(directory)` だけでは、そろえません。

## 測ったこと、測っていないこと

条件とともに測ってあるのは、学習済みの重みを使った CPU での生成の速さ([CPU での速い生成](../guides/generation.md#backend-の選び方))と、`staticlm eval` が出す言語モデルの dev の CE です([構成](architecture.md#言語モデル) にいくつかの run があります)。

一方、StaticLM で得た文のベクトルの質は測っていません。masked language model の本体から得たものも、書き出した行から得たものも、どのベンチマークでも評価しておらず、model2vec や `StaticEmbedding` とも比べていません。StaticLM は masked language model を、隠したトークンの loss だけで学習します。文のベクトルのための対照学習はありません。また、masked language model の本体から作る埋め込みモデルは、トークンごとに Transformer を通すので、表の行を平均するだけの方法より 1 テキストあたりの計算が多くなります。その時間もこの文書では測っていません。自分の埋め込みモデルを評価するには [examples/evaluate_embeddings.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/evaluate_embeddings.py) を使ってください。sentence-transformers の evaluator で、STS-B での Spearman の相関を出します。
