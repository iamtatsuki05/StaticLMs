# staticlm と model2vec、sentence-transformers

`minishlab/potion-base-8M` のような [model2vec](https://github.com/MinishLab/model2vec) のモデルの中身は、トークンの id ごとに固定のベクトルを 1 つ持つ static な埋め込みの表です。model2vec、sentence-transformers、staticlm はどれもこの表を読みますが、表から計算するものが違います。

| | model2vec の `StaticModel` | sentence-transformers の `StaticEmbedding` | staticlm |
|---|---|---|---|
| 計算するもの | テキストのトークンの行の平均。モデルが `normalize` を指定していれば長さ 1 にそろえる | 同じ平均を、`SentenceTransformer` のモジュールとして計算する | 表の行を入力の埋め込みとして読む Transformer(`input_embedding`)と、次のトークンを表の行と照らして採点できる出力層(`output_embedding`) |
| 得られるもの | テキストごとに 1 つのベクトル | テキストごとに 1 つのベクトル | `StaticLMForCausalLM` は次のトークンのスコアと生成した文。`StaticLMForMaskedLM` は masked language model で、その本体の `StaticLMModel` はテキストをトークンごとのベクトルにする |
| 推論で Transformer を使うか | 使わない | 使わない | 使う |

model2vec と `StaticEmbedding` は表をそのまま文の埋め込みとして使い、staticlm は表を土台に言語モデルを作ります。staticlm から文のベクトルを得る方法は 2 つあります。masked language model の本体の出力を sentence-transformers で pooling する方法と、staticlm のモデルのトークンの行を model2vec の形式で書き出し、model2vec の表と同じく平均する方法です。

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="中央が staticlm です。静的な表を model2vec から読み込み(load_static_table)、トークンごとの行を model2vec のモデルとして書き出せます(to_static_model)。sentence-transformers は、masked LM の本体(StaticLMModel)を文の埋め込みのモデルとして読み込みます。全体は Transformers(PreTrainedModel、AutoModel、Trainer、GPT-2 と BERT の本体)の上に作られています。" src="../../_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>

## model2vec から staticlm へ、staticlm から model2vec へ

`from_model2vec` は、model2vec のモデルの表の上に staticlm のモデルを作ります。逆向きは `to_static_model` で、各トークンが Transformer の入力に渡すベクトルを model2vec のモデルとして書き出します。書き出したものは model2vec と sentence-transformers の `StaticEmbedding` で読めます。

```python
import staticlm  # static_lm を transformers の Auto クラスに登録する
from model2vec import StaticModel
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, pipeline

from staticlm import StaticLMForCausalLM

name = 'minishlab/potion-base-8M'
tokenizer = AutoTokenizer.from_pretrained(name)
model = StaticLMForCausalLM.from_model2vec(name, input_embedding='static', output_embedding='static')
model.save_pretrained('my_lm')
tokenizer.save_pretrained('my_lm')  # from_model2vec は tokenizer を保存しない
generator = pipeline('text-generation', model='my_lm')  # 学習前なので、出てくる文は意味をなさない
print(generator('the cat sat on', max_new_tokens=8)[0]['generated_text'])

model.to_static_model(tokenizer).save_pretrained('my_lm_rows')
rows = StaticModel.from_pretrained('my_lm_rows').encode(['the cat sat on the mat'])  # (1, 256)
same = SentenceTransformer('my_lm_rows').encode(['the cat sat on the mat'])  # StaticEmbedding を通した同じ平均
```

書き出すのは入力側だけで、Transformer も出力層も含みません。`input_embedding='static'` の行は、表の行そのものではなく、表の行を学習した射影に通したものです([学習と評価](../guides/training.md#トークンの行を-model2vec-に書き出す) を参照)。

## masked language model を sentence-transformers で使う

`StaticLMForMaskedLM` の本体は sentence-transformers の `Transformer` モジュールとして読めます。トークンごとのベクトルを平均で pooling すると、テキストごとに 1 つのベクトルになります。

```python
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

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
masked = StaticLMForMaskedLM.from_model2vec(name, input_embedding='static', text_config=bert)
masked.save_pretrained('my_mlm')
tokenizer.save_pretrained('my_mlm')

body = Transformer('my_mlm', max_seq_length=512)  # BERT の max_position_embeddings
encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')])
encoder.save_pretrained('my_encoder')
embeddings = SentenceTransformer('my_encoder').encode(['the cat sat on the mat', 'a dog barked'])  # (2, 256)
```

本体を使う前に、masked language model を学習してください([学習と評価](../guides/training.md#masked-language-model))。[examples/train_masked_lm.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/train_masked_lm.py) は、masked language model を学習し、この形で埋め込みモデルを保存します。

## 利用者がすること

- **staticlm を先に import する。** transformers と sentence-transformers が `model_type: static_lm` を知るのは `import staticlm` のあとです。import しないと、保存した staticlm のモデルを読むときに、未知のモデルの型を示す transformers の `ValueError` になります。staticlm は `auto_map` を保存しないので、`trust_remote_code` を付けても読めません。
- **tokenizer をモデルと同じディレクトリに保存する。** `staticlm train` は保存します。`from_model2vec` で作ったモデルのディレクトリには、model2vec のモデルの tokenizer を保存するまで tokenizer がありません。
- **sentence-transformers に最大長を渡す。** `Transformer` は最大長をモデルの config ではなく tokenizer から読みます。potion のモデルの tokenizer は 100 万トークンまで許すので、Transformer の `max_position_embeddings` より長いテキストで `ValueError` になります。上の例のように `max_seq_length` を一度渡せば、`save_pretrained` が tokenizer の `model_max_length` として `tokenizer_config.json` に記録し、`SentenceTransformer(directory)` がそれを読みます。
- **必要なら長さ 1 にそろえる。** `to_static_model(tokenizer, normalize=True)` は model2vec の config に `normalize` を書きます。このとき model2vec と `SentenceTransformer(directory)` は各ベクトルを長さ 1 にそろえます(後者は `Normalize` モジュールを追加します)。`StaticEmbedding.from_model2vec(directory)` だけでは、そろえません。

## 測ったこと、測っていないこと

条件とともに測ってあるのは、学習済みの重みを使った CPU での生成の速さ([CPU での速い生成](../guides/generation.md#backend-の選び方))と、`staticlm eval` が出す言語モデルの dev の CE です([構成](architecture.md#言語モデル) にいくつかの run があります)。

測っていないのは、staticlm で得た文のベクトル(masked language model の本体のもの、書き出した行のもの)の質です。どのベンチマークでも測っておらず、model2vec や `StaticEmbedding` とも比べていません。staticlm は masked language model を、隠したトークンの loss だけで学習します。文のベクトルのための対照学習はありません。また、masked language model の本体から作る埋め込みモデルはトークンごとに Transformer を通すので、表の行の平均より 1 テキストあたりの計算が多くなります。その時間もこの文書では測っていません。自分の埋め込みモデルを評価するには [examples/evaluate_embeddings.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/evaluate_embeddings.py) を使ってください。sentence-transformers の evaluator で、STS-B での Spearman の相関を出します。
