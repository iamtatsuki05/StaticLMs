<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/StaticLMs/main/docs/_static/brand/logo/lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamtatsuki05/StaticLMs/main/docs/_static/brand/logo/lockup-light.svg">
    <img alt="StaticLMs" src="https://raw.githubusercontent.com/iamtatsuki05/StaticLMs/main/docs/_static/brand/readme/pypi-logo.png" width="360">
  </picture>
</p>

<p align="center">static 埋め込みを用いた軽量な言語モデル</p>

<p align="center">
  <a href="https://github.com/iamtatsuki05/StaticLMs/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/iamtatsuki05/StaticLMs/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://iamtatsuki05.github.io/StaticLMs/"><img alt="Documentation" src="https://img.shields.io/website?url=https%3A%2F%2Fiamtatsuki05.github.io%2FStaticLMs%2F&label=docs"></a>
  <a href="https://github.com/iamtatsuki05/StaticLMs/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/github/license/iamtatsuki05/StaticLMs"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue">
</p>

<p align="center"><a href="README.md">English</a> / 日本語</p>

- ドキュメント: <https://iamtatsuki05.github.io/StaticLMs/ja/>(日本語ガイド。API リファレンスは英語版の <https://iamtatsuki05.github.io/StaticLMs/en/> を参照)
- リポジトリ: <https://github.com/iamtatsuki05/StaticLMs>
- Issues: <https://github.com/iamtatsuki05/StaticLMs/issues>
- 変更履歴: [CHANGELOG.md](CHANGELOG.md)(英語)

StaticLMs は static 埋め込み(model2vec)を用いた小さな文生成モデルのライブラリで、CPU 上で高速に動作する軽量な言語モデルを目指しています。主なモデルは次の 2 種類です。

- **言語モデル**(`StaticLMForCausalLM`、`model_type: static_lm`): 連続するトークン列のブロックを扱う通常の因果言語モデルです。バックボーンの Transformer には `inputs_embeds` に対応した任意の Hugging Face モデル(既定は GPT-2)を指定できます。入力埋め込みには通常の学習可能な表(ベースライン)、固定した static な表単独、または固定した static な表に小さな学習可能な表を連結した構成を選べます。
- **masked language model**(`StaticLMForMaskedLM`、`model_type: static_lm` を `mlm: true` で学習): 同じ入力埋め込みを BERT や ModernBERT などの双方向 Transformer に組み合わせたモデルです。学習後の本体は sentence-transformers の文埋め込みモデルとして利用でき、`StaticLMForSequenceClassification` を使えば GLUE などの分類・回帰タスクで fine-tuning できます。

予備実験で扱った研究用モデル(文中のトークンの static 埋め込みの和から文を復元する ReScan デコーダと、二段の言語モデル)はパッケージには含めず、専用のエントリーポイントおよび設定ファイルとともに [research/](research/) に分離しています。

いずれのモデルも Hugging Face の `PreTrainedModel` を継承しており、`save_pretrained` / `from_pretrained` での保存・読み込みや `transformers.Trainer` での学習にそのまま対応しています。`AutoModelForCausalLM`・`AutoModelForMaskedLM`・`AutoModelForSequenceClassification` からの読み込みに加え、出力層を除いた本体を `AutoModel` で読み込むことも可能です。1 回の実行条件は YAML・JSON・TOML のいずれかの設定ファイル 1 つに記述できます。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/StaticLMs/main/docs/_static/brand/diagrams/overview-dark.svg">
    <img alt="トークン「cat」を凍結した静的な表(static_table)の 1 行から引き、入力埋め込みとして学習可能な Transformer(text_model)に渡す流れの図です。出力層(lm_head)は表の各行との内積で語彙全体のスコアを求め、次のトークン「sat」を選びます(input_embedding と output_embedding がともに static の場合)。" src="https://raw.githubusercontent.com/iamtatsuki05/StaticLMs/main/docs/_static/brand/diagrams/overview-light.svg" width="830">
  </picture>
</p>

## インストール

```bash
pip install git+https://github.com/iamtatsuki05/StaticLMs.git
pip install 'staticlms[tracking] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # W&B と TensorBoard を追加
pip install 'staticlms[distributed] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # DeepSpeed を追加(Linux + CUDA)
pip install 'staticlms[model2vec] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # model2vec を追加(to_static_model 用)
pip install 'staticlms[packing] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # trl を追加(packing 用)
pip install 'staticlms[onnx] @ git+https://github.com/iamtatsuki05/StaticLMs.git'      # ONNX Runtime を追加(StaticLMGenerator の backend='onnx' 用)
pip install 'staticlms[serve] @ git+https://github.com/iamtatsuki05/StaticLMs.git'     # FastAPI と Uvicorn を追加(staticlms serve 用)
```

リポジトリを clone して開発環境を整える場合は、次のコマンドを実行します。

```bash
git clone https://github.com/iamtatsuki05/StaticLMs.git
cd StaticLMs
uv sync
```

Python 3.12 以上が必要です。

## 使い方

以下のコマンドは clone したリポジトリのルートで実行してください(`examples/config/` は wheel には含まれません)。

```bash
staticlms train examples/config/train/lm_static.yaml                    # WikiText-103 をトークン化して学習し、outputs/lm_static に保存
staticlms eval examples/config/eval/lm.yaml --model_name_or_path outputs/lm_static \
    --output_file outputs/lm_static/eval.json                          # dev の CE を算出
```

transformers の `run_clm.py` と同様、どちらのコマンドも `datasets` でテキストを読み込み(`dataset_name`、または `train_file` と `validation_file`)、static モデルの tokenizer でトークン化して `block_size` トークンごとのブロックに分割します。分割したブロックは `HF_DATASETS_CACHE`(既定は `~/.cache/huggingface/datasets`)にキャッシュされます。詳細は [学習と評価](https://iamtatsuki05.github.io/StaticLMs/ja/guides/training.html#データ) を参照してください。あらかじめ `staticlms tokenize` でファイルを 1 トークン 2 バイトのブロックとして保存しておけば、生テキストの代わりに `train_blocks` と `validation_blocks` から直接読み込めます([トークンブロックのディレクトリ](https://iamtatsuki05.github.io/StaticLMs/ja/guides/training.html#トークンブロックのディレクトリ))。同梱のほかの設定ファイルも同じ形式で実行できます。

```bash
staticlms train examples/config/train/lm_baseline.yaml                  # 学習可能な入力埋め込み。outputs/lm_baseline に保存
staticlms train examples/config/train/lm_static_tied.yaml               # 入出力の両方で static な表を固定
staticlms train examples/config/train/lm_output_static_2m.yaml          # 出力層で potion-base-2M(幅 64)の行からスコアを計算
staticlms eval examples/config/eval/lm_generation.yaml                  # 生成テキストを 8 層の言語モデルで評価
staticlms eval examples/config/eval/lm.yaml                             # outputs/lm_baseline の dev の CE
staticlms train examples/config/train/lm_baseline_fineweb.yaml          # FineWeb の 1 ファイル(約 706M トークン)で 1 epoch 学習
staticlms train examples/config/train/lm_baseline_fineweb_packed.yaml   # 同じく各文書を切り詰めず packing して学習(trl が必要)
staticlms eval examples/config/eval/lm_fineweb.yaml                     # 評価用 FineWeb ファイルでの dev の CE
```

どちらのコマンドでも、設定ファイルの値はコマンドラインの flag で上書きできます。モデル自体の設定は `--config_overrides`、言語モデル内部の Transformer の設定は `--text_config_overrides`(`n_layer=4` など)で変更します。

```bash
staticlms train examples/config/train/lm_static.yaml --text_config_overrides n_layer=4 --lr_scheduler_type cosine \
    --lr_scheduler_kwargs '{}' --output_dir outputs/l4_cosine
staticlms eval examples/config/eval/lm.yaml --model_name_or_path outputs/l4_cosine \
    --output_file outputs/l4_cosine/eval.json
```

`pip` のみでインストールした場合は、YAML・JSON・TOML のいずれかで設定ファイルを用意してそのパスを渡します(書式は [設定](https://iamtatsuki05.github.io/StaticLMs/ja/guides/configuration.html) を参照)。[examples/config/](examples/config/) のテンプレートをコピーして書き換えるのが手軽です。学習なら [examples/config/train/lm_static.yaml](examples/config/train/lm_static.yaml) をコピーし、`config_name` をローカルにコピーした `lm_static.json` のパスに変更したうえで、`dataset_name` と `dataset_config_name` を手元の dataset に合わせるか、ファイル入力(`.txt`、`.csv`、`.json`、`.parquet`)なら `train_file` と `validation_file` に置き換えてください。`minishlab/potion-base-8M` 以外の model2vec モデルを使う場合は `static_model_name_or_path` も変更します。

```bash
staticlms train path/to/train.yaml
```

`staticlms train --help` と `staticlms eval --help` で全引数をグループごとに確認できます。`staticlms schema train` は学習設定ファイルの JSON Schema を出力するため、エディタでの入力補完や検証に使えます([設定](https://iamtatsuki05.github.io/StaticLMs/ja/guides/configuration.html#設定ファイルの-schemastaticlms-schema) を参照)。

`pip install 'staticlms[serve]'` でインストールすれば、`staticlms serve outputs/lm_static` で学習済みの因果言語モデルを OpenAI 互換の completions API として `127.0.0.1:8000` に公開できます([HTTP での公開](https://iamtatsuki05.github.io/StaticLMs/ja/guides/serving.html) を参照)。

設定ファイルを使わず、以下の Python API から直接扱うことも可能です。

## Python から使う

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

import staticlms  # Auto クラスにモデルを登録

tokenizer = AutoTokenizer.from_pretrained('minishlab/potion-base-8M')
model = AutoModelForCausalLM.from_pretrained('outputs/lm_baseline').eval()
# add_special_tokens=False を省くと末尾に文書の終端を表す [SEP] が付く
ids = tokenizer('the cat sat on', add_special_tokens=False, return_tensors='pt').input_ids

out = model(ids, labels=ids)  # out.loss。out.logits[:, t] が ids[:, t + 1] を予測する
# transformers の generate。top_k=0 で上位 50 トークンに限らず softmax 全体からサンプルする
generated = model.generate(ids, max_new_tokens=20, do_sample=True, temperature=0.7, top_k=0)
print(tokenizer.decode(generated[0]))
```

モデルを新規に構築するときは、`from_model2vec` に model2vec のモデル名またはパスを渡します。読み込んだ埋め込み行列が static 埋め込みの表となり、`vocab_size` と `embedding_size` はそのサイズから決まります。残りのキーワード引数は `StaticLMConfig` の設定項目です。`text_config` を省略した場合はトークン埋め込み表を除いた既定の GPT-2(`GPT2Config` の既定値である幅 768・12 層・dropout 0.1)が使われます。別の Transformer を使うには、`inputs_embeds` を受け取れる transformers モデルの `model_type` と、既定値が 0 でないすべての dropout 率を dict で `text_config` に指定してください。なお、`is_decoder: True` を指定しない BERT のような双方向 Transformer は、予測対象のトークン自体を参照してしまうため、因果言語モデルには使えません。

```python
from transformers import AutoTokenizer

from staticlms import StaticLMForCausalLM

name = 'minishlab/potion-base-8M'
model = StaticLMForCausalLM.from_model2vec(name, input_embedding='static')
model.save_pretrained('my_model')  # static 埋め込みの表も重みと一緒に保存される
AutoTokenizer.from_pretrained(name).save_pretrained('my_model')
```

双方向 Transformer を使う場合は `StaticLMForMaskedLM` で masked language model を構築します。学習後の本体はそのまま文埋め込みモデルとして利用できます([学習と評価](https://iamtatsuki05.github.io/StaticLMs/ja/guides/training.html#文埋め込みモデルとして使う))。

```python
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
model = StaticLMForMaskedLM.from_model2vec(name, input_embedding='static', text_config=bert).eval()
inputs = tokenizer('the cat sat on the [MASK] .', return_tensors='pt')  # token_type_ids も含む
logits = model(**inputs).logits  # (1, T, V)。logits[:, t] が位置 t のトークンのスコアを表す
```

`model.to_static_model(tokenizer)` を呼ぶと、各トークンから Transformer への入力ベクトルが model2vec の `StaticModel` の行として書き出され、model2vec や sentence-transformers から読み込めます([学習と評価](https://iamtatsuki05.github.io/StaticLMs/ja/guides/training.html#トークンの行を-model2vec-に書き出す))。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/StaticLMs/main/docs/_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="StaticLMs と周辺ライブラリの関係図です。StaticLMs は静的な表を model2vec から読み込み(load_static_table)、各トークンの行を model2vec モデルの形式で書き出せます(to_static_model)。sentence-transformers は masked LM の学習済み本体(StaticLMModel)を文埋め込みモデルとして読み込み、全体は Transformers(PreTrainedModel、AutoModel、Trainer、GPT-2・BERT の本体)を基盤としています。" src="https://raw.githubusercontent.com/iamtatsuki05/StaticLMs/main/docs/_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>

## CPU で生成する

RWKV-7 の body(`mixer_body`)を用いる因果言語モデルは固定サイズの状態を保持するため、系列長によらず 1 token あたり一定の計算量で生成できます。`pip install 'staticlms[onnx] @ git+https://github.com/iamtatsuki05/StaticLMs.git'` でインストールすると、ONNX Runtime を介して CPU 上で推論できます。

```python
from staticlms import StaticLMTextGenerator, export_onnx_model

export_onnx_model('path/to/model')  # 1 つの weights.bin を共有する 4 つの graph を path/to/model/onnx/ に書き出す
generator = StaticLMTextGenerator.from_pretrained(
    'path/to/model', backend='onnx', model_kwargs={'num_threads': 1}, add_start_token=True
)
print(generator('the history of', max_new_tokens=32)[0])
```

この backend は prompt を 64 token と 16 token のチャンク単位で処理したあと、引き継いだ状態から 1 回の呼び出しにつき 1 token ずつ生成します。既定の float32 で選ばれる greedy の token 列は PyTorch backend(`backend='torch'`)と同じです。`add_start_token=True` を指定すると、学習時に各テキストの先頭へ置いた開始 token(potion の tokenizer では `[CLS]`)が prompt の先頭に付与されます。リポジトリの研究用 trainer で学習したモデルのように config に `text_start_token_id` の記録がない場合、この引数を省略するとエラーになります。

`export_dynamic_quantized_onnx_model('path/to/model', layers='output')` で出力層を int8 量子化した graph を書き出し、`model_kwargs={'quantize': 'output'}` を渡すとその graph で推論します(明示しない限り量子化 graph は使われません)。上位 2 つの token のスコアが僅差の位置では、PyTorch とは別の token が選ばれる場合があります。1.41B token で学習した 2 つのモデル(幅 128・2 層と幅 384・6 層)について、評価用 FineWeb ファイルの 2,048 token×32 block を `staticlms eval --backend onnx` で各 1 回測定したところ、検証用データの損失は 1 token あたりそれぞれ 0.0019 nats と 0.0013 nats 上昇しました。同じ条件で float32 の graph の損失は PyTorch と 1 token あたり 4e-7 nats 以内で一致しています。手元の環境で float32 と int8 の実行時間を計測するには、次の `library_parity.py` を `--quantize output` の有無を変えて実行してください。

[examples/generate_rwkv7_cpu.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/generate_rwkv7_cpu.py) はコマンドラインから同様の生成を行って PyTorch との結果を比較するスクリプトです。また [research/tools/library_parity.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/tools/library_parity.py) では、リポジトリの研究用ツール(`research/tools/cpu_speed.py`)と生成 token および 1 token あたりの時間を比較できます。書き出されるファイル構成の詳細は [CPU での速い生成](https://iamtatsuki05.github.io/StaticLMs/ja/guides/generation.html#rwkv-7-の-body) を参照してください。

## 例

[examples/](https://github.com/iamtatsuki05/StaticLMs/tree/main/examples) には CPU でそのまま動かせる短い script を収録しています。各 script は冒頭で依存パッケージを宣言しているため、`uv run examples/<script>.py` だけで必要な依存関係ごと実行でき、既定では公開モデルと公開データセットを使用します。

- [train_causal_lm.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/train_causal_lm.py): model2vec モデルから因果言語モデルを構築し、`StaticLMTrainer` で学習・保存してテキストを生成します。
- [train_masked_lm.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/train_masked_lm.py): masked language model を学習し、本体を sentence-transformers のモデルとして保存します。
- [evaluate_embeddings.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/evaluate_embeddings.py): sentence-transformers の `EmbeddingSimilarityEvaluator` を使い、STS-B で文埋め込みモデルを評価します。
- [export_model2vec.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/export_model2vec.py): `to_static_model` でモデルの各トークンの入力ベクトルを model2vec 形式で書き出します。
- [generate_onnx.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/generate_onnx.py): 因果言語モデルを ONNX に書き出し、`StaticLMGenerator` の `torch` と `onnx` で生成します。
- [generate_rwkv7_cpu.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/generate_rwkv7_cpu.py): RWKV-7 の body を持つモデルを ONNX に書き出し、float32 または int8 出力層を使って CPU でテキストを生成します。

## 主な設定

`model_type` とそれに続くモデル項目はモデル config の JSON(`examples/config/model/*.json`)または `--config_overrides` で指定します。表の最後の行は学習時の引数です。

| 設定 | 値 |
|---|---|
| `model_type` | `static_lm`(既定は因果言語モデル、`mlm: true` で学習すると masked language model) |
| `input_embedding`(`static_lm`) | `learned`、`learned_proj`、`static`、`static_direct`、`static_small`、`static_unit`、`small_only`、`static_init` |
| `input_proj_init` | `random`(既定値)。`static` と `learned_proj` の正方射影には `identity` も指定可能 |
| `output_embedding`(`static_lm`) | `learned`、`static`、`static_small`、`static_init`、`small_only`、`tied` |
| `lr_scheduler_type` | `warmup_stable_decay`(既定。`lr_scheduler_kwargs` 省略時は最後の 30% の step で線形減衰)、または transformers の任意の scheduler。省略時は WSD が使われるため、Trainer 既定の線形減衰を使う場合は `lr_scheduler_type: linear` を明示する |

## ドキュメント

- [構成](https://iamtatsuki05.github.io/StaticLMs/ja/conceptual/architecture.html): テンソルの形状、因果言語モデルと masked language model、registry の仕組み
- [StaticLMs と model2vec、sentence-transformers](https://iamtatsuki05.github.io/StaticLMs/ja/conceptual/positioning.html): 各ライブラリが static な表から計算するものと、モデルの相互変換
- [設定](https://iamtatsuki05.github.io/StaticLMs/ja/guides/configuration.html): 設定ファイルとフラグの優先順位、各引数の参照先、設定ファイルの JSON Schema
- [学習と評価](https://iamtatsuki05.github.io/StaticLMs/ja/guides/training.html): Trainer、scheduler、optimizer、記録される指標、評価結果の JSON
- [CPU での速い生成](https://iamtatsuki05.github.io/StaticLMs/ja/guides/generation.html): `StaticLMGenerator`、ONNX backend、int8 量子化、スレッド数
- [HTTP での公開](https://iamtatsuki05.github.io/StaticLMs/ja/guides/serving.html): `staticlms serve`、OpenAI 互換 completions API、同時リクエストの処理
- [実験の追跡](https://iamtatsuki05.github.io/StaticLMs/ja/guides/tracking.html): W&B と TensorBoard、run 名、オフライン実行
- [複数 GPU での学習](https://iamtatsuki05.github.io/StaticLMs/ja/guides/distributed.html): グローバルバッチサイズを保った複数 GPU 学習、DDP、DeepSpeed ZeRO、`torch.compile`
- [拡張](https://iamtatsuki05.github.io/StaticLMs/ja/guides/extending.html): 別の Transformer、入出力の埋め込み方式、head、生成 backend の追加方法
- [API リファレンス](https://iamtatsuki05.github.io/StaticLMs/en/api/models.html)(英語): モデル、trainer、generator、評価、static 埋め込み表の API

英語版ドキュメントは[英語のサイト](https://iamtatsuki05.github.io/StaticLMs/en/)にあります。研究用モデル、予備実験の再現手順、AutoTP の測定結果は [research/README_JA.md](research/README_JA.md) にまとめています。

## 開発

```bash
uv run tox                  # ruff check、ruff format --check、mypy、research/ の mypy(lint-research)、pytest -n auto、ドキュメントのビルド
sh scripts/build_docs.sh    # ドキュメントだけを docs/_build/html にビルド
```

開発フロー、ドキュメントサイトの公開、リリース手順は [CONTRIBUTING.md](CONTRIBUTING.md)(英語)を参照してください。

## ディレクトリ

```
examples/  学習・評価・書き出し・生成のサンプル script。config/ に model/ の JSON、train/ と eval/ の YAML、
           train/ds_config/ の DeepSpeed 設定 JSON を収録
scripts/   build_docs.sh
src/staticlms/
  models/            言語モデル(static_lm/)、RWKV-7 の body(mixer_body/)、入出力の埋め込み
  static_table.py    static 埋め込み表の読み込みと正規化
  data.py            transformers の run_clm.py と同様のテキスト分割処理(datasets、group_texts)、
                     packing された行、トークンブロックのディレクトリ
  data_collator.py   packing された行の collator
  trainer.py         Trainer のサブクラス
  training_args.py   StaticLMTrainingArguments と分散学習の検証
  optimization.py    Muon optimizer
  evaluation.py      評価指標の計算
  cli/               引数解析、tokenize()(staticlms tokenize)、train()(staticlms train)、
                     evaluate()(staticlms eval)、completions サーバ(staticlms serve)
tests/     src/staticlms/ と同じディレクトリ構成。学習 run のテストは tests/cli/ の fixture を共有
docs/      ドキュメントのソース。docs/en/ に英語版、docs/ja/ に日本語版
research/  パッケージ外のコード: 研究用モデル(staticlms_research/)、設定とテスト、タグ archive/prelim-2026-12-04 に
           保存された予備実験の試作コードとの数値一致検証(tools/)
```

## 引用

StaticLMs の論文はまだ公開されていません。論文が公開されるまでは以下の仮のエントリでソフトウェアとして引用してください(公開後に論文の書誌情報へ差し替えます)。

```bibtex
@misc{staticlms2026,
  title  = {{StaticLMs}},
  author = {{The StaticLMs authors}},
  year   = {2026},
  note   = {Software. The accompanying paper is not published yet.},
  url    = {https://github.com/iamtatsuki05/StaticLMs}
}
```

## ライセンス

MIT
