<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/logo/lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/logo/lockup-light.svg">
    <img alt="StaticLM" src="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/readme/pypi-logo.png" width="360">
  </picture>
</p>

<p align="center">static 埋め込みを土台にした軽量な言語モデル</p>

<p align="center">
  <a href="https://github.com/iamtatsuki05/staticlm/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/iamtatsuki05/staticlm/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://iamtatsuki05.github.io/staticlm/"><img alt="Documentation" src="https://img.shields.io/website?url=https%3A%2F%2Fiamtatsuki05.github.io%2Fstaticlm%2F&label=docs"></a>
  <a href="https://github.com/iamtatsuki05/staticlm/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/github/license/iamtatsuki05/staticlm"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue">
</p>

<p align="center"><a href="README.md">English</a> / 日本語</p>

- ドキュメント: <https://iamtatsuki05.github.io/staticlm/ja/>(ガイド。API リファレンスは英語版の <https://iamtatsuki05.github.io/staticlm/en/> にあります)
- リポジトリ: <https://github.com/iamtatsuki05/staticlm>
- Issues: <https://github.com/iamtatsuki05/staticlm/issues>
- 変更履歴: [CHANGELOG.md](CHANGELOG.md)(英語)

StaticLM は、static 埋め込み(model2vec)を土台にした小さな文生成モデルのライブラリです。CPU で速く動く軽い言語モデルを目標にしています。主となるモデルは因果言語モデルです。

- **言語モデル**(`StaticLMForCausalLM`、`model_type: static_lm`): テキストの長いブロックを読む通常の因果言語モデルです。Transformer には Hugging Face のどのモデル(既定は GPT-2)でも使え、`inputs_embeds` から入力を渡します。入力の埋め込みは、学習するもの(基準)か、固定した static な表(単独、または小さな学習する表と組み合わせる。予備実験の実験 C)から選べます。
- **masked language model**(`StaticLMForMaskedLM`、`model_type: static_lm` を `mlm: true` で学習): 同じ入力の埋め込みを、BERT や ModernBERT のような双方向の Transformer に渡します。学習した本体は sentence-transformers の文埋め込みモデルとして使えます。`StaticLMForSequenceClassification` を使えば、GLUE のような分類や回帰のタスクで fine-tuning できます。

予備実験の研究用のモデル(文中のトークンの static 埋め込みの和から文を生成する ReScan デコーダと、二段の言語モデル)は、パッケージには含めていません。専用の入口と設定とともに [research/](research/) に置いています。

どのモデルも Hugging Face の `PreTrainedModel` なので、`save_pretrained` / `from_pretrained` での保存と読み込み、`AutoModelForCausalLM`(masked language model は `AutoModelForMaskedLM`)からの読み込み(どちらの本体も `AutoModel` から読めます)、`transformers.Trainer` での学習がそのまま使えます。1 回の実験の条件は、設定ファイル(YAML、JSON、TOML)1 つにまとまっています。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/diagrams/overview-dark.svg">
    <img alt="トークン「cat」を、凍結した静的な表(static_table)の 1 行として引きます。その行が入力の埋め込みになり、学習する Transformer(text_model)を通ったあと、出力層(lm_head)が表の各行との内積で語彙全体を採点し、次のトークン「sat」を選びます。input_embedding と output_embedding を static にした場合の図です。" src="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/diagrams/overview-light.svg" width="830">
  </picture>
</p>

## インストール

```bash
pip install git+https://github.com/iamtatsuki05/staticlm.git
pip install 'staticlm[tracking] @ git+https://github.com/iamtatsuki05/staticlm.git'   # W&B と TensorBoard も入れる
pip install 'staticlm[distributed] @ git+https://github.com/iamtatsuki05/staticlm.git'   # DeepSpeed も入れる(Linux + CUDA)
pip install 'staticlm[model2vec] @ git+https://github.com/iamtatsuki05/staticlm.git'   # model2vec も入れる(to_static_model 用)
pip install 'staticlm[packing] @ git+https://github.com/iamtatsuki05/staticlm.git'   # trl も入れる(packing 用)
pip install 'staticlm[onnx] @ git+https://github.com/iamtatsuki05/staticlm.git'      # ONNX Runtime も入れる(StaticLMGenerator の backend='onnx' 用)
pip install 'staticlm[serve] @ git+https://github.com/iamtatsuki05/staticlm.git'     # FastAPI と Uvicorn も入れる(staticlm serve 用)
```

開発する場合:

```bash
git clone https://github.com/iamtatsuki05/staticlm.git
cd staticlm
uv sync
```

Python 3.12 以上が必要です。

## 使い方

clone したリポジトリのルートで実行してください。`examples/config/` は wheel に含まれません。

```bash
staticlm train examples/config/train/lm_static.yaml                    # WikiText-103 をトークン化して学習。outputs/lm_static に保存する
staticlm eval examples/config/eval/lm.yaml --model_name_or_path outputs/lm_static \
    --output_file outputs/lm_static/eval.json                          # dev の CE
```

transformers の `run_clm.py` と同じく、どちらのコマンドも `datasets` でテキストを読み(`dataset_name`、または `train_file` と `validation_file`)、static なモデルの tokenizer でトークン化して、`block_size` トークンずつのブロックに切ります。トークン化したブロックは `HF_DATASETS_CACHE`(既定は `~/.cache/huggingface/datasets`)にキャッシュします。[学習と評価](https://iamtatsuki05.github.io/staticlm/ja/guides/training.html#データ) を参照してください。`staticlm tokenize` はファイルのブロックを 1 トークンあたり 2 バイトで一度だけ保存し、`train_blocks` と `validation_blocks` はそれをテキストの代わりに読みます([トークンブロックのディレクトリ](https://iamtatsuki05.github.io/staticlm/ja/guides/training.html#トークンブロックのディレクトリ))。ほかの設定も同じデータを読みます。

```bash
staticlm train examples/config/train/lm_baseline.yaml                  # 学習する入力の埋め込み。outputs/lm_baseline に保存する
staticlm train examples/config/train/lm_static_tied.yaml               # 入力と出力の両方で static な表を固定する
staticlm train examples/config/train/lm_output_static_2m.yaml          # 出力は potion-base-2M の幅 64 の行と照合する
staticlm eval examples/config/eval/lm_generation.yaml                  # 生成した文を 8 層の言語モデルで採点する
staticlm eval examples/config/eval/lm.yaml                             # outputs/lm_baseline の dev の CE
staticlm train examples/config/train/lm_baseline_fineweb.yaml          # FineWeb のファイル 1 つ(約 706M トークン)で 1 epoch 学習する
staticlm train examples/config/train/lm_baseline_fineweb_packed.yaml   # 同じ学習を、文書を丸ごと詰めて行う(trl が必要)
staticlm eval examples/config/eval/lm_fineweb.yaml                     # 学習に使っていない FineWeb のファイルでの dev の CE
```

どちらのコマンドも、ファイルの値はコマンドラインの flag で上書きできます。モデルの config の項目は `--config_overrides` で、言語モデルの Transformer の項目は `--text_config_overrides`(たとえば `n_layer=4`)で変えます。

```bash
staticlm train examples/config/train/lm_static.yaml --text_config_overrides n_layer=4 --lr_scheduler_type cosine \
    --lr_scheduler_kwargs '{}' --output_dir outputs/l4_cosine
staticlm eval examples/config/eval/lm.yaml --model_name_or_path outputs/l4_cosine \
    --output_file outputs/l4_cosine/eval.json
```

`pip` だけで入れた場合は、設定ファイル(YAML、JSON、TOML。[設定](https://iamtatsuki05.github.io/staticlm/ja/guides/configuration.html) を参照)を自分で用意してそのパスを渡します。`staticlm train` と `staticlm eval` はどちらも設定ファイルを 1 つ受け取るので、[examples/config/](examples/config/) のファイルを写して使ってください。学習なら [examples/config/train/lm_static.yaml](examples/config/train/lm_static.yaml) を写し、`dataset_name` と `dataset_config_name` を手元の dataset に書き換えるか、テキストのファイル(`.txt`、`.csv`、`.json`、`.parquet`)なら代わりに `train_file`(と `validation_file`)を書きます。`config_name: examples/config/model/lm_static.json` は、そのファイルを写したものに置き換えます。表を `minishlab/potion-base-8M` 以外の model2vec のモデルから取るときは `static_model_name_or_path` も変えます。

```bash
staticlm train path/to/train.yaml
```

`staticlm train --help` と `staticlm eval --help` は全引数を群ごとに表示します。`staticlm schema train` は学習の設定ファイルの JSON Schema を出力し、エディタはこれで設定ファイルを補完・検査できます([設定](https://iamtatsuki05.github.io/staticlm/ja/guides/configuration.html#設定ファイルの-schemastaticlm-schema) を参照)。

`staticlm serve outputs/lm_static` は、学習した因果言語モデルを OpenAI 互換の completions API で `127.0.0.1:8000` に公開します。`pip install 'staticlm[serve]'` が必要です([HTTP での公開](https://iamtatsuki05.github.io/staticlm/ja/guides/serving.html) を参照)。

設定ファイルを使わずに、下の Python API から使うこともできます。

## Python から使う

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

import staticlm  # Auto のクラスに登録される

tokenizer = AutoTokenizer.from_pretrained('minishlab/potion-base-8M')
model = AutoModelForCausalLM.from_pretrained('outputs/lm_baseline').eval()
# add_special_tokens=False にしないと、プロンプトの末尾に新しい文書の始まりを表す [SEP] が付く
ids = tokenizer('the cat sat on', add_special_tokens=False, return_tensors='pt').input_ids

out = model(ids, labels=ids)  # out.loss。out.logits[:, t] が ids[:, t + 1] を予測する
# transformers の generate。top_k=0 で、確率の高い 50 トークンだけでなく softmax 全体からサンプルする
generated = model.generate(ids, max_new_tokens=20, do_sample=True, temperature=0.7, top_k=0)
print(tokenizer.decode(generated[0]))
```

モデルを新しく作る場合は、`from_model2vec` で model2vec のモデルから始めます。その埋め込み行列が static 埋め込みの表になり、`vocab_size` と `embedding_size` を決めます。ほかのキーワードは `StaticLMConfig` の項目です。`text_config` を渡さなければ、Transformer は `GPT2Config` の既定値どおりの GPT-2(幅 768 の 12 層、dropout 0.1)で、トークンの表だけを除きます。`text_config` には `inputs_embeds` を受け取る transformers のモデルならどれでも書けます。dict には `model_type` と、既定値が 0 でない dropout の率をすべて書きます。`is_decoder: True` を付けない BERT のような双方向の Transformer は、採点されるトークンを見てしまうので因果言語モデルになりません。

```python
from transformers import AutoTokenizer

from staticlm import StaticLMForCausalLM

name = 'minishlab/potion-base-8M'
model = StaticLMForCausalLM.from_model2vec(name, input_embedding='static')
model.save_pretrained('my_model')  # static 埋め込みの表も重みと一緒に保存される
AutoTokenizer.from_pretrained(name).save_pretrained('my_model')
```

双方向の Transformer からは masked language model を作ります。学習した本体は文埋め込みモデルになります([学習と評価](https://iamtatsuki05.github.io/staticlm/ja/guides/training.html#文埋め込みモデルとして使う))。

```python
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
model = StaticLMForMaskedLM.from_model2vec(name, input_embedding='static', text_config=bert).eval()
inputs = tokenizer('the cat sat on the [MASK] .', return_tensors='pt')  # token_type_ids も含む
logits = model(**inputs).logits  # (1, T, V)。logits[:, t] はトークン t 自身を採点する
```

`model.to_static_model(tokenizer)` は、各トークンが Transformer の入力に寄与するベクトルを、model2vec の `StaticModel` の行として書き出します。model2vec と sentence-transformers で読めます([学習と評価](https://iamtatsuki05.github.io/staticlm/ja/guides/training.html#トークンの行を-model2vec-に書き出す))。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="中央が StaticLM です。静的な表を model2vec から読み込み(load_static_table)、トークンごとの行を model2vec のモデルとして書き出せます(to_static_model)。sentence-transformers は、masked LM の本体(StaticLMModel)を文の埋め込みのモデルとして読み込みます。全体は Transformers(PreTrainedModel、AutoModel、Trainer、GPT-2 と BERT の本体)の上に作られています。" src="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>

## CPU で生成する

RWKV-7 の body(`mixer_body`)の因果言語モデルは大きさが一定の状態を持つので、新しい token 1 つの計算量はどの位置でも同じです。`pip install 'staticlm[onnx] @ git+https://github.com/iamtatsuki05/staticlm.git'` で入れると、ONNX Runtime を使って CPU で生成できます。

```python
from staticlm import StaticLMTextGenerator, export_onnx_model

export_onnx_model('path/to/model')  # path/to/model/onnx/ に、1 つの weights.bin を共有する 4 つの graph を書く
generator = StaticLMTextGenerator.from_pretrained(
    'path/to/model', backend='onnx', model_kwargs={'num_threads': 1}, add_start_token=True
)
print(generator('the history of', max_new_tokens=32)[0])
```

この backend は prompt を 64 token と 16 token のチャンクで読み、そのあとは持ち越した状態から 1 回の呼び出しで 1 token ずつ生成します。既定の float32 では、PyTorch の backend(`backend='torch'`)と同じ greedy の token を選びます。`add_start_token=True` は、学習ですべてのテキストの前に置いた開始 token(potion の tokenizer では `[CLS]`)を prompt の前に置きます。config に `text_start_token_id` の記録がないモデル(リポジトリの研究用の trainer で学習したものなど)は、これを渡さないとエラーになります。

`export_dynamic_quantized_onnx_model('path/to/model', layers='output')` は、出力層を int8 にした同じ graph を書き出し、`model_kwargs={'quantize': 'output'}` でそれを使います。自動で選ばれることはありません。上位 2 つの点数が近い位置では、PyTorch と違う token を選ぶことがあります。1.41B token で学習した 2 つのモデル(幅 128・2 層と幅 384・6 層)では、検証用データの損失が 1 token あたり 0.0019 と 0.0013 nats 上がりました。`staticlm eval --backend onnx` で、学習に使っていない FineWeb のファイルの 2,048 token の block 32 個を、各 1 回測った値です。float32 の graph の損失は、PyTorch との差が 1 token あたり 4e-7 nats 以内でした。自分の機械で float32 と int8 の時間を測るには、下の `library_parity.py` を `--quantize output` の有無で実行してください。

[examples/generate_rwkv7_cpu.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/generate_rwkv7_cpu.py) は同じことをコマンドラインから行い、PyTorch と比べます。[research/tools/library_parity.py](https://github.com/iamtatsuki05/staticlm/blob/main/research/tools/library_parity.py) は、リポジトリの研究用ツール(`research/tools/cpu_speed.py`)と token と 1 token あたりの時間を比べます。ファイルの中身は [CPU での速い生成](https://iamtatsuki05.github.io/staticlm/ja/guides/generation.html#rwkv-7-の-body) にあります。

## 例

[examples/](https://github.com/iamtatsuki05/staticlm/tree/main/examples) に、CPU で動く短い script があります。各 script は依存を冒頭に宣言しているので、`uv run examples/<script>.py` で依存ごと入れて動きます。既定では公開のモデルとデータセットを読みます。

- [train_causal_lm.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/train_causal_lm.py): model2vec のモデルから因果言語モデルを作り、`StaticLMTrainer` で学習して保存し、生成する。
- [train_masked_lm.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/train_masked_lm.py): masked language model を学習し、本体を sentence-transformers のモデルとして保存する。
- [evaluate_embeddings.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/evaluate_embeddings.py): sentence-transformers のモデルを、sentence-transformers の `EmbeddingSimilarityEvaluator` で STS-B を使って評価する。
- [export_model2vec.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/export_model2vec.py): `to_static_model` でモデルのトークンの行を model2vec に書き出す。
- [generate_onnx.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/generate_onnx.py): 因果言語モデルを ONNX に書き出し、`StaticLMGenerator` の `torch` と `onnx` で生成する。
- [generate_rwkv7_cpu.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/generate_rwkv7_cpu.py): RWKV-7 の body のモデルを ONNX に書き出し、CPU で文字列から文字列を生成する。float32 か、出力層を int8 にした形で動かす。

## 選べるもの

`model_type` とその下のモデルの項目は、モデルの config の JSON(`examples/config/model/*.json`)か `config_overrides` で指定します。最後の行は学習の引数です。

| 設定 | 値 |
|---|---|
| `model_type` | `static_lm`(言語モデル。`mlm: true` で学習すると masked language model) |
| `input_embedding`(`static_lm`) | `learned`、`static`、`static_small`、`static_unit`、`small_only`、`static_init` |
| `output_embedding`(`static_lm`) | `learned`、`static`、`static_small`、`static_init`、`small_only` |
| `lr_scheduler_type` | `warmup_stable_decay`(既定。`lr_scheduler_kwargs` がなければ最後の 30% の step で線形に下げる)、transformers の他の scheduler。schedule を指定しない run は Trainer の `linear` ではなく WSD で学習する。`linear` にするには `lr_scheduler_type: linear` を指定する |

## 文書

- [構成](https://iamtatsuki05.github.io/staticlm/ja/conceptual/architecture.html): データの形、言語モデルと masked language model、registry
- [StaticLM と model2vec、sentence-transformers](https://iamtatsuki05.github.io/staticlm/ja/conceptual/positioning.html): それぞれが static な表から計算するもの、モデルの相互の移し方
- [設定](https://iamtatsuki05.github.io/staticlm/ja/guides/configuration.html): 設定ファイルとフラグの組み合わせ方、各引数の説明の参照先、設定ファイルの schema
- [学習と評価](https://iamtatsuki05.github.io/staticlm/ja/guides/training.html): Trainer、scheduler、optimizer、log する指標、結果の JSON
- [CPU での速い生成](https://iamtatsuki05.github.io/staticlm/ja/guides/generation.html): `StaticLMGenerator`、ONNX の backend、int8 への量子化、スレッド数
- [HTTP での公開](https://iamtatsuki05.github.io/staticlm/ja/guides/serving.html): `staticlm serve`、OpenAI 互換の completions API、同時のリクエスト
- [実験の追跡](https://iamtatsuki05.github.io/staticlm/ja/guides/tracking.html): W&B と TensorBoard、run の名前、オフライン
- [複数 GPU での学習](https://iamtatsuki05.github.io/staticlm/ja/guides/distributed.html): 全体の batch を固定した GPU の追加、DDP、DeepSpeed の ZeRO、torch.compile
- [拡張](https://iamtatsuki05.github.io/staticlm/ja/guides/extending.html): 別の Transformer、入力と出力の埋め込み、head の足し方
- [API リファレンス](https://iamtatsuki05.github.io/staticlm/en/api/models.html)(英語): モデル、trainer、generator、評価、static な表

英語版は[英語のサイト](https://iamtatsuki05.github.io/staticlm/en/)にあります。研究用のモデル、予備実験の再現、AutoTP は [research/README_JA.md](research/README_JA.md) にまとめています。

## 開発

```bash
uv run tox                  # ruff check、ruff format --check、mypy、research/ の mypy(lint-research)、pytest -n auto、ドキュメントのビルド
sh scripts/build_docs.sh    # ドキュメントだけを docs/_build/html にビルド
```

開発の流れ、ドキュメントのサイト、リリースの手順は [CONTRIBUTING.md](CONTRIBUTING.md)(英語)にあります。

## ディレクトリ

```
examples/  学習、評価、書き出し、生成の script。config/ に model/ の JSON、train/ と eval/ の YAML、
           train/ds_config/ の DeepSpeed の JSON
scripts/   build_docs.sh
src/staticlm/
  models/            言語モデル(static_lm/)、入力と出力の埋め込み
  static_table.py    static 埋め込みの表
  data.py            テキストからトークンのブロックを作る(datasets、group_texts)。transformers の run_clm.py と同じ。packing した行と、トークンブロックのディレクトリも扱う
  data_collator.py   packing した行の collator
  trainer.py         Trainer の派生
  optimization.py    Muon の optimizer
  evaluation.py      指標
  cli/               引数、分散学習の検査、tokenize()(staticlm tokenize)、train()(staticlm train)、
                     evaluate()(staticlm eval)、completions のサーバ(staticlm serve)
tests/     src/staticlm/ と同じ木構造。学習の run のテストは tests/cli/ の fixture を共有する
docs/      文書。docs/en/ に英語版、docs/ja/ に日本語版
research/  パッケージに含めないもの: 研究用のモデル(staticlm_research/)、その設定とテスト、予備実験の試作コードとの
           一致の確認(tools/)。試作コードはタグ archive/prelim-2026-12-04 に残してある
```

## 引用

StaticLM の論文はまだ発表していません。発表までは、下の項目でソフトウェアとして引用してください。この項目は仮のもので、論文の発表後にその項目に置き換えます。

```bibtex
@misc{staticlm2026,
  title  = {{StaticLM}},
  author = {{The StaticLM authors}},
  year   = {2026},
  note   = {Software. The accompanying paper is not published yet.},
  url    = {https://github.com/iamtatsuki05/staticlm}
}
```

## ライセンス

MIT
