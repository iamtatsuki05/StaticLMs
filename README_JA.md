<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/logo/lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/logo/lockup-light.svg">
    <img alt="staticlm" src="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/readme/pypi-logo.png" width="360">
  </picture>
</p>

<p align="center">static 埋め込みを土台にした軽量な言語モデル</p>

<p align="center">
  <a href="https://github.com/iamtatsuki05/staticlm/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/iamtatsuki05/staticlm/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/iamtatsuki05/staticlm/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/github/license/iamtatsuki05/staticlm"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue">
</p>

<p align="center"><a href="README.md">English</a> / 日本語</p>

- ドキュメント: <https://iamtatsuki05.github.io/staticlm/>(ガイドと API リファレンス。日本語のページもあります)
- リポジトリ: <https://github.com/iamtatsuki05/staticlm>
- Issues: <https://github.com/iamtatsuki05/staticlm/issues>
- 変更履歴: [CHANGELOG.md](CHANGELOG.md)(英語)

staticlm は、static 埋め込み(model2vec)を土台にした小さな文生成モデルのライブラリです。CPU で速く動く軽い言語モデルを目標にしています。主となるモデルは因果言語モデルです。

- **言語モデル**(`StaticLMForCausalLM`、`model_type: static_lm`): テキストの長いブロックを読む通常の因果言語モデルです。Transformer には Hugging Face のどのモデル(既定は GPT-2)でも使え、`inputs_embeds` から入力を渡します。入力の埋め込みは、学習するもの(基準)か、固定した static な表(単独、または小さな学習する表と組み合わせる。予備実験の実験 C)から選べます。
- **masked language model**(`StaticLMForMaskedLM`、`model_type: static_lm` を `mlm: true` で学習): 同じ入力の埋め込みを、BERT や ModernBERT のような双方向の Transformer に渡します。学習した本体は sentence-transformers の文埋め込みモデルとして使えます。

研究用のモデルが 2 つ、`staticlm.experimental` に入っています。

- **ReScan デコーダ**(`ReScanDecoder`、`model_type: rescan`): 文ベクトル(文中のトークンの static 埋め込みの和)から元の文を生成します。文ベクトルで条件づけた小さな因果モデル(Transformer、GRU、LSTM)です。`residual` の条件づけでは、位置 `t` に「ベクトルのうち、それまでに出したトークンでまだ説明されていない部分」を渡します。
- **二段の言語モデル**(`SpanLM`、`model_type: span_lm`): 計画器が続く数トークンの和のベクトルを予測し、浅い実現器がそのトークンを出します(実験 A)。`plan: flow` では、ベクトルを予測する代わりに flow matching でサンプルします(実験 B)。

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
```

開発する場合:

```bash
git clone https://github.com/iamtatsuki05/staticlm.git
cd staticlm
uv sync
```

Python 3.12 以上が必要です。

## 使い方

clone したリポジトリのルートで実行してください。`config/` は wheel に含まれません。

```bash
staticlm-train config/train/default.yaml                      # WikiText-103 をトークン化して学習。outputs/default/final に保存する
staticlm-eval config/eval/default.yaml                        # dev の指標を outputs/default/eval.json に書く
```

transformers の `run_clm.py` と同じく、どちらのコマンドも `datasets` でテキストを読み(`dataset_name`、または `train_file` と `validation_file`)、static なモデルの tokenizer でトークン化して、`block_size` トークンずつのブロックに切ります。トークン化したブロックは `HF_DATASETS_CACHE`(既定は `~/.cache/huggingface/datasets`)にキャッシュします。[docs/ja/training.md](docs/ja/training.md#データ) を参照してください。言語モデルも同じデータを読みます。

```bash
staticlm-train config/train/lm_baseline.yaml                  # 学習する入力の埋め込み。outputs/lm_baseline/final に保存する
staticlm-train config/train/lm_static.yaml                    # 入力の埋め込みを static な表に固定する
staticlm-train config/train/lm_static_tied.yaml               # 入力と出力の両方で static な表を固定する
staticlm-train config/train/lm_output_static_2m.yaml          # 出力は potion-base-2M の幅 64 の行と照合する
staticlm-train config/train/lm_span.yaml                      # 計画器 + 実現器
staticlm-train config/train/lm_flow.yaml                      # flow matching のサンプラー + 実現器
staticlm-eval config/eval/lm_generation.yaml                  # 生成した文を 8 層の言語モデルで採点する
staticlm-eval config/eval/lm.yaml                             # outputs/lm_baseline/final の dev の CE
staticlm-train config/train/lm_baseline_fineweb.yaml          # FineWeb のファイル 1 つ(約 706M トークン)で 1 epoch 学習する
staticlm-train config/train/lm_baseline_fineweb_packed.yaml   # 同じ学習を、文書を丸ごと詰めて行う(trl が必要)
staticlm-eval config/eval/lm_fineweb.yaml                     # 学習に使っていない FineWeb のファイルでの dev の CE
```

どちらのコマンドも、ファイルの値はコマンドラインの flag で上書きできます。モデルの config の項目は `--config_overrides` で、言語モデルの Transformer の項目は `--text_config_overrides`(たとえば `n_layer=4`)で変えます。

```bash
staticlm-train config/train/default.yaml --config_overrides conditioning=raw --lr_scheduler_type cosine \
    --lr_scheduler_kwargs '{}' --output_dir outputs/raw_cosine
staticlm-eval config/eval/default.yaml --model_name_or_path outputs/raw_cosine/final \
    --output_file outputs/raw_cosine/eval.json
```

`pip` だけで入れた場合は、設定ファイル(YAML、JSON、TOML。[docs/ja/configuration.md](docs/ja/configuration.md) を参照)を自分で用意してそのパスを渡します。`staticlm-train` と `staticlm-eval` はどちらも設定ファイルを 1 つ受け取るので、[config/](config/) のファイルを写して使ってください。学習なら [config/train/default.yaml](config/train/default.yaml) を写し、`dataset_name` と `dataset_config_name` を手元の dataset に書き換えるか、テキストのファイル(`.txt`、`.csv`、`.json`、`.parquet`)なら代わりに `train_file`(と `validation_file`)を書きます。`config_name: config/model/rescan.json` は、そのファイルを写したものか、既定値が同じ `model_type: rescan` に置き換えます。表を `minishlab/potion-base-8M` 以外の model2vec のモデルから取るときは `static_model_name_or_path` も変えます。

```bash
staticlm-train path/to/train.yaml
```

設定ファイルを使わずに、下の Python API から使うこともできます。

## Python から使う

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

import staticlm  # Auto のクラスに登録される

tokenizer = AutoTokenizer.from_pretrained('minishlab/potion-base-8M')
model = AutoModelForCausalLM.from_pretrained('outputs/lm_baseline/final').eval()
# add_special_tokens=False にしないと、プロンプトの末尾に新しい文書の始まりを表す [SEP] が付く
ids = tokenizer('the cat sat on', add_special_tokens=False, return_tensors='pt').input_ids

out = model(ids, labels=ids)  # out.loss。out.logits[:, t] が ids[:, t + 1] を予測する
# transformers の generate。top_k=0 で、確率の高い 50 トークンだけでなく softmax 全体からサンプルする
generated = model.generate(ids, max_new_tokens=20, do_sample=True, temperature=0.7, top_k=0)
print(tokenizer.decode(generated[0]))
```

モデルを新しく作る場合は、Transformer を `text_config` で渡します(`inputs_embeds` を受け取る transformers のモデルならどれでもよい。`DEFAULT_TEXT_CONFIG` は幅 256、1 層、dropout なしの GPT-2)。dict には `model_type` と、既定値が 0 でない dropout の率をすべて書きます。`is_decoder: True` を付けない BERT のような双方向の Transformer は、採点されるトークンを見てしまうので因果言語モデルになりません。

```python
from transformers import AutoTokenizer

from staticlm import StaticLMConfig, StaticLMForCausalLM, load_static_table
from staticlm.models.static_lm.configuration_static_lm import DEFAULT_TEXT_CONFIG

name = 'minishlab/potion-base-8M'
table = load_static_table(name)
config = StaticLMConfig(
    vocab_size=table.shape[0],
    embedding_size=table.shape[1],
    input_embedding='static',
    static_model_name_or_path=name,
    text_config=DEFAULT_TEXT_CONFIG | {'n_layer': 4},
)
model = StaticLMForCausalLM(config, table)
model.save_pretrained('my_model')  # static 埋め込みの表も重みと一緒に保存される
AutoTokenizer.from_pretrained(name).save_pretrained('my_model')
```

双方向の Transformer からは masked language model を作ります。学習した本体は文埋め込みモデルになります([docs/ja/training.md](docs/ja/training.md#文埋め込みモデルとして使う))。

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
config = StaticLMConfig(
    vocab_size=table.shape[0], embedding_size=table.shape[1], input_embedding='static', text_config=bert
)
model = StaticLMForMaskedLM(config, table).eval()
inputs = tokenizer('the cat sat on the [MASK] .', return_tensors='pt')  # token_type_ids も含む
logits = model(**inputs).logits  # (1, T, V)。logits[:, t] はトークン t 自身を採点する
```

`model.to_static_model(tokenizer)` は、各トークンが Transformer の入力に寄与するベクトルを、model2vec の `StaticModel` の行として書き出します。model2vec と sentence-transformers で読めます([docs/ja/training.md](docs/ja/training.md#トークンの行を-model2vec-に書き出す))。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="中央が staticlm です。静的な表を model2vec から読み込み(load_static_table)、トークンごとの行を model2vec のモデルとして書き出せます(to_static_model)。sentence-transformers は、masked LM の本体(StaticLMModel)を文の埋め込みのモデルとして読み込みます。全体は Transformers(PreTrainedModel、AutoModel、Trainer、GPT-2 と BERT の本体)の上に作られています。" src="https://raw.githubusercontent.com/iamtatsuki05/staticlm/main/docs/_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>

研究用のモデルも同じように使えます。`config/train/default.yaml` で学習したデコーダの例:

```python
from transformers import AutoModel

model = AutoModel.from_pretrained('outputs/default/final').eval()  # staticlm.experimental.ReScanDecoder
ids = tokenizer('the cat sat on the mat', add_special_tokens=False, return_tensors='pt').input_ids

z = model.sentence_embedding(ids)  # (1, 256): static 埋め込みの和
decoded = model.generate(z, num_tokens=ids.shape[1])  # ベクトルだけから greedy に生成する
print(tokenizer.decode(decoded[0]))
```

## 選べるもの

`model_type` とその下のモデルの項目は、モデルの config の JSON(`config/model/*.json`)か `config_overrides` で指定します。最後の 2 行は学習の引数です。

| 設定 | 値 |
|---|---|
| `model_type` | `rescan`(デコーダ)、`static_lm`(言語モデル)、`span_lm`(二段の言語モデル) |
| `plan`(`span_lm`) | `joint`、`detach`、`free`、`oracle`、`flow` |
| `input_embedding`(`static_lm`) | `learned`、`static`、`static_small`、`static_unit`、`small_only`、`static_init` |
| `output_embedding`(`static_lm`) | `learned`、`static`、`static_small`、`static_init`、`small_only` |
| `conditioning`(`rescan`) | `raw`(ベクトルだけ)、`show_rows`(ベクトルと直前のトークンの埋め込み)、`residual`(ベクトルから出したトークンの埋め込みを引いたもの) |
| `backbone`(`rescan`) | `transformer`(0 層以上)、`gru`、`lstm` |
| `lr_scheduler_type` | `warmup_stable_decay`(既定の設定)、transformers の他の scheduler |
| `custom_lr_scheduler` | `prelim_cosine`(`lr_scheduler_type` の代わりに使う) |

## 文書

- [構成](docs/ja/architecture.md): データの形、forward、条件づけ、registry
- [設定](docs/ja/configuration.md): 設定項目の一覧
- [学習と評価](docs/ja/training.md): Trainer、scheduler、optimizer、log する指標、結果の JSON
- [実験の追跡](docs/ja/tracking.md): W&B と TensorBoard、run の名前、オフライン
- [複数 GPU での学習](docs/ja/distributed.md): 全体の batch を固定した GPU の追加、DDP、DeepSpeed の ZeRO と AutoTP、torch.compile、実測
- [再現](docs/ja/reproduce.md): 予備実験のコードとの一致と、再現した数値
- [拡張](docs/ja/extending.md): 別の Transformer、入力と出力の埋め込み、head、条件づけ、backbone、scheduler の足し方
- [ドキュメントのサイトとリリース](docs/ja/release.md): ドキュメントのビルド、GitHub Pages、PyPI の Trusted Publishing、リリースの手順

英語版は [docs/](docs/) にあります。

## 開発

```bash
uv run tox                  # ruff check、ruff format --check、mypy、pytest -n auto、ドキュメントのビルド
sh scripts/build_docs.sh    # ドキュメントだけを docs/_build/html にビルド
```

開発の流れは [CONTRIBUTING.md](CONTRIBUTING.md)(英語)、リリースの手順は [docs/ja/release.md](docs/ja/release.md) にあります。

## ディレクトリ

```
config/    model/ の JSON、train/ と eval/ の YAML、train/ds_config/ の DeepSpeed の JSON
scripts/   train/、eval/ の入口、tools/check_prelim_parity.py
src/staticlm/
  models/        言語モデル(static_lm/)、入力と出力の埋め込み、static 埋め込みの表
  experimental/  研究用のモデル: rescan/(デコーダ、条件づけ)、span_lm/(二段の言語モデル)、その backbone
  data/          テキストからトークンのブロックを作る(datasets、group_texts)。transformers の run_clm.py と同じ。packing した行も作る
  train/         引数、scheduler、Trainer の派生、optimizer、分散学習の検査、train()
  eval/          指標、evaluate()
tests/     src/ と同じ木構造
docs/      英語の文書。docs/ja/ に日本語版
prelim/    予備実験の試作コード(sd.py、flow.py)。一致の確認の基準
```

## 引用

staticlm の論文はまだ発表していません。発表までは、下の項目でソフトウェアとして引用してください。この項目は仮のもので、論文の発表後にその項目に置き換えます。

```bibtex
@misc{staticlm2026,
  title  = {staticlm: Decoding a Sentence from the Sum of Its Static Token Embeddings},
  author = {{The staticlm authors}},
  year   = {2026},
  note   = {Software. The accompanying paper is not published yet.},
  url    = {https://github.com/iamtatsuki05/staticlm}
}
```

## ライセンス

MIT
