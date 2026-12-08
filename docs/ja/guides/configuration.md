# 設定

`staticlms train` と `staticlms eval` は設定ファイルとコマンドラインの flag を `HfArgumentParser` で読み込みます。引数名は Hugging Face の `TrainingArguments` と transformers の example script `run_clm.py` に揃えてあります。`staticlms train` は 3 つの dataclass(モデル・データ・学習)、`staticlms eval` は 2 つの dataclass(評価設定と、`staticlms train` と共通のデータ設定)という構成です。

## 学習(`staticlms train`)

```bash
staticlms train [CONFIG] [--flag value ...]
```

`CONFIG` は省略可能な平坦な YAML(`.yaml`、`.yml`)、JSON(`.json`)、TOML(`.toml`)ファイルで、引数名と値の対応を書きます(形式は拡張子で判定)。コマンドラインの flag はファイルの値より優先されます。存在しない引数名のキーや flag、構文エラーなどで読めないファイルは、それぞれ名前を示すエラーです。コマンドラインの flag は argparse が引数の型に変換し、ファイル内の値は pydantic(lax モード)が変換します。たとえば文字列 `"false"` は bool の `false`、文字列 `"1e-3"` は float の 0.001 に変換され、float の引数には int も指定できます。型変換できない値や数値引数への bool 指定、許容範囲外の値は対象の引数名を示すエラーです。検査は「ファイルの読み込み → 未知のキー → 引数間の整合性 → 各引数の値」の順に進み、最初に失敗した段階のエラーをまとめて表示して終了コード 1 で終了します。全引数と既定値の一覧は `staticlms train --help` で確認できます。

内容が同じであれば YAML・JSON・TOML のどれで書いても同じ引数として解釈されます(下の 3 つの例はすべて同じ設定です)。ただし形式ごとに次の違いがあります。

- YAML が指数表記を float として直接読むのは、小数点と符号付き指数の両方があるとき(`1.0e-3`)に限られます。`1e-3` や `1.0e3` はいったん文字列として読まれ、float 引数の変換処理で数値になります。JSON と TOML は `1e-3` をそのまま数値として読みます。
- TOML には null がないため、既定値のままにするキーは記述自体を省略してください。
- YAML と TOML は `2026-12-02` のような引用符なしの日付を日付型として読むため、文字列の引数に渡すとエラーになります。引用符で囲んでください。
- `lr_scheduler_kwargs` のような dict 型の引数は YAML では mapping、JSON では object、TOML では table または inline table で書きます。

```yaml
static_model_name_or_path: minishlab/potion-base-8M
config_name: examples/config/model/lm_static.json
dataset_name: Salesforce/wikitext
dataset_config_name: wikitext-103-raw-v1
output_dir: outputs/small
learning_rate: 1.0e-3
lr_scheduler_type: warmup_stable_decay
lr_scheduler_kwargs:
  num_decay_steps: 3000
  decay_type: linear
```

```json
{
  "static_model_name_or_path": "minishlab/potion-base-8M",
  "config_name": "examples/config/model/lm_static.json",
  "dataset_name": "Salesforce/wikitext",
  "dataset_config_name": "wikitext-103-raw-v1",
  "output_dir": "outputs/small",
  "learning_rate": 1e-3,
  "lr_scheduler_type": "warmup_stable_decay",
  "lr_scheduler_kwargs": {"num_decay_steps": 3000, "decay_type": "linear"}
}
```

```toml
static_model_name_or_path = "minishlab/potion-base-8M"
config_name = "examples/config/model/lm_static.json"
dataset_name = "Salesforce/wikitext"
dataset_config_name = "wikitext-103-raw-v1"
output_dir = "outputs/small"
learning_rate = 1e-3
lr_scheduler_type = "warmup_stable_decay"

[lr_scheduler_kwargs]
num_decay_steps = 3000
decay_type = "linear"
```

```bash
staticlms train examples/config/train/lm_static.yaml --max_steps 100 --config_overrides input_embedding=static_unit
```

logging の挙動は `run_clm.py` に揃えてあります。主プロセスでは StaticLMs と transformers の INFO を出力し(`--log_level` で変更可)、ほかのプロセスでは WARNING 以上のみ出力します。ライブラリとして `staticlms` を import した場合は、呼び出し側の logging 設定を変更しません。

同梱の学習設定は `examples/config/train/` にあります。因果言語モデル用に `lm_baseline.yaml`・`lm_static.yaml`・`lm_static_tied.yaml`、masked language model 用に `mlm_static.yaml`、packing 用に `lm_baseline_fineweb_packed.yaml` と `mlm_static_fineweb_packed.yaml`、複数 GPU 用に `lm_static_distributed.yaml` を用意しています。`research/` ディレクトリにある研究用モデルの設定は `research/config/` にあります([research/README_JA.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README_JA.md) を参照)。

### 各引数の説明の参照先

`staticlms train --help` を実行すると、全引数と既定値が次の 3 グループに分かれて表示されます。

- Model(`ModelArguments`): static なモデル、モデル設定ファイル、設定の上書き
- Data(`DataTrainingArguments`): 名前と既定値を transformers の `run_clm.py` および `run_mlm.py`(v4.55.0)に揃えた引数
- Training(`StaticLMTrainingArguments`): `transformers.TrainingArguments` に `global_batch_size`、`use_muon`、`muon_learning_rate`、`muon_momentum` を加えた引数

`staticlms schema train` を実行すると同じ引数を JSON Schema として出力できます([後述](#設定ファイルの-schemastaticlms-schema))。各機能の詳細な仕様は次のページで解説しています。

| 内容 | 参照先 |
|---|---|
| モデル設定ファイル(`config_name`)の項目: `input_embedding`、`output_embedding`、`output_small_size`、`output_embedding_size`、`output_static_unit`、`text_config` | 英語版 API リファレンスの <a href="../../en/api/models.html#staticlmconfig" hreflang="en"><code>StaticLMConfig</code></a>、および各方式の計算内容をまとめた [architecture.md](../conceptual/architecture.md#言語モデル) |
| テキストからブロックを作る手順と `run_clm.py` との違い | [training.md](training.md#データ) |
| `datasets` のキャッシュとオフライン環境での実行(static なモデルを含む) | [training.md](training.md#キャッシュとオフラインのノード) |
| `train_blocks`・`validation_blocks` と、事前トークン化コマンド `staticlms tokenize` | [training.md](training.md#トークンブロックのディレクトリ) |
| `mlm`、`mlm_probability` | [training.md](training.md#masked-language-model) |
| `packing` と関連オプション | [training.md](training.md#packing) |
| `logging_nan_inf_filter` | [training.md](training.md#gpu-を待つ-step) |
| `use_muon` と Muon の引数 | [training.md](training.md#optimizer) |
| 保存されるファイル構成と埋め込み表の由来記録 | [training.md](training.md#保存と共有)、[architecture.md](../conceptual/architecture.md#hugging-face-との関係) |
| `global_batch_size`、`deepspeed` | [distributed.md](distributed.md) |
| `report_to` と追跡ツールの環境変数 | [tracking.md](tracking.md) |

### help に書いていない規則

- `dataset_name`、`train_file`、`train_blocks` のいずれか 1 つが必須です。
- `config_overrides` に書いた `key=value` の組はモデル設定を読み込んだあとに上書き適用されます(`run_clm.py` と異なり `config_name` で読んだ設定にも適用できます)。ただし `text_config` 内部の項目は変更できないため、Transformer 本体の設定は `text_config_overrides` に各 Transformer の引数名で指定してください(GPT-2 なら `n_layer=4`)。コマンドラインの flag で渡すと設定ファイル側の文字列全体が置き換わるため、残したい組も含めて指定し直してください。
- モデル設定ファイルに設定クラスに存在しないキーがある場合や、未対応の値(未知の `input_embedding` など)がある場合は、学習開始前にエラーになります。`output_embedding_size` を指定する場合は `output_static_model_name_or_path` も必須となり、そのモデルの埋め込み表の幅が `output_embedding_size` と一致していなければなりません。
- `label_names` のようなリスト引数は 1 つのフラグの後ろに値を空白区切りで並べます(`--label_names start_positions end_positions`)。例外は `report_to` で、コマンドラインでは integration 名 1 つか `all` しか渡せません(`--report_to wandb tensorboard` はエラーになり、`--report_to wandb,tensorboard` は 1 つの名前として扱われます)。複数指定する場合は設定ファイルに `report_to: [wandb, tensorboard]` とリストで書いてください([tracking.md](tracking.md#有効にする)を参照)。
- 次の引数の組み合わせは読み込み段階で `invalid arguments` として拒否され、エラーメッセージに該当の引数名が表示されます。
  - `dataset_name` と、`train_file` または `validation_file`
  - `train_blocks` または `validation_blocks` と、テキスト読み込み・分割・packing 系の引数(`dataset_name`、`dataset_config_name`、`train_file`、`validation_file`、`validation_split_percentage`、`keep_linebreaks`、`streaming`、`preprocessing_num_workers`、`overwrite_cache`、`packing`)
  - `mlm: true` を伴わない 0.15 以外の `mlm_probability`
  - `packing: true` を伴わない `bfd_split` 以外の `packing_strategy`、または `packing_mask_document_starts: false`
  - `packing` と `streaming`
  - `mlm` と `packing_mask_document_starts: false`
  - `streaming` と、`preprocessing_num_workers` または `overwrite_cache`
  - `global_batch_size` と、`per_device_train_batch_size` または `auto_find_batch_size`
  - `use_muon` と `deepspeed`
- `train_file` と `validation_file` の拡張子が異なる組み合わせも拒否され、エラーにはファイル名が表示されます(`the data files are read by one datasets builder, so need one extension: {'train': 'a.txt', 'validation': 'b.json'}`)。
- ローカルディレクトリに対して `static_model_revision` や `output_static_model_revision` を指定した場合、引数の検査ではエラーにならず、モデル構築時にディレクトリ名つきのエラーで停止します(`<directory> is a local directory, so revision='main' cannot apply to it`)。`output_static_model_name_or_path` を指定せずに `output_static_model_revision` だけを指定した場合も同じくモデル構築時に停止します(`output_static_model_revision needs output_static_model_name_or_path`)。
- `tokenizer_name_or_path` を指定すると、静的モデル付属のものとは別の tokenizer で学習し、その tokenizer をモデルと一緒に保存します。指定する tokenizer の token 列は静的モデルの tokenizer の先頭と id 単位で一致していなければなりません。埋め込み表の行数が `len(tokenizer)` より多い場合は先頭の `len(tokenizer)` 行だけを切り出してスケーリングし、元の行数を config の `static_table_rows` に記録します。tokenizer の語彙数が表の行数を超える場合や途中の token が食い違う場合(最初に異なる id を表示)、ローカルディレクトリに `tokenizer_revision` を付けた場合、行を切り詰めた表に `output_static_model_name_or_path` を併用した場合はモデル構築時に停止します。事前トークン化済みのディレクトリを使う場合も、同じ tokenizer で作成しておく必要があります。たとえば `static_model_name_or_path: minishlab/potion-base-32M` に `tokenizer_name_or_path: minishlab/potion-base-8M` を組み合わせるなら、`staticlms tokenize --static_model_name_or_path` には `minishlab/potion-base-8M` を渡してください(異なると語彙照合で停止します)。
- `streaming` を使うには validation split を持つデータと `max_steps` の両方が必要です。validation split は Trainer が評価を行うとき(`eval_strategy`)にのみ読み込まれます。

## transformers と torch から受け継ぐ既定値

transformers や torch と同じ名前の引数は、原則として元の既定値をそのまま引き継ぎます。意図して既定値を変えている項目は次のとおりです。

| 設定 | StaticLMs | 元の既定値 | 理由 |
|---|---|---|---|
| `lr_scheduler_type` | `warmup_stable_decay` | `linear`(`TrainingArguments`) | 一から学習するときの既定として採用([training.md](training.md#学習率の-scheduler)を参照) |
| WSD の `decay_type` | `linear` | `cosine`(`get_wsd_schedule`) | 作者が選んだ |
| WSD の `num_decay_steps` | 学習 step の 0.3 | なし。指定必須(`get_wsd_schedule`) | 既定の schedule に合わせて決めた |
| attention | mask のない full block で SDPA の flash 経路(`staticlms_sdpa`) | `sdpa` | 計算結果を変えずに学習を高速化するため |
| `num_threads`(ONNX) | 4 とプロセスが使用可能な CPU 数の小さいほう | 0: ONNX Runtime 任せ(物理コアごとに 1 スレッド固定) | CPU 数を制限した環境では ONNX Runtime の既定だと最速スレッド数の 1.6〜9.7 倍の decode 時間がかかったため |
| `packing_strategy` | `bfd_split` | `bfd`(trl の `pack_dataset`) | `bfd` では FineWeb 先頭 2 万文書を block 512 で詰めるとトークンの 48% が切り捨てられるため |
| `block_size` 未指定時 | モデルの `max_position_embeddings` | 上限 1024(`run_clm.py`) | 2,048 位置のモデルが意図せず 1,024 で学習されるのを防ぐため |
| `model_type` | `static_lm` | なし(`run_clm.py`) | 本ライブラリが `static_lm` モデルを学習するため |
| `max_new_tokens`(`staticlms eval`) | 64 | `generate` の `max_length: 20` | 256 トークンの prompt 後に続きを生成できるようにするため |
| `classifier_pooling` | `mean` | `cls`(`ModernBertConfig`) | 既定の因果 Transformer では先頭トークンが自分自身しか見られないため。双方向の本体でも GLUE の予備実験では、大規模 4 タスク平均(GLUE-L4、seed 1 つ)で `mean` が 81.5 と `cls` の 80.8 を上回った |
| `provider`(ONNX) | `CPUExecutionProvider` | 利用可能な先頭 provider(sentence-transformers の ONNX backend) | CPU 推論向けライブラリであり、decode step を CPU のみで検証しているため |
| `temperature`、`top_p`(`staticlms serve`) | 未指定時はモデルの generation config に従う(既定は greedy) | 1 と 1(OpenAI completions API) | transformers の `generate` と揃えるため |
| Muon の weight decay | Trainer の `weight_decay`(0.0) | 0.1(`torch.optim.Muon`) | 2 つの optimizer の減衰を 1 つの引数で揃えるため |
| 既定の `text_config` の `vocab_size`、`bos_token_id`、`eos_token_id` | 1、なし、なし | 50257、50256、50256(`GPT2Config`) | GPT-2 のトークン埋め込み表を static な表で置き換えるため |

次の 5 つの引数は以前のバージョンから既定値が変更されています。以前の挙動に揃える場合は従来の値を明示してください。`staticlms eval` の `--no_bf16` は既定値変更に伴い廃止されたため、`--bf16 false` を指定します。

| 引数 | 以前 | 現在 | 由来 |
|---|---|---|---|
| `muon_learning_rate`(`staticlms train`) | 0.02 | 1e-3 | `torch.optim.Muon` の `lr` |
| `per_device_eval_batch_size`(`staticlms eval`) | 256 | 8 | `TrainingArguments` |
| `bf16`(`staticlms eval`) | true | false | `TrainingArguments` |
| `seed`(`staticlms eval`) | 0 | 42 | `TrainingArguments` |
| `logging_nan_inf_filter`(`staticlms train`) | false | true | `TrainingArguments` |

`seed` を省略した設定ではノイズ・サンプリング・bootstrap の resample が変わるため、信頼区間や生成評価(`evaluator_name_or_path`)のサンプル指標が変化します。`bf16` は CUDA 実行時の `ce` に影響し、`per_device_eval_batch_size` は評価時間・`backend` 指定時の `decode_step_ms`・batch 単位で量子化する int8 グラフ(`quantize`)の `ce` に影響します([generation.md](generation.md)を参照)。同梱の評価設定はこれら 3 つをすべて明示しているため結果は変わりません。また `logging_nan_inf_filter: true` では毎 step で loss を検査するために GPU 同期が入りますが([training.md](training.md#gpu-を待つ-step)を参照)、同梱の学習設定と `research/config/` の実験設定では `false` を指定しています。

## 評価(`staticlms eval`)

`staticlms eval` も `staticlms train` と同じく `[CONFIG] [--flag value ...]` を受け取り、YAML・JSON・TOML ファイルの読み込みやフラグによる上書き、未知キーの拒否も同じ規則で動きます。ログレベルは INFO または `--log_level` の指定値で、StaticLMs のログは標準出力、transformers のログは標準エラーに出力されます。

設定例は、言語モデルの評価が `examples/config/eval/lm.yaml`、生成の質の評価が `examples/config/eval/lm_generation.yaml`、FineWeb 学習モデルの評価が `examples/config/eval/lm_fineweb.yaml` です。モデル種別は保存先の `config.json` から判定し、同じディレクトリに保存された tokenizer でトークン化します。

`staticlms eval --help` では Eval グループと Data グループに分けて引数を表示します。Eval グループには必須の `model_name_or_path` と `output_file` のほか、batch size・bootstrap・生成評価・backend 関連の設定が含まれます。Data グループは `staticlms train` のデータ引数から `train_file`・`train_blocks`・`max_train_samples`・`mlm`・`mlm_probability` を除いたものです。`staticlms schema eval` で同じ定義を JSON Schema として出力できます。help に記載のない規則は次のとおりです。

- `dataset_name`、`validation_file`、`validation_blocks` のいずれか 1 つが必須です。
- `evaluator_name_or_path` に保存済みの `static_lm` モデルを指定すると、各ブロックの続きを生成してその評価用モデルで採点します([training.md](training.md#生成の質)を参照)。`evaluator_name_or_path` なしで `prefix_length`、`max_new_tokens`、`temperatures` を指定するとエラーになります。
- `packing` を有効にすると `ce` は詰めた行ごとの平均値の平均になるため、固定長ブロックの `ce` とは比較できません。`packing` は `streaming` や生成評価とは併用できません([training.md](training.md#packing)を参照)。
- `temperatures` は 1 つのフラグの後ろに空白区切りで値を並べ(`--temperatures 1.0 0.7`)、重複する値は指定できません。
- `prefix_length + max_new_tokens` はブロック長と評価用モデルの最大位置数の両方に収まる必要があります。超えている場合は評価用モデルの読み込み後にエラーで停止します(`prefix_length + max_new_tokens is <n>, but the blocks hold <block_size> tokens and the evaluator has max_position_embeddings=<m>`)。
- `backend` を指定すると生成用 backend を経由してブロックを採点します([generation.md](generation.md#コマンドラインで-backend-を測る)を参照)。`num_threads`、`quantize`、`file_name`、`provider`、`export` は `backend: onnx` 専用の設定であり、既定値以外の値を `backend` なしで指定するとエラーになります(`backend: torch` に固有の設定はありません)。`backend` 指定時は `packing` と `evaluator_name_or_path` を併用できず(既定値を明示しても不可)、`bf16` は CPU 実行時と同様に無視されます。

`research/` の研究用モデルに固有の引数と指標(`noise_ratios`、`greedy`、`flow_steps`)は、`research/` 側の評価コマンドで扱います([research/README_JA.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README_JA.md#設定) を参照)。

## トークンブロック(`staticlms tokenize`)

`staticlms tokenize [CONFIG] [--flag value ...]` も `staticlms train` と同じ形式で引数を読み込みます。必須引数は `text_file`、`static_model_name_or_path`、`block_size`、`output_dir`、`cache_dir` の 5 つです。`add_special_tokens`、`append_eos_token`、`keep_linebreaks`、`preprocessing_num_workers` は `staticlms train` と共通で、作成したディレクトリを読む run では同じ `add_special_tokens`・`append_eos_token`・`block_size` を指定する必要があります。設定例は `examples/config/tokenize/fineweb.yaml`、全引数は `staticlms tokenize --help`、ディレクトリ構成と `train_blocks`・`validation_blocks` での読み込み手順は [training.md](training.md#トークンブロックのディレクトリ) を参照してください。

## 設定ファイルの schema(`staticlms schema`)

`staticlms schema tokenize`、`staticlms schema train`、`staticlms schema eval`、`staticlms schema serve` は、各コマンドが読む設定ファイルの JSON Schema を出力します。全引数の型・既定値・説明が含まれ、未知のキーは許可されません。不足分はコマンドラインの flag で渡せるため、ファイル上で必須扱いになるキーはありません。`staticlms schema result` は `staticlms eval` が出力する結果 JSON の schema です。JSON Schema 対応のエディタでは設定ファイルの入力補完と型検査が働きます。たとえば VS Code の YAML 拡張機能ではファイル先頭行のコメントで schema を紐付けられます。

```bash
staticlms schema train > train.schema.json
```

```yaml
# yaml-language-server: $schema=train.schema.json
static_model_name_or_path: minishlab/potion-base-8M
```

JSON Schema は型を厳密に検査します。YAML で文字列扱いになる `1e-3` を float 引数に書くと、コマンド実行時は変換されて動くもののエディタ上では警告が出るため、`1.0e-3` と書いてください。反対に、`lr_scheduler_type` や `optim` のように登録名または任意の文字列を取る引数は、schema 上は任意の文字列を受け付け、未対応の名前はコマンド実行時に拒否されます。出力される schema は StaticLMs 本体の引数のみを対象としており、`research/` 側のコマンドに固有の引数は未知のキーとして扱われます。
