# 設定

`staticlm train` は transformers の example script `run_clm.py` と同じ形で引数を受け取ります。3 つの dataclass を `HfArgumentParser` で読み、引数名は `TrainingArguments` と `run_clm.py` に揃えてあります。`staticlm eval` も同じ形で 2 つの dataclass に読み、そのうち 1 つは `staticlm train` と共通のデータの引数です。

## 学習(`staticlm train`)

```bash
staticlm train [CONFIG] [--flag value ...]
```

`CONFIG` は省略できる平坦な YAML(`.yaml`、`.yml`)、JSON(`.json`)、TOML(`.toml`)のファイルで、引数名から値への対応を書きます。どの形式で読むかは拡張子で決まります。コマンドラインの flag はファイルの値より優先され、引数にないキーや flag はその名前を示すエラーになります。形式として読めないファイルも、ファイル名を示すエラーになります。flag は argparse が引数の型に変換します。ファイルの値は pydantic(lax モード)が変換します。文字列の `"false"` は bool の `false` に、文字列の `"1e-3"` は float の 0.001 になり、float の引数には int も書けます。変換できない値、数値の引数に書いた bool、引数の範囲を外れる値は、その引数名を示すエラーになります。検査はファイルの読み込み、未知のキー、引数をまたぐ検査、値の順に進み、コマンドは最初に失敗した段階のエラーをまとめて表示して、終了コード 1 で終わります。`staticlm train --help` で全引数と既定値を一覧できます。

同じ内容なら、3 つの形式のどれで書いても同じ引数になります。次の 3 つのファイルも同じ引数になります。形式によって読み方が違う値は次のとおりです。

- YAML が指数のある数値を float として読むのは、小数点と符号付きの指数の両方があるときだけです。`1e-3` や `1.0e3` は文字列として読まれ、float の引数がそれを数値に変換します。JSON と TOML は `1e-3` を数値として読みます。
- TOML には null がありません。既定値のままにするキーは書かないでください。
- YAML と TOML は `2026-12-02` のような引用符のない日付を日付として読み、文字列の引数ではエラーになります。引用符で囲んでください。
- `lr_scheduler_kwargs` のような dict の引数は、YAML では mapping、JSON では object、TOML では table か inline table で書きます。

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
staticlm train examples/config/train/lm_static.yaml --max_steps 100 --config_overrides input_embedding=static_unit
```

logging は `run_clm.py` に揃えています。主プロセスでは staticlm と transformers の INFO を出し(`--log_level` で変えられます)、ほかのプロセスでは WARNING 以上だけを出します。ライブラリとして import したときは、利用者の logging の設定を変えません。

同梱の設定は `examples/config/train/` にあります。言語モデルは `lm_baseline.yaml`、`lm_static.yaml`、`lm_static_tied.yaml`、masked language model は `mlm_static.yaml`、packing は `lm_baseline_fineweb_packed.yaml` と `mlm_static_fineweb_packed.yaml`、複数 GPU は `lm_static_distributed.yaml` です。研究用のモデルの設定は `research/config/` にあります([research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md) を参照)。

### モデルの引数(`ModelArguments`)

| 引数 | 既定値 | 意味 |
|---|---|---|
| `static_model_name_or_path` | 必須 | 静的表を取る model2vec のモデル(`minishlab/potion-base-8M` のような Hub の id、または `model.safetensors` のあるローカルのディレクトリ)。表は行ノルムの中央値が 1 になるように縮尺し、config の `vocab_size` と `embedding_size` を決める。その tokenizer を学習したモデルと一緒に保存する。ネットワークのないノードでは Hub のキャッシュから読む(`HF_HUB_OFFLINE=1`)ので、先にそこへダウンロードしておく |
| `static_model_revision` | `null` | Hub 上の `static_model_name_or_path` の branch、tag、commit。表と tokenizer の版を固定する。ローカルのディレクトリと一緒に指定するとエラー。`static_lm` のモデルは、Hub の id を `static_model_id`、revision が指す commit を `static_model_revision` として、表のファイルの SHA-256 と一緒に config に記録する。ローカルのディレクトリでは path を記録せず、SHA-256 だけを記録する |
| `output_static_model_name_or_path` | `null` | 埋め込み行列を出力用の別の表にする model2vec のモデル。`output_embedding` が `static`、`static_small`、`static_init` のとき、入力の表の代わりにこれと照合する。例: `minishlab/potion-base-8M` に対する `minishlab/potion-base-2M`。行数が入力の表と等しく、tokenizer がどのトークンにも入力のモデルの tokenizer と同じ id を与える必要があり(両方を読んで比べる)、違えばエラー。幅が config の `output_embedding_size` になり、モデルの config が別の幅を書いているとエラー。`static_lm` のモデルだけで使える。`static_table_random_seed` はこの表を置き換えない |
| `output_static_model_revision` | `null` | Hub 上の `output_static_model_name_or_path` の branch、tag、commit。ローカルのディレクトリや、`output_static_model_name_or_path` なしではエラー |
| `config_name` | `null` | モデルの config の JSON。その `model_type` でモデルが決まり、config のクラスにないキーはエラーになる。`examples/config/model/` の同梱の JSON は、同梱の学習設定が使うモデル |
| `model_type` | `static_lm` | `config_name` がないときに既定の config を使うモデル。`static_lm` |
| `config_overrides` | `null` | 読み込んだ config に上書きする `key=value` のカンマ区切り。例: `input_embedding=static,output_embedding=static`。`static_lm` のモデルの `text_config` には届かない。`run_clm.py` と違い、`config_name` の上にも効く。flag はファイルの文字列を丸ごと置き換えるので、残したい組は flag にも書く |
| `text_config_overrides` | `null` | `static_lm` のモデルの `text_config` に上書きする `key=value` のカンマ区切り。項目名は Transformer 自身のもの(GPT-2 なら `n_layer=4`) |
| `static_table_random_seed` | `null` | 表を、この seed から引いた同じ形のガウスノイズに置き換える(ランダム表の対照条件)。`static_lm` のモデルは config の `static_table_random_seed` に記録する |

モデルが受け付けない config の値(知らない `input_embedding` など)は、学習を始める前にエラーになります。

モデルの config の項目:

`model_type: static_lm`(言語モデル)

| 項目 | 既定値 | 意味 |
|---|---|---|
| `input_embedding` | `learned` | `learned`、`static`、`static_small`、`static_unit`、`small_only`、`static_init`([architecture.md](../conceptual/architecture.md#言語モデル) を参照) |
| `output_embedding` | `learned` | `learned`、`static`、`static_small`、`static_init`、`small_only`([architecture.md](../conceptual/architecture.md#言語モデル) を参照) |
| `output_small_size` | `0` | `static_small` と `small_only` の出力層が学習する表の幅(`small_only` ではランク)。この 2 つでは必須で、ほかでは 0 |
| `output_embedding_size` | `null` | 出力用の別の表の幅(`output_static_model_name_or_path` が設定する)。`null` なら入力の表と照合する。`static`、`static_small`、`static_init` でだけ使える |
| `output_static_unit` | `false` | 固定の static な行を長さ 1 に揃えてから照合する([architecture.md](../conceptual/architecture.md#言語モデル) を参照)。`static` と `static_small` でだけ使える |
| `text_config` | GPT-2 の層 1 つ | Transformer の config。`model_type` と、その Transformer 自身の項目名で書く(GPT-2 なら `n_embd`、`n_layer`、`n_head`、`n_positions`)。その `max_position_embeddings` が入力の最大長で、`block_size` の既定値にもなる。dict では、既定値が 0 でない dropout の項目をすべて書く([architecture.md](../conceptual/architecture.md#言語モデル) を参照)。`n_layer: 0` も使える |

### データの引数(`DataTrainingArguments`)

名前と既定値は transformers の `run_clm.py` と `run_mlm.py`(v4.55.0)に揃えています。テキストがブロックになるまでの手順と、それらの script との違いは [training.md](training.md#データ) にあります。`dataset_name` か `train_file` のどちらかが必要です。validation の split は、Trainer が評価するとき(`eval_strategy`)だけ読みます。

| 引数 | 既定値 | 意味 |
|---|---|---|
| `train_file` | `null` | 学習に使うテキストのファイル。形式は `validation_file` と同じ |
| `dataset_name` | `null` | `datasets.load_dataset` に渡す dataset。`Salesforce/wikitext` のような Hub の id、またはローカルのディレクトリ。`train_file` や `validation_file` と一緒に指定するとエラー |
| `dataset_config_name` | `null` | その configuration。例: `wikitext-103-raw-v1` |
| `validation_file` | `null` | 採点に使うテキストのファイル。`.txt`(1 行が 1 テキスト)、`.csv`、`.json`、`.parquet`(`text` 列、なければ最初の列)で、ローカルか `hf://`。拡張子は `train_file` と揃える |
| `validation_split_percentage` | 5 | validation の split(または `validation_file`)がないとき、train の split の先頭のこの割合(%)を validation に回し、学習には使わない(1 から 99) |
| `keep_linebreaks` | `true` | `.txt` の改行を残す(どちらでも 1 行が 1 テキスト) |
| `add_special_tokens` | `true` | `run_clm.py` と同じく、各テキストの前後に tokenizer の特殊トークン(potion の tokenizer では `[CLS]` と `[SEP]`)を付ける。`false` では本文のトークンだけを残す(同梱の WikiText-103 の設定。予備実験と同じ)。モデルは学習したときと同じ設定で採点する |
| `block_size` | モデルの値 | ブロックあたりのトークン数。既定値は、モデルの Transformer の `max_position_embeddings` で、それを超えてはいけない |
| `max_eval_samples` | `null` | validation の split の先頭のこの数のブロックだけを採点する。`packing` では先頭の行で、先頭の batch の長いテキストから順に入っている |
| `streaming` | `false` | `datasets` のキャッシュを使わず、読みながらトークン化する。validation の split がある data が必要。このとき学習はブロックをファイルの順に読み、`max_steps` が必要 |
| `preprocessing_num_workers` | `null` | `datasets.map` のプロセス数(`streaming` とは併用しない) |
| `overwrite_cache` | `false` | `datasets` のキャッシュを読まずにトークン化し直す(`streaming` とは併用しない) |
| `max_train_samples` | `null` | 先頭のこの数のブロックだけで学習する。`packing` では先頭の行で、先頭の batch の長いテキストから順に入っている |
| `mlm` | `false` | 因果言語モデルの代わりに、config の masked language model(`AutoModelForMaskedLM`。双方向の `text_config` 向け)を、`DataCollatorForLanguageModeling` でマスクしたブロックで学習する。[training.md](training.md#masked-language-model) を参照 |
| `mlm_probability` | 0.15 | `mlm` で予測するトークンの割合。そのうち 80% を `[MASK]`、10% をランダムなトークンにし、10% は残す。特殊トークンは選ばない。`mlm: true` なしで 0.15 以外を指定するとエラー |
| `packing` | `false` | ブロックの代わりに、テキストを丸ごと `block_size` トークン以下の行に詰め、各トークンが自分のテキストだけに attention を向けるようにする。trl 1.19 以降(`pip install 'staticlm[packing]'`)と、全層が全体に attention を向ける `static_lm` のモデル(GPT-2、BERT。ModernBERT は不可)が必要。`streaming` とは併用しない。[training.md](training.md#packing) を参照 |
| `packing_strategy` | `bfd_split` | `bfd_split` は `block_size` より長いテキストの残りを別のテキストとして詰め(位置は 0 から、前の断片は見えない)、`bfd` は切り捨てる。`packing` のときだけ |
| `packing_mask_document_starts` | `true` | 各テキストの先頭のトークンを因果言語モデルの loss から外す。`packing` のときだけで、`mlm` とは併用しない |

### 学習の引数(`StaticLMTrainingArguments`)

`transformers.TrainingArguments` に下の引数を足したものです。それ以外(`output_dir`、`max_steps`、`per_device_train_batch_size`、`learning_rate`、`adam_beta1`、`bf16`、`report_to`、`deepspeed`、`torch_compile` など)は transformers での意味のままです。モデルは `output_dir` の直下に、tokenizer と model card と一緒に保存します([training.md](training.md#保存と共有) を参照)。

| 引数 | 既定値 | 意味 |
|---|---|---|
| `global_batch_size` | `null` | 全プロセス合計の、optimizer の 1 step あたりのブロックの数。`per_device_train_batch_size` は `global_batch_size / (データ並列のプロセス数 x gradient_accumulation_steps)` になる。割り切れないとき、`per_device_train_batch_size` を既定値以外にしたとき、`auto_find_batch_size` と併用したときはエラー([distributed.md](distributed.md) を参照) |
| `logging_nan_inf_filter` | `false` | Trainer の引数で、Trainer での既定は `true`。`false` ではどの step の loss も確かめず、学習の loss が NaN か無限大になると次の log で学習が止まる。`true` では毎 step 確かめるので CPU が GPU を待ち、そのような loss を他の step の平均として log して学習を続ける([training.md](training.md#gpu-を待つ-step) を参照) |
| `use_muon` | `false` | `nn.Linear` の重み行列(語彙への射影を除く)を `torch.optim.Muon` で、それ以外を `optim` で学習する |
| `muon_learning_rate` | `0.02` | Muon の最大学習率 |
| `muon_momentum` | `0.95` | Muon の momentum |

list の引数は、1 つの flag のあとに値を並べます: `--report_to wandb tensorboard`。

`optimizer` か `scheduler` の節がある `deepspeed` の設定はエラーです。DeepSpeed が入っていないときもエラーです([distributed.md](distributed.md) を参照)。

W&B と TensorBoard は、それぞれの環境変数(`WANDB_PROJECT`、`TENSORBOARD_LOGGING_DIR` など)から設定を読みます([tracking.md](tracking.md) を参照)。

## 評価(`staticlm eval`)

`staticlm eval` は `staticlm train` と同じく `[CONFIG] [--flag value ...]` を受け取ります。省略できる平坦な YAML、JSON、TOML のファイルを読み、フラグがその値を上書きし、引数にないキーやフラグはエラーです。`--help` で引数の一覧が出ます。ログは `staticlm train` と同じく、INFO か `--log_level` で指定した level で出し、staticlm のものは標準出力に、transformers のものは標準エラーに出します。

言語モデルは `examples/config/eval/lm.yaml`、生成の質は `examples/config/eval/lm_generation.yaml`、FineWeb で学習したモデルは `examples/config/eval/lm_fineweb.yaml` を参照してください。モデルの型は保存した `config.json` から読み、トークン化にはその隣に保存した tokenizer を使います。

データの引数は、`staticlm train` のものから `train_file`、`max_train_samples`、`mlm`、`mlm_probability` を除いたものです。`dataset_name` か `validation_file` のどちらかが必要です。

| 引数 | 既定値 | 意味 |
|---|---|---|
| `dataset_name` | `null` | `datasets.load_dataset` に渡す dataset。`Salesforce/wikitext` のような Hub の id、またはローカルのディレクトリ。`train_file` や `validation_file` と一緒に指定するとエラー |
| `dataset_config_name` | `null` | その configuration。例: `wikitext-103-raw-v1` |
| `validation_file` | `null` | 採点に使うテキストのファイル。`.txt`(1 行が 1 テキスト)、`.csv`、`.json`、`.parquet`(`text` 列、なければ最初の列)で、ローカルか `hf://`。拡張子は `train_file` と揃える |
| `validation_split_percentage` | 5 | validation の split(または `validation_file`)がないとき、train の split の先頭のこの割合(%)を validation に回し、学習には使わない(1 から 99) |
| `keep_linebreaks` | `true` | `.txt` の改行を残す(どちらでも 1 行が 1 テキスト) |
| `add_special_tokens` | `true` | `run_clm.py` と同じく、各テキストの前後に tokenizer の特殊トークン(potion の tokenizer では `[CLS]` と `[SEP]`)を付ける。`false` では本文のトークンだけを残す(同梱の WikiText-103 の設定。予備実験と同じ)。モデルは学習したときと同じ設定で採点する |
| `block_size` | モデルの値 | ブロックあたりのトークン数。既定値は、モデルの Transformer の `max_position_embeddings` で、それを超えてはいけない |
| `max_eval_samples` | `null` | validation の split の先頭のこの数のブロックだけを採点する。`packing` では先頭の行で、先頭の batch の長いテキストから順に入っている |
| `streaming` | `false` | `datasets` のキャッシュを使わず、読みながらトークン化する。validation の split がある data が必要。このとき学習はブロックをファイルの順に読み、`max_steps` が必要 |
| `preprocessing_num_workers` | `null` | `datasets.map` のプロセス数(`streaming` とは併用しない) |
| `overwrite_cache` | `false` | `datasets` のキャッシュを読まずにトークン化し直す(`streaming` とは併用しない) |
| `packing` | `false` | ブロックの代わりに、テキストを丸ごと詰めた行を採点する。各トークンは自分のテキストの中だけで採点する。`ce` は行ごとの平均の平均で、ブロックの `ce` とは比べられない。`streaming` と生成とは併用しない。[training.md](training.md#packing) を参照 |
| `packing_strategy` | `bfd_split` | 学習と同じ。`packing` のときだけ |
| `packing_mask_document_starts` | `true` | 学習と同じく、各テキストの先頭のトークンを採点しない。`packing` のときだけ |

そのほかの引数:

| 項目 | 既定値 | 意味 |
|---|---|---|
| `model_name_or_path` | 必須 | `save_pretrained` で保存したディレクトリ、または Hub の id |
| `output_file` | 必須 | 結果の JSON |
| `per_device_eval_batch_size` | 256 | 1 回の forward に入れるブロックの数 |
| `bf16` | `true` | CUDA で bf16 の autocast を使う。CPU では無視する |
| `bootstrap_samples` | 1000 | 95% 区間の bootstrap の回数 |
| `seed` | 0 | ノイズ、サンプリング、bootstrap の seed |
| `evaluator_name_or_path` | `null` | 生成した続きを採点する、保存した `static_lm` のモデル。指定すると言語モデルは続きも生成する([training.md](training.md#生成の質) を参照)。これを指定せずに下の 3 つの引数を指定するとエラーになる |
| `prefix_length` | 256 | ブロックごとの prompt のトークン数 |
| `max_new_tokens` | 64 | 生成するトークン数 |
| `temperatures` | `[1.0, 0.7]` | `static_lm` のサンプリングの温度 |
| `log_level` | `passive` | ログの level。`TrainingArguments.log_level` と同じで、`passive` は INFO |

リストは 1 つのフラグのあとに値を並べます(`--temperatures 1.0 0.7`)。研究用のモデルの引数と指標(`noise_ratios`、`greedy`、`flow_steps`)は研究用の入口のものです([research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md#設定) を参照)。

## 設定ファイルの schema(`staticlm schema`)

`staticlm schema train` と `staticlm schema eval` は、それぞれのコマンドの設定ファイルの JSON Schema を出力します。すべての引数の型、既定値、説明が入り、ほかのキーは許しません。残りはフラグで渡せるので、ファイルに必須の引数はありません。`staticlm schema result` は、`staticlm eval` が書く JSON の schema を出力します。JSON Schema を読めるエディタは、これで設定ファイルを補完し、検査します。たとえば VS Code の YAML の拡張機能は、ファイルの 1 行目のコメントで schema を指定します。

```bash
staticlm schema train > train.schema.json
```

```yaml
# yaml-language-server: $schema=train.schema.json
static_model_name_or_path: minishlab/potion-base-8M
```

schema は型を厳密に検査します。YAML の文字列 `1e-3` を float の引数に書くと、コマンドは変換して受け付けますが、エディタは誤りとして示します。`1.0e-3` と書いてください。逆に、`lr_scheduler_type` や `optim` のように名前か任意の文字列を受け取る引数は、schema ではどんな文字列も通り、知らない名前はコマンドが拒否します。schema が扱うのは staticlm の引数だけで、研究用の入口に固有の引数は未知のキーになります。
