# 設定

`staticlm-train` は transformers の example script `run_clm.py` と同じ形で引数を受け取ります。3 つの dataclass を `HfArgumentParser` で読み、引数名は `TrainingArguments` と `run_clm.py` に揃えてあります。`staticlm-eval` と `staticlm-prepare` も同じ形で、それぞれ 1 つの dataclass に読みます。

## 学習(`staticlm-train`)

```bash
staticlm-train [CONFIG_FILE] [--引数 値 ...]
```

`CONFIG_FILE` は省略できる平坦な YAML(`.yaml`、`.yml`)か JSON(`.json`)で、引数名から値への対応を書きます。コマンドラインの flag はファイルの値より優先され、引数にないキーや flag はその名前を示すエラーになります。flag は引数の型に変換されます。ファイルの値は変換せず、型が合わなければその引数名を示すエラーになるので、数値は `1.0e-3` のように書き(YAML は `1e-3` を文字列として読むため)、`false` は引用符なしで、list は角括弧で書いてください。float の引数には int も書けますが、bool は数値として受け付けません。bool、int、float、str とその `| None`、それらの list と dict 以外の型の引数は、そのまま渡します。enum の名前や `dict | str` を受ける `TrainingArguments` の項目(`lr_scheduler_type`、`optim`、`save_strategy`、`report_to`、`lr_scheduler_kwargs`、`deepspeed` など)がこれに当たります。`staticlm-train --help` で全引数と既定値を一覧できます。

```bash
staticlm-train config/train/default.yaml --max_steps 100 --config_overrides conditioning=raw
```

`python scripts/train/train.py ...` も同じコマンドです。logging は `run_clm.py` に揃えています。主プロセスでは staticlm と transformers の INFO を出し(`--log_level` で変えられます)、ほかのプロセスでは WARNING 以上だけを出します。ライブラリとして import したときは、利用者の logging の設定を変えません。

同梱の設定は `config/train/` にあります。デコーダは `default.yaml` と `prelim_repro.yaml`、言語モデルは `lm_baseline.yaml`、`lm_static.yaml`、`lm_static_tied.yaml`、`lm_span.yaml`、`lm_flow.yaml`、masked language model は `mlm_static.yaml`、複数 GPU は `distributed.yaml` です。

### モデルの引数(`ModelArguments`)

| 引数 | 既定値 | 意味 |
|---|---|---|
| `static_model_name_or_path` | 必須 | 静的表を取る model2vec のモデル(`minishlab/potion-base-8M` のような Hub の id、または `model.safetensors` のあるローカルのディレクトリ)。表は行ノルムの中央値が 1 になるように縮尺し、config の `vocab_size` と `embedding_size` を決める。その tokenizer を学習したモデルと一緒に保存する。ネットワークのないノードでは Hub のキャッシュから読む(`HF_HUB_OFFLINE=1`)ので、先にそこへダウンロードしておく |
| `static_model_revision` | `null` | Hub 上の `static_model_name_or_path` の branch、tag、commit。表と tokenizer の版を固定する。ローカルのディレクトリと一緒に指定するとエラー。`static_lm` のモデルは、これと `static_model_name_or_path` を config に記録する |
| `output_static_model_name_or_path` | `null` | 埋め込み行列を出力用の別の表にする model2vec のモデル。`output_embedding` が `static`、`static_small`、`static_init` のとき、入力の表の代わりにこれと照合する。例: `minishlab/potion-base-8M` に対する `minishlab/potion-base-2M`。行数が入力の表と等しく、tokenizer がどのトークンにも入力のモデルの tokenizer と同じ id を与える必要があり(両方を読んで比べる)、違えばエラー。幅が config の `output_embedding_size` になり、モデルの config が別の幅を書いているとエラー。`static_lm` のモデルだけで使える。`static_table_random_seed` はこの表を置き換えない |
| `output_static_model_revision` | `null` | Hub 上の `output_static_model_name_or_path` の branch、tag、commit。ローカルのディレクトリや、`output_static_model_name_or_path` なしではエラー |
| `config_name` | `null` | モデルの config の JSON。その `model_type` でモデルが決まり、config のクラスにないキーはエラーになる。`config/model/` の同梱の JSON は、同梱の学習設定が使うモデル |
| `model_type` | `static_lm` | `config_name` がないときに既定の config を使うモデル。`static_lm`、`rescan`、`span_lm` |
| `config_overrides` | `null` | 読み込んだ config に上書きする `key=value` のカンマ区切り。例: `input_embedding=static,output_embedding=static`。`static_lm` のモデルの `text_config` には届かない。`run_clm.py` と違い、`config_name` の上にも効く。flag はファイルの文字列を丸ごと置き換えるので、残したい組は flag にも書く |
| `text_config_overrides` | `null` | `static_lm` のモデルの `text_config` に上書きする `key=value` のカンマ区切り。項目名は Transformer 自身のもの(GPT-2 なら `n_layer=4`)。研究用のモデルではエラー |
| `static_table_random_seed` | `null` | 表を、この seed から引いた同じ形のガウスノイズに置き換える(ランダム表の対照条件) |

モデルが受け付けない config の値(知らない `conditioning`、選んだ `plan` では効かない `span_lm` の option など)は、学習を始める前にエラーになります。

モデルの config の項目:

`model_type: rescan`(ReScan デコーダ)

| 項目 | 既定値 | 意味 |
|---|---|---|
| `backbone` | `transformer` | `transformer`、`gru`、`lstm` |
| `conditioning` | `residual` | `raw`、`show_rows`、`residual`([architecture.md](architecture.md) を参照) |
| `hidden_size` | 256 | デコーダの幅 |
| `num_hidden_layers` | 1 | backbone の層数。`transformer` では `0` も使える |
| `num_attention_heads` | 4 | attention の head 数 |
| `max_position_embeddings` | 32 | 文の最大トークン数 |

`model_type: static_lm`(言語モデル)

| 項目 | 既定値 | 意味 |
|---|---|---|
| `input_embedding` | `learned` | `learned`、`static`、`static_small`、`static_unit`、`small_only`、`static_init`([architecture.md](architecture.md#言語モデル) を参照) |
| `output_embedding` | `learned` | `learned`、`static`、`static_small`、`static_init`、`small_only`([architecture.md](architecture.md#言語モデル) を参照) |
| `output_small_size` | `0` | `static_small` と `small_only` の出力層が学習する表の幅(`small_only` ではランク)。この 2 つでは必須で、ほかでは 0 |
| `output_embedding_size` | `null` | 出力用の別の表の幅(`output_static_model_name_or_path` が設定する)。`null` なら入力の表と照合する。`static`、`static_small`、`static_init` でだけ使える |
| `output_static_unit` | `false` | 固定の static な行を長さ 1 に揃えてから照合する([architecture.md](architecture.md#言語モデル) を参照)。`static` と `static_small` でだけ使える |
| `text_config` | GPT-2 の層 1 つ | Transformer の config。`model_type` と、その Transformer 自身の項目名で書く(GPT-2 なら `n_embd`、`n_layer`、`n_head`、`n_positions`)。その `max_position_embeddings` が窓の長さになる。dict では、既定値が 0 でない dropout の項目をすべて書く([architecture.md](architecture.md#言語モデル) を参照)。`n_layer: 0` も使える |

`model_type: span_lm`(二段の言語モデル。[architecture.md](architecture.md#二段の言語モデル) を参照)

| 項目 | 既定値 | 意味 |
|---|---|---|
| `hidden_size` | 256 | planner と realizer の幅 |
| `num_hidden_layers` | 1 | realizer の層数。`0` も使える |
| `planner_layers` | 4 | planner の層数。`0` も使える |
| `num_attention_heads` | 4 | attention の head 数 |
| `max_position_embeddings` | 512 | 窓の長さ。`span_length` の倍数 |
| `span_length` | 8 | span あたりのトークン数。4 以上 |
| `conditioning` | `residual` | `raw` か `residual`。span の中で適用する |
| `plan` | `joint` | `joint`、`detach`、`free`、`oracle`、`flow` |
| `target` | `content_order` | `content` か `content_order` |
| `gamma` | 0.7 | 順序の重みの減衰 |
| `plan_loss_weight` | 1.0 | 回帰損失(`joint`、`detach`)または flow matching の損失(`flow`)の重み |
| `plan_noise` | 0.0 | 学習中に realizer が読む真の span ベクトルに足すノイズの相対的な長さ(`plan=oracle` か `flow`) |
| `planner_only` | `false` | planner だけを回帰損失で学習する(`plan=joint` のみ) |
| `flow_unconditional` | `false` | flow の head に planner の文脈を渡さない。その損失の基準線(`plan=flow` のみ) |

### データの引数(`DataTrainingArguments`)

| 引数 | 既定値 | 意味 |
|---|---|---|
| `train_file` | 必須 | `staticlm-prepare` が書いた uint16 の `.bin` |
| `validation_file` | `null` | 学習中の `eval_strategy` に使う `.bin`(省略可) |
| `max_eval_samples` | `null` | `validation_file` の先頭から取る窓の数 |
| `train_windows` | `random` | `random`: ランダムな位置から重複を許して窓を取る。`epoch`: 重ならない窓を、パスごとに新しい順に並べて読む |
| `mlm` | `false` | 因果言語モデルの代わりに、config の masked language model(`AutoModelForMaskedLM`。双方向の `text_config` 向け)を、`DataCollatorForLanguageModeling` でマスクした窓で学習する。`rescan` と `span_lm` ではエラー。[training.md](training.md#masked-language-model) を参照 |
| `mlm_probability` | 0.15 | `mlm` で予測するトークンの割合。そのうち 80% を `[MASK]`、10% をランダムなトークンにし、10% は残す。特殊トークンは選ばない。`mlm: true` なしで 0.15 以外を指定するとエラー |

### 学習の引数(`StaticLMTrainingArguments`)

`transformers.TrainingArguments` に下の引数を足したものです。それ以外(`output_dir`、`max_steps`、`per_device_train_batch_size`、`learning_rate`、`adam_beta1`、`bf16`、`report_to`、`deepspeed`、`torch_compile` など)は transformers での意味のままです。モデルは `<output_dir>/final` に保存します。`run_name` を渡さないと、`staticlm-train` が `<設定ファイル名>_<YYYYmmdd-HHMMSS>_<job id>` を付けます([tracking.md](tracking.md) を参照)。

| 引数 | 既定値 | 意味 |
|---|---|---|
| `global_batch_size` | `null` | 全プロセス合計の、optimizer の 1 step あたりの窓の数。`per_device_train_batch_size` は `global_batch_size / (データ並列のプロセス数 x gradient_accumulation_steps)` になる。割り切れないとき、`per_device_train_batch_size` を既定値以外にしたとき、`auto_find_batch_size` と併用したときはエラー([distributed.md](distributed.md) を参照) |
| `custom_lr_scheduler` | `null` | transformers にないスケジュール(`prelim_cosine`)。`lr_scheduler_type` の代わりに使う。既定以外の `lr_scheduler_type` や空でない `lr_scheduler_kwargs` と併用するとエラー |
| `decay_all_parameters` | `false` | bias と LayerNorm の重みにも weight decay をかける |
| `log_spaced_saves` | `false` | `save_steps` ごとの代わりに、llm-jp の Megatron-LM と同じ対数間隔(1-9、10 から 90 まで 10 ごと、100 から 9,900 まで 100 ごと、以降 1,000 ごと)と最後の step で保存する。`save_strategy: steps` が必要で、`save_total_limit`、`load_best_model_at_end`、`metric_for_best_model` と併用するとエラー([records.md](records.md) を参照) |
| `logging_nan_inf_filter` | `false` | Trainer の引数で、Trainer での既定は `true`。`false` ではどの step の loss も確かめず、学習の loss が NaN か無限大になると次の log で学習が止まる。`true` では毎 step 確かめるので CPU が GPU を待ち、そのような loss を他の step の平均として log して学習を続ける([training.md](training.md#gpu-を待つ-step) を参照) |
| `use_muon` | `false` | `nn.Linear` の重み行列(語彙への射影を除く)を `torch.optim.Muon` で、それ以外を `optim` で学習する |
| `muon_learning_rate` | `0.02` | Muon の最大学習率 |
| `muon_momentum` | `0.95` | Muon の momentum |
| `save_run_records` | `true` | `<output_dir>/_staticlm/` に `config.yaml`、`run_meta.json`、`uncommitted.patch`、`progress.jsonl` を書く([records.md](records.md) を参照) |
| `run_records_exclude` | `[]` | `run_meta.json` から外す節。`git`、`versions`、`gpus`、`hostname`、`environment`、`command` |
| `run_records_environment` | Slurm の job の変数、`CUDA_VISIBLE_DEVICES`、`WORLD_SIZE`、`LOCAL_WORLD_SIZE` | 設定されていれば記録する環境変数。ほかの変数は読まない。認証情報らしい名前はエラー |
| `run_records_max_patch_bytes` | `1000000` | 書き出す `uncommitted.patch` の最大長。長い差分は切り詰め、`run_meta.json` に `git.patch_truncated: true` を記録する |
| `tracker_extra_run_meta` | `[]` | 既定に加えて W&B と TensorBoard に送る `run_meta.json` の項目。`command`、`environment`、`hostname`、`git_untracked`([tracking.md](tracking.md) を参照) |

list の引数は、1 つの flag のあとに値を並べます: `--run_records_exclude hostname command`。

`optimizer` か `scheduler` の節がある `deepspeed` の設定はエラーです。DeepSpeed が入っていないときもエラーです([distributed.md](distributed.md) を参照)。DeepSpeed AutoTP(`tensor_parallel.autotp_size` が 2 以上)は `model_type: rescan` でしか確かめておらず、ほかのモデルではエラーです。DDP と ZeRO はモデルを問いません。

W&B と TensorBoard は、それぞれの環境変数(`WANDB_PROJECT`、`TENSORBOARD_LOGGING_DIR` など)から設定を読みます([tracking.md](tracking.md) を参照)。

## 評価とデータの準備

`staticlm-eval` と `staticlm-prepare` は `staticlm-train` と同じく `[CONFIG_FILE] [--argument value ...]` を受け取ります。省略できる平坦な YAML か JSON のファイルを読み、フラグがその値を上書きし、引数にないキーやフラグはエラーです。`--help` で引数の一覧が出ます。どちらのコマンドも、staticlm の INFO のログを標準出力に出します。

### 評価(`staticlm-eval`)

デコーダは `config/eval/default.yaml`、言語モデルは `config/eval/lm.yaml`、生成の質は `config/eval/lm_generation.yaml` を参照してください。モデルの型は保存した `config.json` から読みます。

| 項目 | 既定値 | 意味 |
|---|---|---|
| `model_name_or_path` | 必須 | `save_pretrained` で保存したディレクトリ、または Hub の id |
| `validation_file` | 必須 | uint16 の `.bin` |
| `output_file` | 必須 | 結果の JSON |
| `max_eval_samples` | 4000 | `validation_file` の先頭から取る、`max_position_embeddings` トークンの窓の数 |
| `per_device_eval_batch_size` | 256 | 1 回の forward に入れる窓の数 |
| `bf16` | `true` | CUDA で bf16 の autocast を使う。CPU では無視する |
| `noise_ratios` | `[]` | 文ベクトルに、この比の長さのノイズを足したときの CE も測る。デコーダ専用で、言語モデルではエラーになる |
| `greedy` | `false` | greedy に生成し、語の重なりも測る。デコーダ専用で、言語モデルではエラーになる |
| `bootstrap_samples` | 1000 | 95% 区間の bootstrap の回数 |
| `seed` | 0 | ノイズ、サンプリング、bootstrap の seed |
| `evaluator_name_or_path` | `null` | 生成した続きを採点する、保存した `static_lm` のモデル。指定すると言語モデルは続きも生成する([training.md](training.md#生成の質) を参照)。これを指定せずに下の 4 つの引数を指定するとエラーになる |
| `prefix_length` | 256 | 窓ごとの prompt のトークン数(`span_lm` では `span_length` の倍数) |
| `max_new_tokens` | 64 | 生成するトークン数(`span_lm` では `span_length` の倍数) |
| `temperatures` | `[1.0, 0.7]` | `static_lm` のサンプリングの温度 |
| `flow_steps` | `[32, 8]` | `plan: flow` の `span_lm` での flow のサンプラーの Euler のステップ数 |

リストは 1 つのフラグのあとに値を並べます(`--temperatures 1.0 0.7`)。空のリストはファイルにしか書けません(`noise_ratios: []`)。研究用モデルの指標(`noise_ratios`、`greedy`、span の指標、flow の生成)は `staticlm.experimental.evaluation` にあります。

### データの準備(`staticlm-prepare`)

`config/data/wikitext103_potion8m.yaml` を参照してください。`data_files` と `splits` は対応表なので、設定ファイルでしか指定できません。

| 項目 | 既定値 | 意味 |
|---|---|---|
| `output_dir` | 必須 | `table.npy` と `<split>.bin` の出力先 |
| `static_model` | `minishlab/potion-base-8M` | tokenizer と表を取る model2vec のモデル |
| `dataset_name`、`dataset_config` | WikiText-103 raw | `datasets.load_dataset` に渡す |
| `data_files` | `null` | ローカルのコーパスを使うときの `data_files`(例: `dataset_name: text` と組み合わせる) |
| `splits` | train / valid / test | 出力ファイル名と dataset の split の対応 |
| `text_column` | `text` | 本文の列 |
| `batch_size` | 20000 | tokenizer に 1 回で渡す行数 |
| `add_special_tokens` | `false` | tokenizer が各テキストの前後に付ける特殊トークン(potion の tokenizer では `[CLS]` と `[SEP]`)を残す。transformers の `run_clm.py` と同じ扱いで、文書の始まりと終わりに印が付く。本文に同じ文字列が書かれていると同じトークンになる |

空行は捨てます。トークン id は special token なしでコーパスの順に連結するので、窓は行の境目をまたぐことがあります。
