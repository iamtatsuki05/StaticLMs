# 設定

どのコマンドも設定ファイルを 1 つ読み、処理を始める前に pydantic で検証します。知らない項目や不正な値があれば、その項目名を示すエラーで止まります。

## 形式と上書き

設定ファイルは YAML(`.yaml`、`.yml`)、JSON(`.json`)、TOML(`.toml`)のどれでも書けます。同梱のファイルは YAML で、`config/` の下に `scripts/` や `src/staticlm/` と同じ木構造で置いてあります。

どの値もコマンドラインから上書きできます。セクションの中の項目はドットで指定します。

```bash
staticlm-train config/train/default.yaml --model.conditioning=raw --training.max_steps=100
```

どのコマンドも `cli()` を実行します。`cli()` は logging を設定し(staticlm は INFO、ほかのライブラリは WARNING)、`main(config_file_path, **kwargs)` を `fire` で呼びます。`scripts/` の script も同じ `cli()` を呼ぶので、`python scripts/train/train.py ...` でも同じ上書きが使えます。ライブラリとして import したときは、利用者の logging の設定を変えません。

## 学習(`staticlm-train`)

セクションは 6 つです(`records` と `tracking` は省略できます)。デコーダは `config/train/default.yaml` と `config/train/prelim_repro.yaml`、言語モデルは `config/train/lm_baseline.yaml`、`config/train/lm_static.yaml`、`config/train/lm_span.yaml`、`config/train/lm_flow.yaml` を参照してください。

### `model`

`architecture` は必須で、モデルを選びます。それぞれ自分の項目だけを受け付けます。

#### `architecture: rescan`(ReScan デコーダ)

| 項目 | 既定値 | 意味 |
|---|---|---|
| `backbone` | `transformer` | `transformer`、`gru`、`lstm` |
| `conditioning` | `residual` | `raw`、`show_rows`、`residual`([architecture.md](architecture.md) を参照) |
| `hidden_size` | 256 | デコーダの幅 |
| `num_hidden_layers` | 1 | backbone の層数。`transformer` は `0` も可 |
| `num_attention_heads` | 4 | attention の head 数 |
| `max_position_embeddings` | 32 | 文の長さ。学習の窓はちょうどこのトークン数になる |

#### `architecture: static_lm`(言語モデル)

| 項目 | 既定値 | 意味 |
|---|---|---|
| `input_embedding` | `learned` | `learned`、`static`、`static_small`、`static_unit`、`small_only`、`static_init`([architecture.md](architecture.md#言語モデル) を参照) |
| `output_embedding` | `learned` | `learned` か `static`。`static` は固定した static な行との内積で logits を出す |
| `hidden_size` | 256 | モデルの幅 |
| `num_hidden_layers` | 1 | Transformer の層数。`0` も可 |
| `num_attention_heads` | 4 | attention の head 数 |
| `max_position_embeddings` | 512 | 窓の長さ。学習の窓はちょうどこのトークン数になる |

#### `architecture: span_lm`(二段の言語モデル)

[architecture.md](architecture.md#二段の言語モデル) を参照してください。`config/train/lm_span.yaml` に全項目を書いてあります。

| 項目 | 既定値 | 意味 |
|---|---|---|
| `hidden_size` | 256 | 計画器と実現器の幅 |
| `num_hidden_layers` | 1 | 実現器の層数。`0` も可 |
| `planner_layers` | 4 | 計画器の層数。`0` も可 |
| `num_attention_heads` | 4 | attention の head 数 |
| `max_position_embeddings` | 512 | 窓の長さ。`span_length` の倍数 |
| `span_length` | 8 | 区間のトークン数。4 以上 |
| `conditioning` | `residual` | `raw` か `residual`。区間の中で使う |
| `plan` | `joint` | `joint`、`detach`、`free`、`oracle`、`flow` |
| `target` | `content_order` | `content` か `content_order` |
| `gamma` | 0.7 | 順序の重みの減衰 |
| `plan_loss_weight` | 1.0 | 回帰の loss の重み(`joint`、`detach`)、または flow matching の loss の重み(`flow`) |
| `plan_noise` | 0.0 | 学習中に、実現器が読む正解の区間ベクトルに足すノイズの相対的な長さ(`plan: oracle` か `flow`) |
| `planner_only` | `false` | 計画器だけを回帰で学習する(`plan: joint` だけ) |
| `flow_unconditional` | `false` | flow のヘッドに計画器の文脈を与えない。その loss の基準(`plan: flow` だけ) |

選んだ `plan` では効果のない項目(`oracle` と `flow` 以外での `plan_noise`、`joint` 以外での `planner_only`、`flow` 以外での `flow_unconditional`)は、設定を読んだ時点でエラーにします。

どのモデルでも、`vocab_size` と `embedding_size` は表から決まるので、ここには書きません。

### `table`

| 項目 | 既定値 | 意味 |
|---|---|---|
| `source` | `npy` | `npy`(`.npy` ファイル)または `model2vec`(Hub の id か、`model.safetensors` のあるローカルのディレクトリ) |
| `path` | 必須 | ファイル、ディレクトリ、Hub の id |
| `random_seed` | `null` | 指定すると、同じ形の正規乱数で値を置き換える(乱数の表の対照) |

表は常に、行ノルムの中央値が 1 になるように割ってから使います。

### `data`

| 項目 | 既定値 | 意味 |
|---|---|---|
| `train_file` | 必須 | `staticlm-prepare` が書いた uint16 の `.bin` |
| `train_windows` | `random` | `random`: ランダムな位置の窓(重複あり)。`epoch`: 重なりのない窓を、1 周ごとに新しいランダムな順で読む |
| `eval_file` | `null` | 学習中の評価(`eval_strategy`)に使う `.bin`。省略可 |
| `max_eval_windows` | `null` | `eval_file` の先頭から取る窓の数 |

### `training`

`StaticLMTrainingArguments` のキーワード引数です。`transformers.TrainingArguments` に次の 3 つを足したものに、`staticlm-train` が自分で読むキーを 1 つ加えています。

| 項目 | 既定値 | 意味 |
|---|---|---|
| `custom_lr_scheduler` | `null` | transformers にない scheduler(`prelim_cosine`)。`lr_scheduler_type` の代わりに使う。既定以外の `lr_scheduler_type` か、空でない `lr_scheduler_kwargs` も指定するとエラーになる |
| `decay_all_parameters` | `false` | bias と LayerNorm の重みにも weight decay をかける |
| `log_spaced_saves` | `false` | `save_steps` ごとの代わりに、llm-jp 版 Megatron-LM と同じ対数間隔の step(1〜9、90 までは 10 ごと、9,900 までは 100 ごと、以降 1,000 ごと)と最後の step で保存する。`save_strategy: steps` が必要。`save_total_limit`、`load_best_model_at_end`、`metric_for_best_model` と併用するとエラー([records.md](records.md) を参照) |
| `use_muon` | `false` | `nn.Linear` の重みの行列(語彙への射影を除く)を `torch.optim.Muon` で、残りを `optim` で学習する |
| `muon_learning_rate` | `0.02` | Muon の学習率の最大値 |
| `muon_momentum` | `0.95` | Muon の momentum |
| `global_batch_size` | `null` | 全プロセス合計の optimizer 1 step あたりの窓の数。`per_device_train_batch_size` の代わりに使い、`per_device_train_batch_size` は `global_batch_size / (データ並列のプロセス数 x gradient_accumulation_steps)` になる。割り切れない場合と、`per_device_train_batch_size` も指定した場合はエラー([distributed.md](distributed.md) を参照) |

DeepSpeed AutoTP(`tensor_parallel.autotp_size` が 1 より大きい場合)は `architecture: rescan` でしか確かめていないので、ほかではエラーにします。DDP と ZeRO はモデルで制限しません。

ほかの項目(`output_dir`、`max_steps`、`per_device_train_batch_size`、`learning_rate`、`adam_beta1`、`bf16`、`report_to`、`deepspeed`、`torch_compile` など)の意味は transformers と同じです。`deepspeed` の設定に `optimizer` か `scheduler` の節がある場合と、DeepSpeed が入っていない場合はエラーになります([distributed.md](distributed.md) を参照)。モデルは `<output_dir>/final` に保存されます。`run_name` を指定しないと、`staticlm-train` が `<設定ファイルの stem>_<YYYYmmdd-HHMMSS>_<job ID>` を入れます([tracking.md](tracking.md) を参照)。

### `records`

`<output_dir>/_staticlm/` に書く run の記録です([records.md](records.md) を参照)。

| 項目 | 既定値 | 意味 |
|---|---|---|
| `enabled` | `true` | `config.yaml`、`run_meta.json`、`uncommitted.patch`、`progress.jsonl` を書く |
| `exclude` | `[]` | `run_meta.json` から外す項目。`git`、`versions`、`gpus`、`hostname`、`environment`、`command` |
| `environment` | Slurm のジョブの変数、`CUDA_VISIBLE_DEVICES`、`WORLD_SIZE`、`LOCAL_WORLD_SIZE` | 設定されていれば記録する環境変数。これ以外の変数は読まない。認証情報に見える名前はエラーにする |
| `max_patch_bytes` | `1000000` | `uncommitted.patch` に書く最大のバイト数。超えた差分は切り詰め、`run_meta.json` の `git.patch_truncated` を `true` にする |

### `tracking`

`report_to: wandb` のときの W&B の指定と、run の記録のうち tracker に送るものの指定です。W&B の指定は `wandb.init` が読む環境変数に渡します([tracking.md](tracking.md) を参照)。`report_to` に `wandb` がないのに `wandb_*` を指定したとき、すでに設定されている環境変数と食い違う値を指定したときはエラーにします。

| 項目 | 既定値 | 意味 |
|---|---|---|
| `wandb_project` | `null` | `WANDB_PROJECT` |
| `wandb_entity` | `null` | `WANDB_ENTITY` |
| `wandb_group` | `null` | `WANDB_RUN_GROUP` |
| `wandb_tags` | `[]` | `WANDB_TAGS`。カンマを含むタグはエラー |
| `extra_run_meta` | `[]` | 既定に加えて W&B と TensorBoard に送る `run_meta.json` の項目。`command`、`environment`、`hostname`、`git_untracked` |

## 評価(`staticlm-eval`)

デコーダは `config/eval/default.yaml`、言語モデルは `config/eval/lm.yaml`、生成の質は `config/eval/lm_generation.yaml` を参照してください。モデルの型は保存した `config.json` から読みます。

| 項目 | 既定値 | 意味 |
|---|---|---|
| `model_path` | 必須 | `save_pretrained` で保存したディレクトリ、または Hub の id |
| `eval_file` | 必須 | uint16 の `.bin` |
| `output_file` | 必須 | 結果の JSON |
| `max_windows` | 4000 | `eval_file` の先頭から取る、`max_position_embeddings` トークンの窓の数 |
| `batch_size` | 256 | 1 回の forward に入れる窓の数 |
| `bf16` | `true` | CUDA で bf16 の autocast を使う。CPU では無視する |
| `noise_ratios` | `[0.2, 0.5]` | 文ベクトルに、この比の長さのノイズを足したときの CE も測る。デコーダ専用で、言語モデルでは `[]` にする |
| `greedy` | `true` | greedy に生成し、語の重なりも測る。デコーダ専用で、言語モデルでは `false` にする |
| `bootstrap_samples` | 1000 | 95% 区間の bootstrap の回数 |
| `seed` | 0 | ノイズ、サンプリング、bootstrap の seed |
| `generation` | `null` | 続きを生成して採点もする(言語モデルだけ。下を参照) |

`generation`([training.md](training.md#生成の質) を参照):

| 項目 | 既定値 | 意味 |
|---|---|---|
| `evaluator_path` | 必須 | 生成したトークンを採点する、保存した `static_lm` のモデル |
| `prefix_length` | 256 | 窓ごとの prompt のトークン数(`span_lm` では `span_length` の倍数) |
| `num_tokens` | 64 | 生成するトークン数(`span_lm` では `span_length` の倍数) |
| `temperatures` | `[1.0, 0.7]` | `static_lm` のサンプリングの温度 |
| `flow_steps` | `[32, 8]` | `plan: flow` の `span_lm` での flow のサンプラーの Euler のステップ数 |

## データの準備(`staticlm-prepare`)

`config/data/wikitext103_potion8m.yaml` を参照してください。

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
