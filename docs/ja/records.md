# run の記録と指標

`staticlm-train` は、run をどのコード、ソフトウェア、ハードウェア、設定で動かしたか、いつ開始・再開・保存したかを、ファイルに残します。置き場所は `<output_dir>/_staticlm/` で、Trainer の checkpoint と並びます。書くのは world process zero だけです。ディレクトリ名を `_` で始めているのは、Trainer の `push_to_hub` が `_*` をアップロードから外すためで、記録は手元にだけ残ります。

## Trainer がすでに記録しているもの

次のものは Trainer が残すので、staticlm では重ねて記録しません。

- `checkpoint-<step>/trainer_state.json`: `log_history`(log したすべての値)、global step、`num_input_tokens_seen`([トークン数](#トークン数) を参照)。
- `checkpoint-<step>/training_args.bin`: `TrainingArguments` 全体。
- `include_num_input_tokens_seen` を有効にしたとき(既定では無効。[トークン数](#トークン数) を参照)、学習の各 log に `train_runtime` と `train_tokens_per_second`(この起動の開始からの平均)も付く。

## staticlm が足すファイル

すべて `<output_dir>/_staticlm/` に置きます。

| ファイル | 書く時点 | 内容 |
|---|---|---|
| `config.yaml` | 学習の開始時 | 与えられた引数。フラットな設定ファイルにコマンドラインの flag を重ね、`run_name` を指定しなかったときは既定の名前を加えたもの。`_token` で終わるキー(`hub_token` など)の値は、`TrainingArguments.to_dict` と同じく `<KEY>` に置き換える。フラットな引数ファイルなので、`staticlm-train <output_dir>/_staticlm/config.yaml` で同じ設定を再実行できる(token を使った run では token を渡し直す) |
| `run_meta.json` | 学習の開始時 | コード、ソフトウェア、ハードウェア、起動の情報(下表) |
| `uncommitted.patch` | 学習の開始時。追跡中のファイルに未 commit の変更があるときだけ | `git diff HEAD --binary` をバイト列のまま書く。`run_records_max_patch_bytes`(既定 1,000,000)で切り詰める |
| `progress.jsonl` | 開始、再開、checkpoint の保存、終了のたびに追記 | 1 行に 1 つの JSON |

同じ `output_dir` に 2 回目に起動したとき(ふつうは再開)は `config.1.yaml`、`run_meta.1.json`、`uncommitted.1.patch`(その次は `.2`)に書くので、初回のファイルは上書きされません。2 回目の `progress.jsonl` の行には `"launch": 1` が付きます。

### `run_meta.json`

| キー | 内容 | `run_records_exclude` で外す名前 |
|---|---|---|
| `launch` | `output_dir` への初回の起動は 0、以降 1、2、... | 外せない |
| `time` | UTC との差を付けたローカル時刻 | 外せない |
| `world_size` | 学習のプロセス数 | 外せない |
| `git` | `commit`、`dirty`、`untracked`(追跡していないファイルのパス)。追跡中のファイルに変更があるときは、さらに `patch`(ファイル名)、`patch_bytes`(差分全体の大きさ)、`patch_truncated`。コードが staticlm の git の checkout にないときは `null` | `git` |
| `versions` | `python`、`torch`、`cuda`(torch のビルドに使った CUDA の版)、`transformers`、`staticlm` | `versions` |
| `gpus` | 見えている CUDA デバイスの `count` と `names` | `gpus` |
| `hostname` | `socket.gethostname()` | `hostname` |
| `environment` | `run_records_environment` に挙げた変数のうち、設定されているもの | `environment` |
| `command` | `sys.argv`。名前に `token`、`key`、`secret`、`password` を含むオプションの値は、`--name=value` と `--name value` のどちらの形でも `<MASKED>` に置き換える(パスにホームディレクトリが含まれることがある) | `command` |

git の状態は、import した `staticlm` パッケージを含む checkout から読みます。`pip install -e` や `uv sync` で入れた場合は、このリポジトリそのものです。記録するのは、その checkout が staticlm のリポジトリであるとき(最上位に project 名が `staticlm` の `pyproject.toml` があり、パッケージが `src/staticlm` にあるとき)だけです。wheel として入れた場合(`pip install git+https://github.com/iamtatsuki05/staticlm.git` や `pip install staticlm`。`[tracking]` の有無は問わない)はパッケージが `site-packages` にあるので、git の情報は残らず `git` は `null` になります。仮想環境やホームディレクトリが別の git リポジトリの中にあっても同じです。

集められなかった項目(staticlm の checkout の中で git が無い・失敗する、GPU の問い合わせが例外を出すなど)は `null` にして、その名前を警告で 1 回出します。学習は止めません。

`environment` は許可リストで、挙げた名前以外の変数は読みません。既定のリストは `SLURM_JOB_ID`、`SLURM_JOB_NAME`、`SLURM_ARRAY_JOB_ID`、`SLURM_ARRAY_TASK_ID`、`SLURM_JOB_PARTITION`、`SLURM_JOB_NUM_NODES`、`SLURM_NTASKS`、`SLURM_GPUS_ON_NODE`、`SLURM_CPUS_PER_TASK`、`CUDA_VISIBLE_DEVICES`、`WORLD_SIZE`、`LOCAL_WORLD_SIZE` です。`TOKEN`、`KEY`、`SECRET`、`PASSWORD`、`PASSWD`、`CREDENTIAL`、`AUTH` を含む名前は、引数を解析する時点でエラーにします。

マシンの情報を残さないようにするには、次のように書きます。

```yaml
run_records_exclude: [hostname, command]
```

`save_run_records: false`(または `--no_save_run_records`)にすると、これらのファイルを 1 つも書きません。

### `progress.jsonl`

```json
{"event": "start", "time": "2026-11-30T10:00:00+09:00", "step": 0, "num_input_tokens_seen": 0, "job_id": "12345", "world_size": 1, "launch": 0}
{"event": "save", "time": "2026-11-30T10:20:00+09:00", "step": 2000, "num_input_tokens_seen": 65536000, "job_id": "12345", "world_size": 1, "launch": 0, "checkpoint": "checkpoint-2000"}
{"event": "resume", "time": "2026-11-30T12:00:00+09:00", "step": 2000, "num_input_tokens_seen": 65536000, "job_id": "12346", "world_size": 1, "launch": 1}
{"event": "end", "time": "2026-11-30T13:00:00+09:00", "step": 10000, "num_input_tokens_seen": 327680000, "job_id": "12346", "world_size": 1, "launch": 1}
```

`event` は `start`、`resume`(checkpoint から始めた)、`save`、`end` のどれかです。`job_id` は `SLURM_JOB_ID` で、Slurm の外では `null` です。`num_input_tokens_seen` は `step` までに学習した入力トークン数です([トークン数](#トークン数) を参照)。途中で落ちた run には `end` の行がありません。

## log する指標

`logging_steps` ごとに、`StaticLMTrainer.log` が Trainer の `loss`、`grad_norm`、`learning_rate` に次の値を足します。Trainer が値を `log_history` に写し、`report_to` の integration に渡す前に足すので、どの記録先にも同じ名前で載ります。

| 名前 | 意味 |
|---|---|
| `perplexity` | `exp(loss)` |
| `param_norm` | 学習するすべてのパラメータの L2 ノルム(固定した静的テーブルは含めない) |
| `batch_size` | optimizer の 1 step あたりのブロックの数。データ並列の全プロセスの合計(Trainer の全体の batch) |
| `consumed_samples` | そこまでに学習したブロックの数。`global_step x batch_size`。batch の大きさ、accumulation の step 数、プロセス数を変えて再開した後は正しくない |
| `optimizer/{variance,variance_sqrt,momentum,weight}_{l2,l1,abs_max}` | optimizer が Adam の状態を持つすべてのパラメータにわたる 12 個の値。二次モーメントの推定(`exp_avg_sq`)、その平方根、一次モーメントの推定(`exp_avg`)、重みのそれぞれについて、L2 ノルム、L1 ノルム、絶対値の最大。llm-jp 版 Megatron-LM が `optimizer/...` として log する値で、W&B では `train/optimizer/...` と表示される。これらの状態を持たないパラメータは含めない。DeepSpeed の ZeRO と AutoTP では、このプロセスが持つ分のパラメータだけの値になる |
| `optimizer/muon_{momentum,weight}_{l2,l1,abs_max}` | `use_muon` のとき。Muon の momentum buffer と、Muon が更新する行列についての同じ 3 つのノルム。このとき上の `variance`、`momentum`、`weight` は、もう一方の optimizer のパラメータだけの値になる |
| `muon_learning_rate` | `use_muon` のとき。Trainer の `learning_rate`(もう一方の optimizer のもの)と同じ step での Muon の学習率。torch が行列ごとにかける `sqrt(max(1, 行数 / 列数))` 倍の補正の前の値 |
| `seconds_per_step` | log の間隔での、optimizer の 1 step あたりの経過時間。データの読み込みは含め、評価と checkpoint の保存は含めない。計時は各起動の最初の step から始めるので、起動の準備と、再開時に checkpoint より前に読んだ batch を読み飛ばす時間は含めない(その最初の step のデータの読み込みも含めない) |
| `samples_per_second` | 間隔内の 1 秒あたりのブロックの数。全プロセスの合計で、Trainer の全体の batch(`per_device_train_batch_size x データ並列のプロセス数 x gradient_accumulation_steps`)/ `seconds_per_step`。AutoTP の rank どうしは同じ batch を読むので 1 つとして数える |
| `tokens_per_second` | 間隔内の 1 秒あたりの入力トークン数。全プロセスの合計で、AutoTP の rank は 1 つとして数える。`samples_per_second x block_size` |
| `num_input_tokens_seen` | ここまでに学習した入力トークン数。評価と最後の log を含むすべての log に付く。[トークン数](#トークン数) を参照 |
| `max_memory_allocated_gib` | 前回の log 以降の、このプロセスの GPU での `torch.cuda.max_memory_allocated` の最大値。CPU では出さない |
| `eval_perplexity` | `exp(eval_loss)`。評価のたびに log する |

`samples_per_second` と `tokens_per_second` は log の間隔ごとの値です。Trainer の `train_tokens_per_second` は起動の開始からの平均なので、意味が違います。

### トークン数

学習のブロックはどれも同じ長さ `block_size` なので、staticlm はトークン数を step から数えます。`num_input_tokens_seen = global_step x batch_size x block_size` です。`block_size` は学習の dataset の `input_ids` の feature から読みます。この feature は、`staticlm.data.language_modeling` が作るとおり全ブロックに共通の長さを宣言しています(`List(Value('int32'), length=block_size)`。`streaming` でも同じ)。長さが 1 つに決まらない dataset はエラーになり、そのメッセージは `include_num_input_tokens_seen` を案内します。`batch_size` は Trainer の全体の train batch size(`per_device_train_batch_size x gradient_accumulation_steps x データ並列のプロセス数`)です。どの step も batch を読まず、GPU を待ちません。staticlm はこの値を `state.num_input_tokens_seen` に書くので、log、`trainer_state.json`、`progress.jsonl` には同じ値が載ります。gradient accumulation と DDP で変わるのは `batch_size` で、式は変わりません。再開したときは checkpoint の step から数え直します。`consumed_samples` と同じく、run のどの起動でも `batch_size` が同じだと仮定しています。`global_batch_size` を使えば、GPU の数を変えても `batch_size` は変わりません。DeepSpeed AutoTP では rank が 1 つの batch を共有し、その batch を 1 回だけ数えます。`accelerator_config.split_batches: true` はこの数え方と併用するとエラーです。Trainer の全体の train batch size が、各プロセスの取り分を 1 つの batch として数えてしまうためです。

この数え方は、どの batch も満杯だと仮定しています。epoch の最後の batch は残りのブロックだけを持ち、`batch_size` より少ないのに、満杯の batch として数えます。そのため、数えた値は epoch ごとに 1 batch 未満だけ実際より多くなります。同梱の設定では 0.03% 未満です(推定。どの設定も 10,000 step 以上を学習し、その間に始まる epoch は 3 つ以下です)。一方で、40 個のブロックを 16 個ずつの batch で 6 step 学習すると 20% 多くなります。正確な値が必要なときは、最後の batch を読み飛ばす `dataloader_drop_last: true` にするか(数えた値が Trainer の値と一致することをテストで確かめています)、Trainer 自身の数え方を使ってください。

packing した行(`packing: true`、[training.md](training.md#packing) を参照)は長さがそろわないので、staticlm は平均の長さで数えます。`num_input_tokens_seen = round(global_step x batch_size x 行の平均の長さ)` で、行の平均の長さは、学習の行のトークン数(padding を除く)を行の数で割った値です。学習の開始時に一度だけ求めます。どの step も batch を読みません。batch には平均と違う長さの行が入るので、step ごとの値は推定です。epoch を通せば誤差は打ち消し合います(上で述べた最後の batch の分は残ります)。再開したときは checkpoint の step から数え直します。`include_num_input_tokens_seen: true` は各 batch の padding も数えます。`non_padding` は `[PAD]` でない id を数えます。packing の batch は `attention_mask` を持たないからです。そのため数は行のトークンから、本文中の `[PAD]`(potion の tokenizer はこれも id 0 にします)を引いたものになります(本文に `[PAD]` がないテキストで、1 epoch で一致することをテストで確かめています)。

Trainer 自身の数え方を使わないのは、micro-batch ごとに `.item()` を呼び、そのたびに CPU が GPU を待つからです([GPU を待つ step](training.md#gpu-を待つ-step) を参照)。Trainer の数え方を使うには `include_num_input_tokens_seen: true`(または `non_padding`)にします。このとき staticlm は数えず、log、`trainer_state.json`、`progress.jsonl` の `num_input_tokens_seen` には Trainer の値が入ります。`tokens_per_second` は間隔内の Trainer の値を秒で割ったものになり、学習の各 log に Trainer の `train_runtime` と `train_tokens_per_second` も付きます。AutoTP では、Trainer の `num_input_tokens_seen` と `train_tokens_per_second` は全 rank の batch を足すので、学習したトークン数の `autotp_size` 倍になります。staticlm の `tokens_per_second` はその分を割っています。

### NaN や無限大の loss で学習が止まる

staticlm は `logging_nan_inf_filter: false` にしています(Trainer の既定は `true`)。どこかの step の loss が NaN か無限大になると、その間隔で log する `loss` も NaN か無限大になります。`StaticLMTrainer.log` はその log を `log_history` と tracker に渡してから `RuntimeError` を投げます。同梱の設定のように log の step で checkpoint を保存する場合は、その step の checkpoint を保存する前に止まるので、`save_total_limit` が最後の正常な checkpoint を消すことはありません。次の場合は、2 つの log の間に保存した checkpoint の重みが NaN になることがあります。`save_steps` が `logging_steps` の倍数でない場合、`log_spaced_saves` を使う場合、`max_steps` が `logging_steps` の倍数でないときの最後の step です。最後の log の後に NaN が出ると最後の `train_loss` が NaN になり、その log で学習が止まります。`staticlm-train` が `final/` を保存する前です。fp16 の loss scaler を使わない場合、そのような step が 1 回あると重みが NaN になり、学習は元に戻りません。最後の checkpoint から、たとえば `learning_rate` を下げて再開してください。

この確認は、Trainer が `logging_steps` ごとにすでに平均している loss を読むだけなので、待ちは増えません。有限のまま大きくなる loss は検出しません。それには `loss`、`grad_norm`、`optimizer/*` のノルムを見てください。

`logging_nan_inf_filter: true` にすると、Trainer は NaN や無限大の step の loss を、その間隔のそれまでの step の平均で置き換え、学習は `max_steps` まで続きます。評価でも NaN や無限大のブロックを `eval_loss` から除きます。重みが NaN になると以降の step はすべて NaN になり、log される `loss` は `0.0`(`perplexity` は 1.0)、`grad_norm` は NaN になります。fp16 で loss scaler にそのような step を飛ばさせて学習を続けたい場合は `true` にしてください。

## 対数間隔の checkpoint

`log_spaced_saves: true` にすると、llm-jp 版の Megatron-LM と同じ step で保存します。1〜9、90 までは 10 ごと、9,900 までは 100 ごと、それ以降は 1,000 ごとで、最後の step でも保存します。`save_steps` の規則を置き換えるので `save_steps` は使わず、`save_strategy: steps` が必要です。

次の項目は `log_spaced_saves` と一緒に指定するとエラーになります。

- `save_total_limit`: 対数間隔で残したい序盤の checkpoint を消してしまう。同梱の設定は `save_total_limit: 1` を指定しているので、その行を消す。flag では `null` に戻せない。
- `load_best_model_at_end` と `metric_for_best_model`: 評価で最良だった step はたいてい保存する step ではないので、Trainer が最良でない checkpoint を残したり読み込んだりする。
