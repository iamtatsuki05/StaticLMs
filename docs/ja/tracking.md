# 実験の追跡

W&B と TensorBoard への記録は、Trainer の `report_to` と transformers の integration に任せています。staticlm が足すのは、run の名前、追加の指標と run の記録の一部を両方に同じ名前で載せること、tracker が入っていないときの分かりやすいエラー、の 3 つです。

## インストール

```bash
pip install 'staticlm[tracking]'   # wandb と tensorboard
```

extra を入れなくても、学習とテストはこれまでどおり動きます。パッケージがないまま `report_to: wandb` や `report_to: tensorboard` を指定した場合は、学習を始める前に extra の名前を示すエラーで止まる仕様です。開発環境では `uv sync` で両方が入ります。

## 有効にする

```yaml
report_to: [wandb, tensorboard]
run_name: my_run          # 省略可。下を参照
```

コマンドラインの `--report_to` には integration を 1 つ(`--report_to wandb`)か、入っているものすべてを表す `all` を渡します。W&B の project などは環境変数で指定します(下の「W&B の指定」を参照)。

```bash
export WANDB_PROJECT=staticlm
staticlm-train config/train/default.yaml --report_to wandb
```

## run の名前

`staticlm-train` は run に `<設定ファイルの stem>_<YYYYmmdd-HHMMSS>_<job ID>` という名前を付けます。たとえば `default_20261130-090507_12345` です。job ID は `SLURM_JOB_ID` で、Slurm の外では `local` になります。自分で決めるときは `run_name` を指定します。この名前は W&B の run 名で、TensorBoard では使われません。TensorBoard の書き込み先は、`TENSORBOARD_LOGGING_DIR` を設定していなければ Trainer の既定のディレクトリ `<output_dir>/runs/<日時>_<ホスト名>/` です。再開した run は新しい起動として別の名前になるので、1 つの実験の起動は同じ W&B の group(`WANDB_RUN_GROUP`)にまとめてください。

`parse_arguments` も同じ既定の名前を付けるので、Python から `train(parse_arguments([...]))` と呼んでも run の名前は同じ規則で決まります。

## W&B の指定

staticlm は `wandb.init` を自分では呼ばず、環境変数も設定しません。W&B が読む次の環境変数を自分で設定してください。

| 環境変数 | 意味 |
|---|---|
| `WANDB_PROJECT` | project(W&B の既定は `huggingface`) |
| `WANDB_ENTITY` | team またはユーザー |
| `WANDB_RUN_GROUP` | group |
| `WANDB_TAGS` | タグ(カンマ区切り) |

W&B のファイルは、`WANDB_DIR` を設定していなければ作業ディレクトリの `./wandb/` に置かれます。ほかの W&B の設定(`WANDB_MODE`、`WANDB_LOG_MODEL`、`WANDB_WATCH` など)は、これまでどおり環境変数から読まれます。

transformers の W&B の integration は、開いている run がないときだけ run を始めます。そのため、同じプロセスで `report_to: wandb` のまま `staticlm.train.run.train` を 2 回呼ぶと、2 回の学習が同じ W&B の run に記録されます。run を分けるには、間で `wandb.finish()` を呼んでください。

### オフラインと未ログイン

`WANDB_MODE=offline` にすると、ネットワークにもログインにも頼らず `./wandb/offline-run-*`(`WANDB_DIR` を設定していればその下)に記録します。あとで `wandb sync` で送れます。既定のオンラインのままログインしていないと、学習の開始時(最初の step の前)に `wandb.init` が `UsageError: No API key configured` を出し、学習は止まります。staticlm が勝手にオフラインに切り替えることはしないので、記録されないまま run が進むことはありません。この機能の設計(設計 v2)では、ログインしていなくても学習を続けることになっていましたが、それとは違う挙動です。続けたいときは `WANDB_MODE=offline` を指定してください。

W&B は自分でもシステムの情報(ホスト、ユーザー名、git の状態、入力したとおりのコマンドライン)を記録します。staticlm の伏せ字はここには及ばないので、オプションで渡した token(`--hub_token ...`)はその情報に入ってアップロードされます。token は環境変数で渡し、情報の記録を止める方法は W&B の文書を参照してください。下の表は staticlm が送るものだけを挙げています。

## 両方の tracker に載るもの

| 項目 | W&B | TensorBoard |
|---|---|---|
| Trainer の指標(`loss`、`grad_norm`、`learning_rate`、`eval_loss` など) | `train/<名前>`、`eval/<名前>` | 同じ名前 |
| staticlm の指標(`perplexity`、`param_norm`、`seconds_per_step`、`samples_per_second`、`tokens_per_second`、`num_input_tokens_seen`、`max_memory_allocated_gib`、`batch_size`、`consumed_samples`、`optimizer/*`、`muon_learning_rate`、`eval_perplexity`) | `train/<名前>`、`eval/perplexity` | 同じ名前 |
| `TrainingArguments` | run の config | テキスト `args` |
| モデルの config | run の config | テキスト `model_config` |
| `run_meta.json` の一部(下記) | run の config のキー `run_meta` | テキスト `run_meta` |
| 与えられた staticlm の引数(token は伏せる) | run の config のキー `staticlm_config` | テキスト `staticlm_config` |

`train/` と `eval/` の接頭辞は、両方の integration が使う transformers の `rewrite_logs` が付けます。指標と `run_meta.json` については [records.md](records.md) を参照してください。run の記録が tracker に載るのは、`save_run_records` が true のときだけです。

## 手元に残るものと tracker に送るもの

tracker はほかの人と共有することが多いので、既定では手元の記録より少ない項目だけを送ります。

| 項目 | 手元(`<output_dir>/_staticlm/`) | W&B と TensorBoard |
|---|---|---|
| 与えられた引数(`config.yaml`)。`*_token` のキーの値は伏せる | 残す | 送る(`staticlm_config`) |
| `git.commit`、`git.dirty` | 残す | 送る |
| `versions`、`gpus`、`world_size` | 残す | 送る |
| `git.untracked`(追跡していないファイルのパス) | 残す | `tracker_extra_run_meta` に `git_untracked` を挙げたときだけ |
| `hostname` | 残す | `hostname` を挙げたときだけ |
| `environment`(Slurm の変数など) | 残す | `environment` を挙げたときだけ |
| `command`(秘密のオプションの値は伏せる) | 残す | `command` を挙げたときだけ |
| `launch`、`time`、`git.patch*` | 残す | 送らない |
| `uncommitted.patch`、`progress.jsonl` | 残す | 送らない |

```yaml
tracker_extra_run_meta: [hostname, command]
```

`run_records_exclude` で外した項目は、どちらにも残りません。
