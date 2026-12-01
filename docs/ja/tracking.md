# 実験の追跡

W&B と TensorBoard への記録は、Trainer の `report_to` と transformers の integration に任せています。staticlm が足すのは、run の名前、設定ファイルからの W&B の指定、追加の指標と run の記録の一部を両方に同じ名前で載せること、tracker が入っていないときの分かりやすいエラー、の 4 つです。

## インストール

```bash
pip install 'staticlm[tracking]'   # wandb と tensorboard
```

extra を入れなくても、学習とテストはこれまでどおり動きます。パッケージがないまま `report_to: wandb` や `report_to: tensorboard` を指定した場合は、学習を始める前に extra の名前を示すエラーで止まる仕様です。開発環境では `uv sync` で両方が入ります。

## 有効にする

```yaml
training:
  report_to: [wandb, tensorboard]
  run_name: my_run          # 省略可。下を参照
tracking:
  wandb_project: staticlm
  wandb_entity: my-team     # 省略可
  wandb_group: wsd-sweep    # 省略可
  wandb_tags: [residual, 1layer]
```

コマンドラインなら `--training.report_to='[wandb,tensorboard]' --tracking.wandb_project=staticlm` です。

## run の名前

`staticlm-train` は run に `<設定ファイルの stem>_<YYYYmmdd-HHMMSS>_<job ID>` という名前を付けます。たとえば `default_20261130-090507_12345` です。job ID は `SLURM_JOB_ID` で、Slurm の外では `local` になります。自分で決めるときは `training.run_name` を指定します。この名前が W&B の run 名と、TensorBoard のディレクトリ `<output_dir>/runs/<run_name>/` になります。再開した run は新しい起動として別の名前になるので、1 つの実験の起動は同じ `wandb_group` にまとめてください。

Python から `staticlm.train.run.train` を呼ぶ場合の名前は `training.run_name` の値そのものです。指定がなければ、TensorBoard は Trainer の既定のディレクトリ `<output_dir>/runs/<日時>_<ホスト名>` を使います。

## W&B の指定

staticlm は `wandb.init` を自分では呼びません。`tracking` の項目を、`wandb.init` が読む環境変数に渡すだけです。

| 項目 | 環境変数 |
|---|---|
| `wandb_project` | `WANDB_PROJECT`(W&B の既定は `huggingface`) |
| `wandb_entity` | `WANDB_ENTITY` |
| `wandb_group` | `WANDB_RUN_GROUP` |
| `wandb_tags` | `WANDB_TAGS`(カンマでつなぐ) |

指定しない項目は、環境変数をそのままにします。環境変数がすでに別の値に設定されているときは、どちらかを選ばずにエラーで止めます。`report_to` に `wandb` がないのに `wandb_*` を指定したときと、カンマ(`WANDB_TAGS` の区切り)を含むタグを指定したときもエラーにします。W&B のファイルは、`WANDB_DIR` を設定していなければ `<output_dir>/wandb/` に置きます。ほかの W&B の設定(`WANDB_MODE`、`WANDB_LOG_MODEL`、`WANDB_WATCH` など)は、これまでどおり環境変数から読まれます。

staticlm がこれらの環境変数(と `TENSORBOARD_LOGGING_DIR`)を設定するのは、trainer を作る間と学習の間だけで、終わったら元の値に戻します。また `staticlm.train.run.train` は、自分が始めた W&B の run を終了し、wandb をリセットします(wandb は環境変数をプロセスごとに 1 回しか読まないため)。そのため、同じプロセスで `train` を 2 回呼ぶと、W&B の run も TensorBoard のディレクトリも別々になり、それぞれの指定が使われます。`trainer.train()` を自分で呼ぶ場合は、次の学習の前に W&B の run を終了してください(`wandb.finish()` と `wandb.teardown()`)。

### オフラインと未ログイン

`WANDB_MODE=offline` にすると、ネットワークにもログインにも頼らず `<output_dir>/wandb/offline-run-*` に記録します。あとで `wandb sync` で送れます。既定のオンラインのままログインしていないと、学習の開始時(最初の step の前)に `wandb.init` が `UsageError: No API key configured` を出し、学習は止まります。staticlm が勝手にオフラインに切り替えることはしないので、記録されないまま run が進むことはありません。この機能の設計(設計 v2)では、ログインしていなくても学習を続けることになっていましたが、それとは違う挙動です。続けたいときは `WANDB_MODE=offline` を指定してください。

W&B は自分でもシステムの情報(ホスト、ユーザー名、git の状態、入力したとおりのコマンドライン)を記録します。staticlm の伏せ字はここには及ばないので、オプションで渡した token(`--training.hub_token=...`)はその情報に入ってアップロードされます。token は環境変数で渡し、情報の記録を止める方法は W&B の文書を参照してください。下の表は staticlm が送るものだけを挙げています。

## 両方の tracker に載るもの

| 項目 | W&B | TensorBoard |
|---|---|---|
| Trainer の指標(`loss`、`grad_norm`、`learning_rate`、`eval_loss` など) | `train/<名前>`、`eval/<名前>` | 同じ名前 |
| staticlm の指標(`perplexity`、`param_norm`、`seconds_per_step`、`samples_per_second`、`tokens_per_second`、`max_memory_allocated_gib`、`batch_size`、`consumed_samples`、`optimizer/*`、`muon_learning_rate`、`eval_perplexity`) | `train/<名前>`、`eval/perplexity` | 同じ名前 |
| `TrainingArguments` | run の config | テキスト `args` |
| モデルの config | run の config | テキスト `model_config` |
| `run_meta.json` の一部(下記) | run の config のキー `run_meta` | テキスト `run_meta` |
| 解決済みの staticlm の設定(token は伏せる) | run の config のキー `staticlm_config` | テキスト `staticlm_config` |

`train/` と `eval/` の接頭辞は、両方の integration が使う transformers の `rewrite_logs` が付けます。指標と `run_meta.json` については [records.md](records.md) を参照してください。run の記録が tracker に載るのは、`records.enabled` が true のときだけです。

## 手元に残るものと tracker に送るもの

tracker はほかの人と共有することが多いので、既定では手元の記録より少ない項目だけを送ります。

| 項目 | 手元(`<output_dir>/_staticlm/`) | W&B と TensorBoard |
|---|---|---|
| 解決済みの設定(`config.yaml`)。`*_token` のキーの値は伏せる | 残す | 送る(`staticlm_config`) |
| `git.commit`、`git.dirty` | 残す | 送る |
| `versions`、`gpus`、`world_size` | 残す | 送る |
| `git.untracked`(追跡していないファイルのパス) | 残す | `tracking.extra_run_meta` に `git_untracked` を挙げたときだけ |
| `hostname` | 残す | `hostname` を挙げたときだけ |
| `environment`(Slurm の変数など) | 残す | `environment` を挙げたときだけ |
| `command`(秘密のオプションの値は伏せる) | 残す | `command` を挙げたときだけ |
| `launch`、`time`、`git.patch*` | 残す | 送らない |
| `uncommitted.patch`、`progress.jsonl` | 残す | 送らない |

```yaml
tracking:
  extra_run_meta: [hostname, command]
```

`records.exclude` で外した項目は、どちらにも残りません。
