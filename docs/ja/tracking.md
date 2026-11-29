# 実験の追跡

W&B と TensorBoard への記録は、Trainer の `report_to` と transformers の integration に任せています。rescan が足すのは、run の名前、設定ファイルからの W&B の指定、追加の指標と run の記録を両方に同じ名前で載せること、tracker が入っていないときの分かりやすいエラー、の 4 つです。

## インストール

```bash
pip install 'rescan[tracking]'   # wandb と tensorboard
```

extra を入れなくても、学習とテストはこれまでどおり動きます。パッケージがないまま `report_to: wandb` や `report_to: tensorboard` を指定した場合は、学習を始める前に extra の名前を示すエラーで止まる仕様です。開発環境では `uv sync` で両方が入ります。

## 有効にする

```yaml
training:
  report_to: [wandb, tensorboard]
  run_name: my_run          # 省略可。下を参照
tracking:
  wandb_project: rescan
  wandb_entity: my-team     # 省略可
  wandb_group: wsd-sweep    # 省略可
  wandb_tags: [residual, 1layer]
```

コマンドラインなら `--training.report_to='[wandb,tensorboard]' --tracking.wandb_project=rescan` です。

## run の名前

`rescan-train` は run に `<設定ファイルの stem>_<YYYYmmdd-HHMMSS>_<job ID>` という名前を付けます。たとえば `default_20261130-090507_12345` です。job ID は `SLURM_JOB_ID` で、Slurm の外では `local` になります。自分で決めるときは `training.run_name` を指定します。この名前が W&B の run 名と、TensorBoard のディレクトリ `<output_dir>/runs/<run_name>/` になります。再開した run は新しい起動として別の名前になるので、1 つの実験の起動は同じ `wandb_group` にまとめてください。

Python から `rescan.train.run.train` を呼ぶ場合の名前は `training.run_name` の値そのものです。指定がなければ、TensorBoard は Trainer の既定のディレクトリ `<output_dir>/runs/<日時>_<ホスト名>` を使います。

## W&B の指定

rescan は `wandb.init` を自分では呼びません。`tracking` の項目を、`wandb.init` が読む環境変数に渡すだけです。

| 項目 | 環境変数 |
|---|---|
| `wandb_project` | `WANDB_PROJECT`(W&B の既定は `huggingface`) |
| `wandb_entity` | `WANDB_ENTITY` |
| `wandb_group` | `WANDB_RUN_GROUP` |
| `wandb_tags` | `WANDB_TAGS`(カンマでつなぐ) |

指定しない項目は、環境変数をそのままにします。環境変数がすでに別の値に設定されているときは、どちらかを選ばずにエラーで止めます。W&B のファイルは、`WANDB_DIR` を設定していなければ `<output_dir>/wandb/` に置きます。ほかの W&B の設定(`WANDB_MODE`、`WANDB_LOG_MODEL`、`WANDB_WATCH` など)は、これまでどおり環境変数から読まれます。

### オフラインと未ログイン

`WANDB_MODE=offline` にすると、ネットワークにもログインにも頼らず `<output_dir>/wandb/offline-run-*` に記録します。あとで `wandb sync` で送れます。既定のオンラインのままログインしていないと、学習の開始時(最初の step の前)に `wandb.init` が `UsageError: No API key configured` を出して止まります。rescan が勝手にオフラインに切り替えることはしないので、記録されないまま run が進むことはありません。

W&B は自分でもシステムの情報(ホスト、git の状態、コマンド)を記録します。止める方法は W&B の文書を参照してください。

## 両方の tracker に載るもの

| 項目 | W&B | TensorBoard |
|---|---|---|
| Trainer の指標(`loss`、`grad_norm`、`learning_rate`、`eval_loss` など) | `train/<名前>`、`eval/<名前>` | 同じ名前 |
| rescan の指標(`perplexity`、`param_norm`、`seconds_per_step`、`samples_per_second`、`tokens_per_second`、`max_memory_allocated_gib`、`eval_perplexity`) | `train/<名前>`、`eval/perplexity` | 同じ名前 |
| `TrainingArguments` | run の config | テキスト `args` |
| モデルの config | run の config | テキスト `model_config` |
| `run_meta.json`(起動の番号、git、版、GPU など) | run の config のキー `run_meta` | テキスト `run_meta` |
| 解決済みの rescan の設定 | run の config のキー `rescan_config` | テキスト `rescan_config` |

`train/` と `eval/` の接頭辞は、両方の integration が使う transformers の `rewrite_logs` が付けます。指標と `run_meta.json` については [records.md](records.md) を参照してください。run の記録が tracker に載るのは、`records.enabled` が true のときだけです。
