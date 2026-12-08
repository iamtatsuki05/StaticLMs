# 実験の追跡

W&B と TensorBoard への記録には Trainer の `report_to` と transformers の integration をそのまま使います。StaticLMs が追加する指標も、両方の tracker に同じ名前で記録されます。

## インストール

```bash
pip install 'staticlms[tracking]'   # wandb と tensorboard
```

追跡機能を使わない場合、この extra は不要で、学習とテストはそのまま動きます。パッケージ未導入のまま `report_to: wandb` や `report_to: tensorboard` を指定すると、不足パッケージを示す transformers のエラーになります。エラーが出るのはモデルの作成とテキストのトークン化を終えて Trainer を作る段階で、最初の step より前です。開発環境では `uv sync` で両方のパッケージが入ります。

## 有効にする

```yaml
report_to: [wandb, tensorboard]
run_name: my_run          # 省略可。下を参照
```

設定ファイルではリストを書いて複数の integration を同時に有効にできます。コマンドラインの `--report_to` には integration を 1 つ(`--report_to wandb`)か、導入済みのものすべてを表す `all` を渡してください。W&B の project などは環境変数で指定します(下の「W&B の設定」を参照)。

```bash
export WANDB_PROJECT=staticlms
staticlms train examples/config/train/lm_static.yaml --report_to wandb
```

## run の名前

`run_name` は W&B の run 名になります(省略時は W&B が自動で命名)。TensorBoard では使われず、`TENSORBOARD_LOGGING_DIR` を設定しない限り Trainer の既定ディレクトリ `<output_dir>/runs/<日時>_<ホスト名>/` に書き込まれます。Trainer による push ではこの `runs/` はアップロード対象から外れます([保存と共有](training.md#保存と共有)を参照)。アップロードしたいときは `upload_folder` を直接呼んでください。途中から再開した学習は W&B 上で別の run になるため、1 つの実験に属する実行は環境変数 `WANDB_RUN_GROUP` で同じ group にまとめてください。

## W&B の設定

StaticLMs は `wandb.init` を直接呼ばず、W&B 用の環境変数も変更しません。W&B が参照する環境変数は実行前に設定してください。

| 環境変数 | 意味 |
|---|---|
| `WANDB_PROJECT` | project(W&B の既定は `huggingface`) |
| `WANDB_ENTITY` | team またはユーザー |
| `WANDB_RUN_GROUP` | group |
| `WANDB_TAGS` | タグ(カンマ区切り) |

W&B のローカルファイルは `WANDB_DIR` を指定しなければ作業ディレクトリの `./wandb/` に保存されます。`wandb/` が `output_dir` の直下に作られる場合、Trainer による push ではアップロード対象から外れます([保存と共有](training.md#保存と共有)を参照)。そのほかの W&B の環境変数(`WANDB_MODE`、`WANDB_LOG_MODEL`、`WANDB_WATCH` など)も通常どおり反映されます。

transformers の W&B integration は、プロセス内で開いている run がないときだけ新しい run を開始します。同じプロセスで `report_to: wandb` のまま `staticlms.cli.train.train` を 2 回呼ぶと、両方の学習が 1 つの W&B run にまとまって記録されます。別々の run に分けるには、1 回目のあとで `wandb.finish()` を呼んでください。

### オフラインと未ログイン

`WANDB_MODE=offline` を設定すると、ネットワーク接続やログインなしで `./wandb/offline-run-*`(`WANDB_DIR` 指定時はその配下)に記録できます。記録したデータはあとから `wandb sync` で送信してください。既定のオンラインモードのまま未ログインで実行すると、学習開始時(最初の step の前)に `wandb.init` が `UsageError: No API key configured` を出して停止します。StaticLMs が自動でオフラインモードに切り替えることはないため、記録されないまま学習が進むことはありません。ログインせずに学習を動かす場合は `WANDB_MODE=offline` を明示してください。

W&B はホスト名やユーザー名、git の状態、実行時のコマンドライン文字列といったシステムの情報も自動で記録します。そのため `--hub_token ...` のようにコマンドライン引数で渡した token は、この情報に含まれて送信されてしまいます。token は環境変数で渡し、システムの情報の記録を止めたい場合は W&B の公式文書を確認してください。

## 両方の tracker に記録される内容

| 項目 | W&B | TensorBoard |
|---|---|---|
| Trainer の指標(`loss`、`grad_norm`、`learning_rate`、`eval_loss` など) | `train/<名前>`、`eval/<名前>` | 同じ名前 |
| StaticLMs の指標(`perplexity`、`param_norm`、`seconds_per_step`、`samples_per_second`、`tokens_per_second`、`num_input_tokens_seen`、`max_memory_allocated_gib`、`batch_size`、`consumed_samples`、`optimizer/*`、`muon_learning_rate`、`eval_perplexity`) | `train/<名前>`、`eval/perplexity` | 同じ名前 |
| `TrainingArguments` | run の config | テキスト `args` |
| モデルの config | run の config | テキスト `model_config` |

`train/` と `eval/` の接頭辞は両方の integration が共通で使う transformers の `rewrite_logs` によって付与されます。各指標の意味は [log する指標](training.md#log-する指標) を参照してください。
