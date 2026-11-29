# 学習と評価

## 学習のループ

学習には `transformers.Trainer` を使い、rescan 独自のループは持ちません。checkpoint、再開、logging(`report_to`)、seed、評価の間隔、bf16 の混合精度は Trainer の機能です。`report_to: wandb` や `report_to: tensorboard` を使う場合は、extra の `tracking` を入れてください(`pip install 'rescan[tracking]'`)。[tracking.md](tracking.md) を参照。`ReScanTrainer` が変えるのは次の点です。

- `create_scheduler`: `custom_lr_scheduler` で指定した scheduler を `rescan.train.schedulers.CUSTOM_SCHEDULERS` から作る(今は `prelim_cosine` だけ)。
- `get_decay_parameter_names`: `decay_all_parameters: true` のとき、すべてのパラメータを返す。
- `log`: 各 log に throughput、パラメータのノルム、perplexity、GPU メモリを足す。`log_spaced_saves: true` のときは対数間隔の step で checkpoint を保存する。また `rescan-train` は、解決済みの設定、`run_meta.json`、`progress.jsonl` を `<output_dir>/_rescan/` に書く。[records.md](records.md) を参照。

学習データは、`train_file` の一様にランダムな位置(重複あり)から切り出した `max_positions` トークンの窓の、終わりのない列です。開始位置は、`[training.seed, worker の番号]` を seed にした NumPy の乱数で決めます。seed の違う run どうしで、worker の乱数列が重なることはありません。列に終わりがないので `max_steps` の指定が必要です。1 step で見るトークン数は `per_device_train_batch_size * max_positions` で、同梱の設定では 32,768 です。

## 学習率の scheduler

`training.lr_scheduler_type` で選びます。同梱の既定は WSD(warmup、stable、decay)です。

```yaml
lr_scheduler_type: warmup_stable_decay
warmup_steps: 0.03            # 1 未満の値は max_steps に対する比
lr_scheduler_kwargs:
  num_decay_steps: 3000       # 10,000 step の 30%。stable は残りの step
  decay_type: cosine
  min_lr_ratio: 0.0
```

cosine に替えるには、1 行を変えて WSD 用の引数を外します。

```yaml
lr_scheduler_type: cosine
lr_scheduler_kwargs: {}
```

コマンドラインなら `--training.lr_scheduler_type=cosine --training.lr_scheduler_kwargs='{}'` です。`linear`、`constant_with_warmup`、`cosine_with_min_lr` など、transformers のほかの scheduler も同じように選べます。

`custom_lr_scheduler: prelim_cosine` は予備実験の scheduler で、step `s` の係数は `min(1, (s+1)/warmup) * 0.5 * (1 + cos(pi * s / max_steps))` です。transformers の `cosine` と違い、cosine が warmup の後ではなく step 0 から始まります。`custom_lr_scheduler` は `lr_scheduler_type` の代わりに使うので、`lr_scheduler_type` と `lr_scheduler_kwargs` は指定しないでください。既定以外の `lr_scheduler_type` か、空でない `lr_scheduler_kwargs` を指定するとエラーになります。`prelim_repro.yaml` から transformers の scheduler に戻すときは `--training.custom_lr_scheduler=None` を足します。

## optimizer

既定は Trainer の AdamW で、bias と LayerNorm の重みには weight decay をかけません。一方 `config/train/prelim_repro.yaml` は予備実験と同じく、`optim: adamw_torch`、betas (0.9, 0.95)、全パラメータに `weight_decay: 0.01`(`decay_all_parameters: true`)、勾配の clip 1.0 という設定にしてあります。

## 精度

`bf16: true` のとき、forward は bf16 の autocast の中で計算します。重みと optimizer の状態は float32 のままで、loss は float32 の logits から計算します。`gru` と `lstm` の backbone は autocast を切り、float32 で計算します。

## 評価

`rescan-eval` は `eval_file` の先頭から重ならない窓を `max_windows` 個取って採点します(同梱の設定では `valid.bin` の 32 トークンの窓 4,000 個)。どの指標も窓ごとに計算し、窓の平均と、窓を単位に resample した bootstrap の 95% 区間を報告します。区間は `scipy.stats.bootstrap`(percentile 法、resample の回数は `bootstrap_samples`、`seed` で初期化した NumPy の生成器)で求めます。試作の `boot` と同じ resample を引き、同じ percentile を取ることをテストで確かめています。

| 指標 | 意味 |
|---|---|
| `ce` | トークンの cross-entropy の平均(nats) |
| `ce_q0` 〜 `ce_q3` | 位置を 4 等分したときの、先頭から末尾までの各部分の CE |
| `ce_noise0.2`、`ce_noise0.5` | 文ベクトルの長さの 20% / 50% の長さのランダムな方向を足したときの CE |
| `gen_bag_overlap` | 正しい文ベクトルから greedy に生成したとき、正解のトークンを出せた割合(重複も数える) |
| `gen_bigram_overlap` | 同じことを隣り合う 2 トークンの組で測ったもの |

### 結果の JSON

```json
{
  "model_path": "outputs/default/final",
  "eval_file": "data/wikitext103_potion8m/valid.bin",
  "num_windows": 4000,
  "window_length": 32,
  "device": "NVIDIA A100-SXM4-40GB",
  "metrics": {
    "ce": {"mean": 2.33, "ci_low": 2.31, "ci_high": 2.35},
    "ce_q0": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
  }
}
```

`metrics` の各項目は同じ 3 つの値を持ちます。上の数値は形を示すためのものです。

## Slurm

`scripts/slurm/setup.sbatch` は pip で venv を作り(計算ノードに uv がなくても動く)、`scripts/slurm/train_eval.sbatch` は 1 つの設定で学習して評価します。どちらも作業ディレクトリ `$RESCAN_ROOT` から投入します。`$RESCAN_ROOT` には `code/`(このリポジトリ)、`venv/`、`outputs/`、`logs/` を置きます。具体的なコマンドは [reproduce.md](reproduce.md) にあります。
