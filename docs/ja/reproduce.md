# 予備実験の再現

staticlm は、1 ファイルの試作コード(`sd.py`。このリポジトリの外にある)から切り出したものです。両者が同じものであることを、3 つの確認で示します。同じ重みなら同じ logits になること、同じコーパスから同じトークンのファイルができること、同じ学習の設定で同じ dev の CE になることです。

## 1. 同じ重みで同じ logits

`scripts/tools/check_prelim_parity.py` は `sd.py` を import して `Span` モデル(`--mode span --plan true --target c`)を作ります。backbone 5 通り(Transformer 0 層・1 層・4 層、GRU 1 層、LSTM 1 層)と条件づけ 3 通りの組み合わせごとに、重みをすべて乱数にしてから `ReScanDecoder` に写し、1 バッチの logits と CE を float32 で比べます。

```bash
uv run python scripts/tools/check_prelim_parity.py --sd_path /path/to/prelim/sd.py \
    --output tests/staticlm/model/data/prelim_parity.npz
```

15 通りすべてで差は 4.8e-7 以内でした(許容 1e-5)。`.npz` には入力、重み、`sd.py` の logits を保存してあり、`tests/staticlm/model/test_prelim_parity.py` が `sd.py` なしで CI の中で同じ比較をします。

### オプションの対応

| `sd.py` | staticlm |
|---|---|
| `--cond z` | `conditioning: raw` |
| `--cond z --tok_static` | `conditioning: show_rows` |
| `--cond res` | `conditioning: residual` |
| `--arch tf/gru/lstm --layers N` | `backbone: transformer/gru/lstm`、`num_layers: N` |
| `--T 32 --K 32` | `max_positions: 32` |
| `--width 256` | `hidden_size: 256` |
| `--bs 1024` | `per_device_train_batch_size: 1024` |

### state dict のキーの対応

| `sd.py` の `Span` | `ReScanDecoder` |
|---|---|
| `Ec` | `static_table` |
| `tok.weight` | `token_embedding.weight` |
| `offs.weight` | `offset_embedding.weight` |
| `Wc.weight` | `conditioning.sentence_proj.weight` |
| `tok_s.weight` | `conditioning.row_proj.weight` |
| `real.pos.weight` | `backbone.position_embedding.weight`(`num_layers > 0` のときだけ) |
| `real.blocks.{i}.n1.*` / `n2.*` | `backbone.layers.{i}.norm1.*` / `norm2.*` |
| `real.blocks.{i}.att.qkv.*` / `att.o.*` | `backbone.layers.{i}.attn.qkv.*` / `attn.out.*` |
| `real.blocks.{i}.ff.0.*` / `ff.2.*` | `backbone.layers.{i}.mlp.0.*` / `mlp.2.*` |
| `real.norm.*` | `backbone.norm.*` |
| `real.rnn.*` | `backbone.rnn.*` |
| `out.*` | `lm_head.*` |
| `Eu`、`gk`、`Ecz`、`Wo.weight`、`log_s` | この経路では使わないので捨てる |

## 2. 同じコーパスから同じトークンのファイル

`staticlm-prepare config/data/wikitext103_potion8m.yaml` が書く `valid.bin`、`test.bin`、`table.npy` は、試作の `prep_data.py` が書いたファイルと 1 バイト単位で一致します(MD5 が同じ)。`train.bin` は照合していません。また、3 節のクラスタでの学習も `staticlm-prepare` が書いた `train.bin` は使っていません。job は `--data.train_file` で試作のデータディレクトリ(`sd-prelim/data/`)の `train.bin` を指しており、試作の `train.bin` をそのまま読んで学習しました。

## 3. 同じ設定で同じ dev の CE

`config/train/prelim_repro.yaml` には試作と同じ設定を書いてあります。`prelim_cosine`(warmup 300)、学習率 1e-3、AdamW の betas (0.9, 0.95)、全パラメータに weight decay 0.01、勾配の clip 1.0、32,768 トークン(GPU 1 枚で 32 トークンの窓 1,024 個)の step を 10,000 回、Transformer 1 層、bf16 の autocast、seed 0 という組み合わせで、dev の値は `valid.bin` の先頭 4,000 窓の CE の平均を使います。

Trainer はバッチを試作とは別の乱数列から作るので、bit 単位では一致しません。試作の値から 0.03 nats 以内に入ることを目標にします。

Slurm のクラスタで、このリポジトリを `$R/code` に、トークンのファイルを `$DATA` に置いた場合のコマンド:

```bash
cd $R
export STATICLM_ROOT=$R DATA_DIR=$DATA
sbatch --export=ALL,PYTHON=/path/to/python3.12 code/scripts/slurm/setup.sbatch
# setup の job が終わってから:
for c in residual raw; do
  sbatch --export=ALL,CONFIG=config/train/prelim_repro.yaml,NAME=prelim_$c,TRAIN_ARGS=--model.conditioning=$c \
    code/scripts/slurm/train_eval.sbatch
  sbatch --export=ALL,CONFIG=config/train/default.yaml,NAME=wsd_$c,TRAIN_ARGS=--model.conditioning=$c \
    code/scripts/slurm/train_eval.sbatch
done
```

### 結果

1 job に RTX 3090 を 1 枚使いました(Slurm の job 73784〜73787、1 本あたり約 16 分)。この run は、リポジトリを pull request の積み重ねで作り直す前の、最初の版の staticlm で回しました。dataloader の worker の seed の決め方を変える前の commit です。モデル、データ、学習のコードはここと同じですが、`dataloader_num_workers: 4` では今のコードはバッチの列が変わるため、回し直しても同じ値にはなりません。dev の CE は 32 トークンの窓 4,000 個の平均で、括弧内は窓を単位にした bootstrap の 95% 区間です。

| 設定 | 条件づけ | dev の CE | 試作 | 差 |
|---|---|---|---|---|
| `prelim_repro.yaml` | `residual` | 2.3338 [2.3172, 2.3510] | 2.3332 | +0.0006 |
| `prelim_repro.yaml` | `raw` | 3.0203 [3.0002, 3.0416] | 3.0339 | -0.0136 |
| `default.yaml`(WSD) | `residual` | 2.1868 [2.1710, 2.2033] | | |
| `default.yaml`(WSD) | `raw` | 2.7771 [2.7576, 2.7979] | | |

`prelim_repro` の 2 本は、どちらも試作の値から 0.03 nats 以内に入りました。`residual` の 2.3338 は、試作を A100 で回し直した値(2.3338)とも小数 4 桁まで一致しますが、別々の run です。丸める前の平均は 2.33381(staticlm)と 2.33379(試作の回し直し)、区間は [2.3172, 2.3510] と [2.3176, 2.3508] です。greedy 生成の重なりも試作に近く、`residual` でトークン 0.578 / 2 トークン 0.198(試作 0.575 / 0.194)、`raw` で 0.445 / 0.165(0.438 / 0.164)でした。どの値も seed 1 つで測ったものなので、差には seed による揺れも含まれますが、その大きさはこの実験では測っていません。WSD の行は既定の設定の値を記録したもので、調整はしていません。
