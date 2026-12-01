# 予備実験の再現

staticlm は、1 ファイルの試作コード(`prelim/sd.py`。照合の基準としてこのリポジトリに残してある)から切り出したものです。両者が同じものであることを、3 つの確認で示します。同じ重みなら同じ logits になること、同じコーパスから同じトークンのファイルができること、同じ学習の設定で同じ dev の CE になることです。

## 1. 同じ重みで同じ logits

`scripts/tools/check_prelim_parity.py` は `sd.py` を import してモデルを作り、重みをすべて乱数にしてから staticlm の対応するモデルに写し、1 バッチの logits と loss を float32 で比べます。

- デコーダ: `Span`(`--mode span --plan true --target c`)と `ReScanDecoder`。backbone 5 通り(Transformer 0 層・1 層・4 層、GRU 1 層、LSTM 1 層)と条件づけ 3 通りの組み合わせ
- 二段の言語モデル: `Span`(`--mode span` と `--mode planner`)と `SpanLM`、および `flow.py` と `plan: flow` の `SpanLM`(下を参照)

```bash
uv run python scripts/tools/check_prelim_parity.py --sd_path prelim/sd.py \
    --output tests/staticlm/experimental/data/prelim_rescan_parity.npz \
    --span_output tests/staticlm/experimental/data/prelim_span_parity.npz
```

デコーダの 15 通りはすべて差が 4.8e-7 以内、二段の 22 通りはすべて 3.6e-7 以内、flow の 4 通りはすべて完全に一致しました(許容 1e-5)。`.npz` には入力、重み、`sd.py` の出力を保存してあり、`tests/staticlm/experimental/test_prelim_parity.py` が `sd.py` なしで CI の中で同じ比較をします。

言語モデル(`StaticLMForCausalLM`)は、もう `Direct` と照合しません。Transformer が transformers のモデル(既定は GPT-2)になり、初期化、ラベルのずらし方、BOS の位置がないことも transformers に合わせたので、同じ重みでも `Direct` の logits にはならないからです。数値は測り直します(3 節)。

### オプションの対応

| `sd.py` | staticlm |
|---|---|
| `--cond z` | `conditioning: raw` |
| `--cond z --tok_static` | `conditioning: show_rows` |
| `--cond res` | `conditioning: residual` |
| `--arch tf/gru/lstm --layers N` | `backbone: transformer/gru/lstm`、`num_hidden_layers: N` |
| `--T 32 --K 32` | `max_position_embeddings: 32` |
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
| `real.pos.weight` | `backbone.position_embedding.weight`(`num_hidden_layers > 0` のときだけ) |
| `real.blocks.{i}.n1.*` / `n2.*` | `backbone.layers.{i}.norm1.*` / `norm2.*` |
| `real.blocks.{i}.att.qkv.*` / `att.o.*` | `backbone.layers.{i}.attn.qkv.*` / `attn.out.*` |
| `real.blocks.{i}.ff.0.*` / `ff.2.*` | `backbone.layers.{i}.mlp.0.*` / `mlp.2.*` |
| `real.norm.*` | `backbone.norm.*` |
| `real.rnn.*` | `backbone.rnn.*` |
| `out.*` | `lm_head.*` |
| `Eu`、`gk`、`Ecz`、`Wo.weight`、`log_s` | この経路では使わないので捨てる |

### 言語モデルの設定

`sd.py --mode direct` の学習の設定は次のように対応します。モデルは同じではありません(上を参照)。

| `sd.py --mode direct` | staticlm(`model_type: static_lm`) |
|---|---|
| `--in_table learned/static/static_small/static_unit/small_only` | `input_embedding: learned/static/static_small/static_unit/small_only` |
| `--layers N` | `text_config.n_layer: N` (`--text_config_overrides n_layer=N`) |
| `--T 512` | `text_config.n_positions: 512` |
| `--bs 64` | `per_device_train_batch_size: 64` |
| `--max_eval_windows 480 --eval_bs 16` | `config/eval/lm.yaml` の `max_eval_samples: 480`、`per_device_eval_batch_size: 16` |

### 二段の言語モデル

`Span` を `--K 4 --T 16 --plan_layers 1`(区間 4 つ)で作り、`--plan`(`joint`、`detach`、`free`、`true`)、`--cond`、`--target` のすべての組み合わせ(実現器 1 層)に加えて、`--plan true --noise 0.3`(目標 2 通り)、`--mode planner`(目標 2 通り)、実現器 0 層、`--lam 0.5 --gamma 0.85` を比べます。22 通りすべてで差は 3.6e-7 以内(多くは 0.0)でした。ノイズのある場合は、同じ `torch.manual_seed` の直後に両方を学習 mode で動かすので、同じノイズを引きます。

| `sd.py --mode span` / `--mode planner` | staticlm(`model_type: span_lm`) |
|---|---|
| `--plan joint/detach/free/true` | `plan: joint/detach/free/oracle` |
| `--mode planner` | `planner_only: true`(`plan: joint` と組み合わせる) |
| `--cond res/z` | `conditioning: residual/raw` |
| `--target co/c` | `target: content_order/content` |
| `--K`、`--gamma`、`--lam`、`--noise` | `span_length`、`gamma`、`plan_loss_weight`、`plan_noise` |
| `--plan_layers`、`--layers` | `planner_layers`、`num_hidden_layers` |
| `--table random` | `static_table_random_seed` |

| `sd.py` の `Span` | `SpanLM` |
|---|---|
| `Ec` | `static_table` |
| `small.weight`、`sum_in.*`、`bos_span` | `planner.small.weight`、`planner.sum_in.*`、`planner.bos` |
| `planner.*`(`Stack`) | `planner.backbone.*` |
| `plan_out.*` | `plan_head.*`(`--target c` では先頭の `D` 行だけ) |
| `tok.weight`、`offs.weight` | `token_embedding.weight`、`offset_embedding.weight` |
| `Wc.weight` | `content_conditioning.sentence_proj.weight` |
| `Wo.weight`、`log_s` | `order_conditioning.proj.weight`、`order_conditioning.log_scale` |
| `real.*`、`out.*` | `backbone.*`、`lm_head.*` |
| `Eu`、`gk` | 持たない。`static_table` と `gamma` から計算する |

出力を変えない違いがあります。`sd.py` は区間ベクトルの両方の半分を常に予測しますが、`SpanLM` は `target: content` では内容の半分だけを予測します(`sd.py` でも順序の半分は読まれず、回帰もされません)。また `SpanLM` は `order_conditioning` を `content_order` のときだけ、`log_scale` を `residual` のときだけ作ります。`sd.py` は使わない `Wo` と `log_s` も持っています。`--plan true_unit`、`--tok_static`、`--arch gru/lstm` は文ベクトルからの復号の実験のもので、`SpanLM` には入れていません。

### flow matching

`flow.py` は `--plan true`(ノイズ 0.3)の `Span` を実現器として、別の `PlanFlow`(自分の計画器と速度の MLP)と一緒に学習します。`plan: flow` の `SpanLM` はその両方を 1 つのモデルに持ちます。`--K 4 --T 16 --plan_layers 1 --layers 1` で、`--code co` と `c` のそれぞれについて `--uncond` あり・なしを作り、`PlanFlow` の標準化をバッチから決めて、次を比べます。学習の loss(ノイズを足した正解の計画での実現器の CE と flow の loss の和。同じ seed の直後に学習 mode で動かすので、計画のノイズ、時刻、道のノイズは同じものを引く)、`fit_to_data` が求める標準化、全区間の計画器の文脈、同じ文脈と seed からの 4 ステップのサンプル 1 回です。4 通りすべてで、どの量も完全に一致しました(差 0.0)。flow のヘッドの MLP は、出力が 1 程度に収まるよう標準偏差 0.3 / sqrt(fan-in) の乱数にし、そのうえで入力層の文脈の列を 30 倍にします。そのままの大きさでは文脈が flow の loss を 1e-3 程度しか動かさず、loss の比較だけでは文脈の配線の誤りを見逃すからです。30 倍にすると、文脈あり・なしの loss の差は 0.17〜0.53 になり、計画器のどの重みも loss を 1e-4 より大きく動かします。

この 4 通りは `prelim_span_parity.npz` に保存しません。幅 1,024 の MLP のために 1 通りあたり約 30 MB 増えるからです。CI での flow のモデルの確認は振る舞いのテストだけなので、`FlowHead` を変えたら `flow.py` に対してこの script を実行してください。

| `flow.py` | staticlm(`plan: flow`) |
|---|---|
| `--code co/c` | `target: content_order/content` |
| `--uncond` | `flow_unconditional: true` |
| `--noise 0.3` | `plan_noise: 0.3` |
| `--plan_layers`、`--layers`、`--K`、`--gamma` | `planner_layers`、`num_hidden_layers`、`span_length`、`gamma` |
| loss の `ce + fl` | `plan_loss_weight: 1.0` |
| `--flow_steps 32` と固定の 8 | `config/eval/lm_generation.yaml` の `flow_steps: [32, 8]` |
| `--prefix 256 --gen_spans 8 --eval_windows 256` | `prefix_length: 256`、`max_new_tokens: 64`、`max_eval_samples: 256` |
| 評価用の `sv_d_L8.pt` と直接型のサンプル `sv_d_L1/L2/L8` | `evaluator_name_or_path`(8 層の `static_lm`)。`sample_t<T>` の行は、直接型のモデルをそれぞれ `model_name_or_path` にして `staticlm-eval` を実行する |

| `flow.py` の `PlanFlow` | `SpanLM` |
|---|---|
| `small.weight`、`sum_in.*`、`bos`、`planner.*` | `planner.small.weight`、`planner.sum_in.*`、`planner.bos`、`planner.backbone.*` |
| `mu`、`sd` | `flow.code_mean`、`flow.code_std` |
| `inp.*`、`blocks.*`、`out.*` | `flow.inp.*`、`flow.blocks.*`、`flow.out.*` |

実現器のキーは上の表と同じ対応です。`flow_unconditional` の `SpanLM` は計画器を持ちませんが、`PlanFlow` は使わない計画器を持っています。`fit_to_data` は、`seed` で引いた学習のブロック 256 個を使います(`streaming` では、先頭から 1,000 ブロックの shuffle buffer を通して引きます)。`flow.py` は自分の生成器で 256 個の窓をランダムに引いていました。

言語モデルの設定での dev の CE と生成の数値(3 節)は、まだ再現していません。

## 2. 同じコーパスから同じトークンのファイル

以前の版の `staticlm-prepare` コマンドが書いた `valid.bin`、`test.bin`、`table.npy` は、試作の `prep_data.py` が書いたファイルと 1 バイト単位で一致していました(MD5 が同じ)。`train.bin` は照合していません。また、3 節のクラスタでの学習も `staticlm-prepare` が書いた `train.bin` は使っていません。job は `train_file` で試作のデータディレクトリ(`sd-prelim/data/`)の `train.bin` を指しており、試作の `train.bin` をそのまま読んで学習しました。

`staticlm-prepare` はなくなり、同梱の WikiText-103 の設定は `add_special_tokens: false` で、`datasets` からコーパスを読みます([training.md](training.md#データ) を参照)。トークンは同じで、wikitext-2 の train の split では、連結したトークンが `staticlm-prepare` の `.bin` と一致しました(2,303,695 トークン)。ただしブロックは、先頭の 1,000 行より後ろで窓とずれます。1,000 行ずつの batch が、それぞれ最後の半端なブロックを捨てるためです。validation の split の 32 トークンのブロック 4,000 個のうち、`valid.bin` の窓と同じなのは先頭の 2,813 個で、残りは捨てたトークンの分だけずれています。512 トークンのブロック 465 個(以前は窓 466 個)では、同じなのは先頭の 175 個です(WikiText-103 と同じ validation の split を持つ wikitext-2 で測定)。

## 3. 同じ設定で同じ dev の CE

`config/train/prelim_repro.yaml` には試作と同じ設定を書いてあります。`prelim_cosine`(warmup 300)、学習率 1e-3、AdamW の betas (0.9, 0.95)、全パラメータに weight decay 0.01、勾配の clip 1.0、32,768 トークン(GPU 1 枚で 32 トークンのブロック 1,024 個)の step を 10,000 回、Transformer 1 層、bf16 の autocast、seed 0 という組み合わせで、dev の値は validation の split の先頭 4,000 ブロックの CE の平均です(`config/eval/default.yaml`)。下の結果は、`datasets` のパイプラインより前に `valid.bin` の先頭 4,000 窓で採点したものです。同じモデルを今のコードで採点し直すと、共通するのは先頭の 2,813 ブロックだけなので(2 節)、値は少し変わります。

Trainer はバッチを試作とは別の乱数列から作るので、bit 単位では一致しません。試作の値から 0.03 nats 以内に入ることを目標にします。

Slurm のクラスタで、このリポジトリを `$R/code` に置き、`datasets` のキャッシュをノードのローカルディスクか scratch に置いた場合のコマンド([training.md](training.md#キャッシュとオフラインのノード) を参照):

```bash
cd $R
export STATICLM_ROOT=$R HF_DATASETS_CACHE=/path/to/scratch/hf_datasets EVAL_CONFIG=config/eval/default.yaml
sbatch --export=ALL,PYTHON=/path/to/python3.12 code/scripts/slurm/setup.sbatch
# setup の job が終わってから:
for c in residual raw; do
  sbatch --export=ALL,CONFIG=config/train/prelim_repro.yaml,NAME=prelim_$c,TRAIN_ARGS=--config_overrides=conditioning=$c \
    code/scripts/slurm/train_eval.sbatch
  sbatch --export=ALL,CONFIG=config/train/default.yaml,NAME=wsd_$c,TRAIN_ARGS=--config_overrides=conditioning=$c \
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

`prelim_repro` の 2 本は、どちらも試作の値から 0.03 nats 以内に入りました。`residual` の 2.3338 は、試作を A100 で回し直した値(2.3338)とも小数 4 桁まで一致しますが、別々の run です。丸める前の平均は 2.33381(staticlm)と 2.33379(試作の回し直し)、区間は [2.3172, 2.3510] と [2.3176, 2.3508] です。greedy 生成の重なりも試作に近く、`residual` でトークン 0.578 / 2 トークン 0.198(試作 0.575 / 0.194)、`raw` で 0.445 / 0.165(0.438 / 0.164)でした。どの値も seed 1 つで測ったものなので、差には seed による揺れも含まれますが、その大きさはこの実験では測っていません。WSD の行は当時の既定の設定(cosine で下げる decay)の値を記録したもので、調整はしていません。今の `default.yaml` は線形で下げるので([training.md](training.md#学習率の-scheduler) を参照)、回し直すと別の scheduler で学習します。
