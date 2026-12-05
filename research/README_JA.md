# 研究用のコード

このディレクトリには、StaticLM を作るときに使った研究用のモデルとツールを置いています。`staticlm` パッケージには含めません。wheel と sdist は `research/` を除いて作り、`import staticlm` もここから何も読み込みません。

- `staticlm_research/`: パッケージ `staticlm_research`。ReScan デコーダ(`ReScanDecoder`、`model_type: rescan`)と二段の言語モデル(`SpanLM`、`model_type: span_lm`)、その backbone と条件づけ、`prelim_cosine` の scheduler(`schedulers.py`)、`ResearchTrainingArguments`(`custom_lr_scheduler`、`decay_all_parameters`、DeepSpeed AutoTP)と `ResearchTrainer`、`ResearchEvalArguments`(`noise_ratios`、`greedy`、`flow_steps`)と研究用のモデルの指標(`evaluation.py`)、入口の `staticlm_research.train` と `staticlm_research.evaluate` が入っています。`import staticlm_research` で `rescan` と `span_lm` が Auto クラスに登録されます。
- `config/`: これらのモデルの config の JSON、学習と評価の YAML、AutoTP の DeepSpeed の設定 `train/ds_config/ds_zero0_tp.json`。
- `tools/check_prelim_parity.py`: 予備実験の試作との照合(下の 1 節)。試作は `main` にはなく、タグ [`archive/prelim-2026-12-04`](https://github.com/iamtatsuki05/staticlm/tree/archive/prelim-2026-12-04/research/prelim) の `research/prelim/` に残してあります。
- `staticlm_research/sweep.py` と `config/sweep/`: 実験の格子とその launcher([sweep](#sweep))。`staticlm_research/export.py`: 終わった run を論文用の表にまとめる。`staticlm_research/analyses.py`: 学習なしで保存済みの run を調べる分析(CPU の時間、保存する表、token ごとの loss)。`staticlm_research/scaling.py`: scaling の論文の格子と学習率の fit。`staticlm_research/position_bodies.py`、`staticlm_research/recurrent_body.py`、`staticlm_research/stratified_table.py`: その ablation の位置の変種と再帰型の body と、対照の入れ替えた表([sweep](#sweep))。
- `staticlm_research/downstream.py` と `tools/check_blimp_by_hand.py`: lm-evaluation-harness による下流タスクの評価([下流タスクの評価](#下流タスクの評価))。
- `tests/`: 以上のテスト。

## 動かし方

`staticlm_research` はインストールしません。`uv sync` の後、リポジトリのルートで `research` を `PYTHONPATH` に入れて動かします。

```bash
PYTHONPATH=research uv run python -m staticlm_research.train research/config/train/default.yaml
PYTHONPATH=research uv run python -m staticlm_research.evaluate research/config/eval/default.yaml
uv run pytest research/tests
```

2 つの入口は、`staticlm train` と `staticlm eval` と同じく設定ファイルとフラグを読み([docs/ja/guides/configuration.md](../docs/ja/guides/configuration.md) を参照)、[設定](#設定) の引数も受け取ります。`static_lm` のモデルも学習・採点できます。GPU 1 枚に 1 プロセスで動かすには次のようにします。

```bash
PYTHONPATH=research torchrun --standalone --nproc_per_node=<GPUs> -m staticlm_research.train \
    research/config/train/distributed.yaml
```

pytest は `research` を path に入れる(`pyproject.toml` の `pythonpath`)ので、`uv run pytest` と `uv run tox` は StaticLM のテストと一緒にこれらのテストも実行します。

## 予備実験の再現

StaticLM は、1 ファイルの試作コード `sd.py` から切り出したものです。試作は `flow.py`、補助のスクリプト、seq2seq の実験 `s2s/` とともに `main` から外し、タグ `archive/prelim-2026-12-04` の `research/prelim/` に残してあります。両者が同じものであることを、3 つの確認で示します。同じ重みなら同じ logits になること、同じコーパスから同じトークンのファイルができること、同じ学習の設定で同じ dev の CE になることです。

### 1. 同じ重みで同じ logits

`research/tools/check_prelim_parity.py` は `sd.py` を import してモデルを作り、重みをすべて乱数にしてから StaticLM の対応するモデルに写し、1 バッチの logits と loss を float32 で比べます。

- デコーダ: `Span`(`--mode span --plan true --target c`)と `ReScanDecoder`。backbone 5 通り(Transformer 0 層・1 層・4 層、GRU 1 層、LSTM 1 層)と条件づけ 3 通りの組み合わせ
- 二段の言語モデル: `Span`(`--mode span` と `--mode planner`)と `SpanLM`、および `flow.py` と `plan: flow` の `SpanLM`(下を参照)

試作はタグからチェックアウトの外のディレクトリに取り出して使います。

```bash
mkdir -p /tmp/prelim
git fetch origin tag archive/prelim-2026-12-04  # only in a clone without tags, such as a shallow one
git archive archive/prelim-2026-12-04 research/prelim | tar -x -C /tmp/prelim
PYTHONPATH=research uv run python research/tools/check_prelim_parity.py --sd_path /tmp/prelim/research/prelim/sd.py \
    --output research/tests/data/prelim_rescan_parity.npz \
    --span_output research/tests/data/prelim_span_parity.npz
```

デコーダの 15 通りはすべて差が 4.8e-7 以内、二段の 22 通りはすべて 3.6e-7 以内、flow の 4 通りはすべて完全に一致しました(許容 1e-5)。`.npz` には入力、重み、`sd.py` の出力を保存してあり、`research/tests/test_prelim_parity.py` が `sd.py` なしで CI の中で同じ比較をします。

言語モデル(`StaticLMForCausalLM`)は、もう `Direct` と照合しません。Transformer が transformers のモデル(既定は GPT-2)になり、初期化、ラベルのずらし方、BOS の位置がないことも transformers に合わせたので、同じ重みでも `Direct` の logits にはならないからです。数値は測り直します(3 節)。

#### オプションの対応

| `sd.py` | StaticLM |
|---|---|
| `--cond z` | `conditioning: raw` |
| `--cond z --tok_static` | `conditioning: show_rows` |
| `--cond res` | `conditioning: residual` |
| `--arch tf/gru/lstm --layers N` | `backbone: transformer/gru/lstm`、`num_hidden_layers: N` |
| `--T 32 --K 32` | `max_position_embeddings: 32` |
| `--width 256` | `hidden_size: 256` |
| `--bs 1024` | `per_device_train_batch_size: 1024` |

#### state dict のキーの対応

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

#### 言語モデルの設定

`sd.py --mode direct` の学習の設定は次のように対応します。モデルは同じではありません(上を参照)。

| `sd.py --mode direct` | StaticLM(`model_type: static_lm`) |
|---|---|
| `--in_table learned/static/static_small/static_unit/small_only` | `input_embedding: learned/static/static_small/static_unit/small_only` |
| `--layers N` | `text_config.n_layer: N` (`--text_config_overrides n_layer=N`) |
| `--T 512` | `text_config.n_positions: 512` |
| `--bs 64` | `per_device_train_batch_size: 64` |
| `--max_eval_windows 480 --eval_bs 16` | `examples/config/eval/lm.yaml` の `max_eval_samples: 480`、`per_device_eval_batch_size: 16` |

既定の `text_config` の GPT-2 の層のパラメータは、試作のブロックと同じです。[docs/ja/conceptual/architecture.md](../docs/ja/conceptual/architecture.md#言語モデル) のパラメータ数は、StaticLM が Transformer を transformers のものにする前より、どれも 256 少なくなっています。BOS の行とベクトルがなくなったためです(`static_small` と `small_only` は、小さな表の幅 64 の BOS の行もなくなります)。

#### 二段の言語モデル

`Span` を `--K 4 --T 16 --plan_layers 1`(区間 4 つ)で作り、`--plan`(`joint`、`detach`、`free`、`true`)、`--cond`、`--target` のすべての組み合わせ(実現器 1 層)に加えて、`--plan true --noise 0.3`(目標 2 通り)、`--mode planner`(目標 2 通り)、実現器 0 層、`--lam 0.5 --gamma 0.85` を比べます。22 通りすべてで差は 3.6e-7 以内(多くは 0.0)でした。ノイズのある場合は、同じ `torch.manual_seed` の直後に両方を学習 mode で動かすので、同じノイズを引きます。

| `sd.py --mode span` / `--mode planner` | StaticLM(`model_type: span_lm`) |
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

#### flow matching

`flow.py` は `--plan true`(ノイズ 0.3)の `Span` を実現器として、別の `PlanFlow`(自分の計画器と速度の MLP)と一緒に学習します。`plan: flow` の `SpanLM` はその両方を 1 つのモデルに持ちます。`--K 4 --T 16 --plan_layers 1 --layers 1` で、`--code co` と `c` のそれぞれについて `--uncond` あり・なしを作り、`PlanFlow` の標準化をバッチから決めて、次を比べます。学習の loss(ノイズを足した正解の計画での実現器の CE と flow の loss の和。同じ seed の直後に学習 mode で動かすので、計画のノイズ、時刻、道のノイズは同じものを引く)、`fit_to_data` が求める標準化、全区間の計画器の文脈、同じ文脈と seed からの 4 ステップのサンプル 1 回です。4 通りすべてで、どの量も完全に一致しました(差 0.0)。flow のヘッドの MLP は、出力が 1 程度に収まるよう標準偏差 0.3 / sqrt(fan-in) の乱数にし、そのうえで入力層の文脈の列を 30 倍にします。そのままの大きさでは文脈が flow の loss を 1e-3 程度しか動かさず、loss の比較だけでは文脈の配線の誤りを見逃すからです。30 倍にすると、文脈あり・なしの loss の差は 0.17〜0.53 になり、計画器のどの重みも loss を 1e-4 より大きく動かします。

この 4 通りは `prelim_span_parity.npz` に保存しません。幅 1,024 の MLP のために 1 通りあたり約 30 MB 増えるからです。CI での flow のモデルの確認は振る舞いのテストだけなので、`FlowHead` を変えたら `flow.py` に対してこの script を実行してください。

| `flow.py` | StaticLM(`plan: flow`) |
|---|---|
| `--code co/c` | `target: content_order/content` |
| `--uncond` | `flow_unconditional: true` |
| `--noise 0.3` | `plan_noise: 0.3` |
| `--plan_layers`、`--layers`、`--K`、`--gamma` | `planner_layers`、`num_hidden_layers`、`span_length`、`gamma` |
| loss の `ce + fl` | `plan_loss_weight: 1.0` |
| `--flow_steps 32` と固定の 8 | `research/config/eval/lm_generation.yaml` の `flow_steps: [32, 8]` |
| `--prefix 256 --gen_spans 8 --eval_windows 256` | `prefix_length: 256`、`max_new_tokens: 64`、`max_eval_samples: 256` |
| 評価用の `sv_d_L8.pt` と直接型のサンプル `sv_d_L1/L2/L8` | `evaluator_name_or_path`(8 層の `static_lm`)。`sample_t<T>` の行は、直接型のモデルをそれぞれ `model_name_or_path` にして `staticlm eval` を実行する |

| `flow.py` の `PlanFlow` | `SpanLM` |
|---|---|
| `small.weight`、`sum_in.*`、`bos`、`planner.*` | `planner.small.weight`、`planner.sum_in.*`、`planner.bos`、`planner.backbone.*` |
| `mu`、`sd` | `flow.code_mean`、`flow.code_std` |
| `inp.*`、`blocks.*`、`out.*` | `flow.inp.*`、`flow.blocks.*`、`flow.out.*` |

実現器のキーは上の表と同じ対応です。`flow_unconditional` の `SpanLM` は計画器を持ちませんが、`PlanFlow` は使わない計画器を持っています。`fit_to_data` は、`seed` で引いた学習のブロック 256 個を使います(`streaming` では、先頭から 1,000 ブロックの shuffle buffer を通して引きます)。`flow.py` は自分の生成器で 256 個の窓をランダムに引いていました。

言語モデルの設定での dev の CE と生成の数値(3 節)は、まだ再現していません。

### 2. 同じコーパスから同じトークンのファイル

以前の版の `staticlm-prepare` コマンドが書いた `valid.bin`、`test.bin`、`table.npy` は、試作の `prep_data.py` が書いたファイルと 1 バイト単位で一致していました(MD5 が同じ)。`train.bin` は照合していません。また、3 節のクラスタでの学習も `staticlm-prepare` が書いた `train.bin` は使っていません。job は `train_file` で試作のデータディレクトリ(`sd-prelim/data/`)の `train.bin` を指しており、試作の `train.bin` をそのまま読んで学習しました。

`staticlm-prepare` はなくなり、同梱の WikiText-103 の設定は `add_special_tokens: false` で、`datasets` からコーパスを読みます([training.md](../docs/ja/guides/training.md#データ) を参照)。トークンは同じで、wikitext-2 の train の split では、連結したトークンが `staticlm-prepare` の `.bin` と一致しました(2,303,695 トークン)。ただしブロックは、先頭の 1,000 行より後ろで窓とずれます。1,000 行ずつの batch が、それぞれ最後の半端なブロックを捨てるためです。validation の split の 32 トークンのブロック 4,000 個のうち、`valid.bin` の窓と同じなのは先頭の 2,813 個で、残りは捨てたトークンの分だけずれています。512 トークンのブロック 465 個(以前は窓 466 個)では、同じなのは先頭の 175 個です(WikiText-103 と同じ validation の split を持つ wikitext-2 で測定)。

### 3. 同じ設定で同じ dev の CE

`research/config/train/prelim_repro.yaml` には試作と同じ設定を書いてあります。`prelim_cosine`(warmup 300)、学習率 1e-3、AdamW の betas (0.9, 0.95)、全パラメータに weight decay 0.01、勾配の clip 1.0、32,768 トークン(GPU 1 枚で 32 トークンのブロック 1,024 個)の step を 10,000 回、Transformer 1 層、bf16 の autocast、seed 0 という組み合わせで、dev の値は validation の split の先頭 4,000 ブロックの CE の平均です(`research/config/eval/default.yaml`)。下の結果は、`datasets` のパイプラインより前に `valid.bin` の先頭 4,000 窓で採点したものです。同じモデルを今のコードで採点し直すと、共通するのは先頭の 2,813 ブロックだけなので(2 節)、値は少し変わります。

Trainer はバッチを試作とは別の乱数列から作るので、bit 単位では一致しません。試作の値から 0.03 nats 以内に入ることを目標にします。

リポジトリのルートで、`datasets` のキャッシュをノードのローカルディスクか scratch に置き([training.md](../docs/ja/guides/training.md#キャッシュとオフラインのノード) を参照)、どの run も GPU 1 枚で動かすコマンド:

```bash
export HF_DATASETS_CACHE=/path/to/scratch/hf_datasets
export PYTHONPATH=research
for c in residual raw; do
  uv run python -m staticlm_research.train research/config/train/prelim_repro.yaml --config_overrides conditioning=$c \
      --output_dir outputs/prelim_$c
  uv run python -m staticlm_research.train research/config/train/default.yaml --config_overrides conditioning=$c \
      --output_dir outputs/wsd_$c
done
for name in prelim_residual prelim_raw wsd_residual wsd_raw; do
  uv run python -m staticlm_research.evaluate research/config/eval/default.yaml \
      --model_name_or_path outputs/$name --output_file outputs/$name/eval.json
done
```

#### 結果

1 run に RTX 3090 を 1 枚使いました(4 run、1 本あたり約 16 分)。この run は、リポジトリを pull request の積み重ねで作り直す前の、最初の版の StaticLM で回しました。dataloader の worker の seed の決め方を変える前の commit です。モデル、データ、学習のコードはここと同じですが、`dataloader_num_workers: 4` では今のコードはバッチの列が変わるため、回し直しても同じ値にはなりません。dev の CE は 32 トークンの窓 4,000 個の平均で、括弧内は窓を単位にした bootstrap の 95% 区間です。

| 設定 | 条件づけ | dev の CE | 試作 | 差 |
|---|---|---|---|---|
| `prelim_repro.yaml` | `residual` | 2.3338 [2.3172, 2.3510] | 2.3332 | +0.0006 |
| `prelim_repro.yaml` | `raw` | 3.0203 [3.0002, 3.0416] | 3.0339 | -0.0136 |
| `default.yaml`(WSD) | `residual` | 2.1868 [2.1710, 2.2033] | | |
| `default.yaml`(WSD) | `raw` | 2.7771 [2.7576, 2.7979] | | |

`prelim_repro` の 2 本は、どちらも試作の値から 0.03 nats 以内に入りました。`residual` の 2.3338 は、試作を A100 で回し直した値(2.3338)とも小数 4 桁まで一致しますが、別々の run です。丸める前の平均は 2.33381(StaticLM)と 2.33379(試作の回し直し)、区間は [2.3172, 2.3510] と [2.3176, 2.3508] です。greedy 生成の重なりも試作に近く、`residual` でトークン 0.578 / 2 トークン 0.198(試作 0.575 / 0.194)、`raw` で 0.445 / 0.165(0.438 / 0.164)でした。どの値も seed 1 つで測ったものなので、差には seed による揺れも含まれますが、その大きさはこの実験では測っていません。WSD の行は当時の既定の設定(cosine で下げる decay)の値を記録したもので、調整はしていません。今の `default.yaml` は線形で下げるので([training.md](../docs/ja/guides/training.md#学習率の-scheduler) を参照)、回し直すと別の scheduler で学習します。

## モデル

ReScan デコーダ(`ReScanDecoder`)は、文ベクトル(文中のトークンの static 埋め込み、つまり model2vec の埋め込みの和)から文を生成します。二段の言語モデル(`SpanLM`)は、続く数トークンの区間ごとにまずベクトルを予測し、そこから区間のトークンを出します。どちらも StaticLM の言語モデルと同じように static 埋め込みの表を読みます([docs/ja/conceptual/architecture.md](../docs/ja/conceptual/architecture.md) を参照)。

### データの形

| 名前 | 形 | 意味 |
|---|---|---|
| `input_ids` | `(B, T)` long | 復元したい文(正解) |
| `labels` | `(B, T)` long | ふつうは `input_ids` と同じ。`-100` は loss で無視する |
| 文ベクトル `z` | `(B, D)` float32 | 既定では `E[input_ids].sum(1)`。`sentence_embedding` で外から渡すこともできる |
| `logits` | `(B, T, V)` | `logits[:, t]` がトークン `t` を予測する(言語モデルではトークン `t + 1`) |

学習のバッチは `{"input_ids": (B, T), "labels": (B, T)}` です。`z` はモデルの中で作るので、データの側は表のことを知らなくてよくなっています。

### forward

```
shifted   = [BOS, x_0, ..., x_{T-2}]                     # BOS は id V。埋め込みの行を 1 つ足してある
hidden_t  = token_embedding(shifted_t)
          + conditioning(z, E[x])_t                      # (B, T, H)。x_{<t} だけを使う
          + offset_embedding_t                           # 位置ごとに学習するベクトル
logits    = lm_head(backbone(hidden))
loss      = cross_entropy(logits.float(), labels)
```

位置 `t` が見るのは `z` と `t` より前のトークンだけです。`research/tests/test_modeling_rescan.py` で、すべての backbone と条件づけについてこれを確かめています。

`generate(sentence_embedding, num_tokens)` は greedy に生成します。1 トークンごとに forward を 1 回まるごと回しますが、ここで使う文の長さ(32 トークン)なら軽い処理です。transformers の `GenerationMixin.generate` は使いません。`forward` は位置 `t` でトークン `t` を採点し、BOS を暗黙に置きます。一方 `GenerationMixin` は最後の位置から次のトークンを読み、prompt を必要とし、速さは KV cache から得ます。このモデルには KV cache がありません。

```python
from transformers import AutoModel, AutoTokenizer

import staticlm_research  # rescan と span_lm を Auto クラスに登録する

tokenizer = AutoTokenizer.from_pretrained('minishlab/potion-base-8M')
model = AutoModel.from_pretrained('outputs/default').eval()  # ReScanDecoder
ids = tokenizer('the cat sat on the mat', add_special_tokens=False, return_tensors='pt').input_ids

z = model.sentence_embedding(ids)  # (1, 256): static な行の和
decoded = model.generate(z, num_tokens=ids.shape[1])  # ベクトルだけから greedy に生成する
print(tokenizer.decode(decoded[0]))
```

### 条件づけ

条件づけのモジュールは、`z` をデコーダにどう渡すかを決めます。`z` と正解の static 埋め込み `E[x]` を受け取り、位置ごとに 1 本のベクトルを返します。

| 名前 | 位置 `t` のベクトル | 役割 |
|---|---|---|
| `raw` | `W_c z` | どの位置にも同じベクトル。基準 |
| `show_rows` | `W_c z + W_r E[x_{t-1}]` | どの行を出したかは見えるが、引き算はデコーダが自分でする。対照 |
| `residual` | `W_c (z - sum_{i<t} E[x_i])` | `z` のうち、出したトークンでまだ説明されていない部分。提案手法 |

`W_c` は `conditioning.sentence_proj`、`W_r` は `conditioning.row_proj` で、どちらも bias なしです。`show_rows` の位置 0 の行はゼロです。

### backbone

| 名前 | モジュール | 補足 |
|---|---|---|
| `transformer` | `TransformerBackbone` | Pre-LayerNorm のブロック(4 head、4 倍の GELU MLP)、学習する位置埋め込み、最後の LayerNorm。`num_hidden_layers: 0` のときは最後の LayerNorm だけで、位置埋め込みも持たない |
| `gru`、`lstm` | `RecurrentBackbone` | 一方向、`num_hidden_layers >= 1`、最後に LayerNorm。cuDNN に bf16 の RNN kernel がないため、bf16 の autocast の中でも float32 で計算する |

activation checkpointing には Transformer の層が 1 つ以上必要で、`gru` と `lstm` の backbone や `num_hidden_layers: 0` ではエラーになります。

#### ブロックを自前で書く理由

Transformer のブロック(`CausalSelfAttention`、`TransformerLayer`)は、`nn.TransformerEncoderLayer` や transformers のモデルを使わず、約 40 行で自前に書いています。パラメータが試作のものと 1 対 1 に対応する(`att.qkv` が `attn.qkv`、`n1` が `norm1` など。[state dict のキーの対応](#state-dict-のキーの対応) を参照)ので、`check_prelim_parity.py` が試作の重みを読み込み、logits を 1e-5 以内で一致させられます。`nn.TransformerEncoderLayer` は射影の分け方と名前が違い、eval mode では fused kernel に切り替わるため、state dict のキーと数値の両方が変わります。attention の計算そのものは PyTorch の `F.scaled_dot_product_attention` を、RNN の backbone は `nn.GRU` / `nn.LSTM` を使っています。StaticLM の言語モデルには保存した試作の基準値がないので、代わりに transformers のモデルを使います。

### 二段の言語モデル

`SpanLM` は予備実験の実験 A(`sd.py --mode span` と `--mode planner`)です。ブロックを `K = span_length` トークン(同梱の設定では 8)ずつの区間に切ります。計画器が区間ごとのベクトルをそれより前の区間から予測し、実現器がそのベクトルを受け取って区間のトークンを出します。

| 名前 | 形 | 意味 |
|---|---|---|
| 内容ベクトル `c_s` | `(B, S, D)` | `sum_k E[x_{s,k}]`。区間の static な行の和 |
| 順序ベクトル `o_s` | `(B, S, D)` | `sum_k gamma^k E[x_{s,k}] / norm(E[x_{s,k}])`。順序も運ぶ |
| 区間ベクトル `z_s` | `(B, S, D)` または `(B, S, 2D)` | `c_s`(`target: content`)または `[c_s; o_s]`(`target: content_order`) |

計画器(`SpanPlanner`)は区間ごとに要約(内容ベクトル、順序ベクトル、重みを逆にした順序ベクトル、トークンの小さな学習する埋め込みの和と末尾 4 トークンの分)を作り、学習する BOS ベクトルの後ろに 1 区間ずらして並べ、区間の上で `TransformerBackbone` を回し、`plan_head` で区間ベクトルの予測にします。区間 `s` が見るのは区間 `0 .. s-1` だけです。

実現器はブロック全体の上の因果 Transformer で、各位置の入力に、その位置の区間の区間ベクトルをデコーダと同じ方法で射影して足します。`content_conditioning` はデコーダの `raw` か `residual` のモジュールを区間の中で使うもので、順序の部分には別の射影があり(`residual` では位置ごとに学習する `exp(log_scale[k])` を掛ける。初期値は `gamma^-k`)、`offset_embedding` が区間の中の位置を表します。

`plan` は、実現器がどの区間ベクトルを受け取り、計画器がどう学習するかを決めます。

| `plan` | 実現器が読むもの | loss |
|---|---|---|
| `joint` | 予測 | CE + `plan_loss_weight` x 回帰。どちらも計画器に届く |
| `detach` | 予測(勾配を止める) | 同じ。ただし計画器に届くのは回帰だけ |
| `free` | 予測(自由な潜在) | CE |
| `oracle` | 正解の区間ベクトル(計画器なし)。学習中は `plan_noise` を足す | CE |
| `flow` | 正解の区間ベクトル。学習中は `plan_noise` を足す | CE + `plan_loss_weight` x flow のヘッドの flow matching の loss |

回帰の loss は、ベクトルの半分ずつで二乗誤差を足し、区間で平均したものです。`planner_only: true` は実現器を持たず、計画器を回帰だけで学習します(`sd.py --mode planner`)。`plan: flow`(実験 B。試作の `flow.py`)では、`FlowHead` が区間ベクトルを予測する代わりにサンプルできるよう学習します。ベクトルは `flow.code_mean` と `flow.code_std` で標準化します。この 2 つは学習の前に `fit_to_data` が学習データのブロック 256 個(`seed` で引く)から決め、重みと一緒に保存します。ガウスノイズから標準化したベクトルへの道 `z_t = (1 - t) noise + t z` を考え、残差つきの MLP(幅 1,024 のブロック 4 つ)が `z_t`、計画器の文脈、`t` の正弦波の特徴から速度 `z - noise` を予測します。`generate(prompt, num_spans, flow_steps)` は次の区間ベクトルを Euler 法でサンプルし、区間を greedy に復号します。`decode_spans` は与えたベクトルを復号します。`flow_unconditional: true` はヘッドに文脈を与えません(計画器なし)。その loss の基準です。

`plan: oracle` と `flow` では、各位置が自分の区間の区間ベクトル(区間の後ろのトークンを含む)を見ます。これは正解を与える実験の意図どおりで、因果性を保つのは予測した計画の場合だけです。`flow` での生成が読むのは、サンプルしたベクトルとそれより前のトークンだけです。

`span_lm` で `plan: joint` か `detach` のとき、学習の `loss`(と、`exp(loss)` で求める log の `perplexity`)には重みつきの回帰の loss が入るので、CE ではありません。`ce` は `staticlm_research.evaluate` で測ってください。`plan: flow` では CE と重みつきの flow matching の loss の和で、評価の `ce` は正解の区間ベクトルを与えたときの CE です。

### registry と Hugging Face との関係

- `staticlm_research.rescan.conditioning.CONDITIONINGS: dict[Conditioning, type[nn.Module]]`
- `staticlm_research.backbones.BACKBONES: dict[Backbone, factory]`

`Conditioning` と `Backbone` は `StrEnum` です。`ReScanConfig`(`model_type = "rescan"`)と `SpanLMConfig`(`"span_lm"`)は `PreTrainedConfig` です。`import staticlm_research` でこれらが `AutoConfig` に、`ReScanDecoder` と `SpanLM` が `AutoModel` と `AutoModelForCausalLM` の両方に登録されます。どちらも static 埋め込みの表を、DeepSpeed AutoTP が保存できる固定したパラメータ `static_table` として持ちます。StaticLM 本体のモデルは表を buffer として持ちます。初期化は、基準にした実験と同じ PyTorch の既定(`reset_parameters`)のままです。

### パッケージの構成

```
research/staticlm_research/
  base.py           モデルの基底クラス(初期化、activation checkpointing の確認)
  backbones.py      自前の Transformer と RNN のブロック
  rescan/           configuration_rescan.py、modeling_rescan.py、conditioning.py
  span_lm/          configuration_span_lm.py、modeling_span_lm.py
  schedulers.py     prelim_cosine
  training_args.py  ResearchTrainingArguments、AutoTP の検査
  trainer.py        ResearchTrainer
  evaluation.py     ResearchEvalArguments と研究用のモデルの指標
  train.py、evaluate.py   入口
```

## 設定

入口は `staticlm train` と `staticlm eval` の引数をすべて受け取り([docs/ja/guides/configuration.md](../docs/ja/guides/configuration.md) を参照)、加えて下の引数を受け取ります。`model_type`(`config_name` がないとき)には `rescan` と `span_lm` も指定できます。モデルが受け付けない config の値(知らない `conditioning`、選んだ `plan` では効かない `span_lm` の option など)は、学習を始める前にエラーになります。`rescan` と `span_lm` では、`mlm: true`、`packing: true`、`text_config_overrides` はエラーです。

`model_type: rescan`(ReScan デコーダ)

| 項目 | 既定値 | 意味 |
|---|---|---|
| `backbone` | `transformer` | `transformer`、`gru`、`lstm` |
| `conditioning` | `residual` | `raw`、`show_rows`、`residual`([条件づけ](#条件づけ) を参照) |
| `hidden_size` | 256 | デコーダの幅 |
| `num_hidden_layers` | 1 | backbone の層数。`transformer` では `0` も使える |
| `num_attention_heads` | 4 | attention の head 数 |
| `max_position_embeddings` | 32 | 文の最大トークン数 |

`model_type: span_lm`(二段の言語モデル。[二段の言語モデル](#二段の言語モデル) を参照)

| 項目 | 既定値 | 意味 |
|---|---|---|
| `hidden_size` | 256 | planner と realizer の幅 |
| `num_hidden_layers` | 1 | realizer の層数。`0` も使える |
| `planner_layers` | 4 | planner の層数。`0` も使える |
| `num_attention_heads` | 4 | attention の head 数 |
| `max_position_embeddings` | 512 | 入力の最大長で、`block_size` の既定値。どちらも `span_length` の倍数にする |
| `span_length` | 8 | span あたりのトークン数。4 以上 |
| `conditioning` | `residual` | `raw` か `residual`。span の中で適用する |
| `plan` | `joint` | `joint`、`detach`、`free`、`oracle`、`flow` |
| `target` | `content_order` | `content` か `content_order` |
| `gamma` | 0.7 | 順序の重みの減衰 |
| `plan_loss_weight` | 1.0 | 回帰損失(`joint`、`detach`)または flow matching の損失(`flow`)の重み |
| `plan_noise` | 0.0 | 学習中に realizer が読む真の span ベクトルに足すノイズの相対的な長さ(`plan=oracle` か `flow`) |
| `planner_only` | `false` | planner だけを回帰損失で学習する(`plan=joint` のみ) |
| `flow_unconditional` | `false` | flow の head に planner の文脈を渡さない。その損失の基準線(`plan=flow` のみ) |

同梱の学習の設定は `research/config/train/` にあります。デコーダは `default.yaml` と `prelim_repro.yaml`、二段の言語モデルは `lm_span.yaml` と `lm_flow.yaml`、複数 GPU は `distributed.yaml`(既定の設定を `global_batch_size: 1024` にしたもの)です。評価の設定は、デコーダが `research/config/eval/default.yaml`、`lm_flow.yaml` の生成が `research/config/eval/lm_generation.yaml` です。

条件を書き出すスクリプト(`staticlm_research.scaling`、`.encoder_grid`、`.block_grid`)が作る学習は、どれも `research/config/grid/base.yaml` から始まります。このファイルには、学習がほかにはライブラリの例の設定や既定値から受け取る値を書いています。`optim`、`adam_epsilon`、`logging_nan_inf_filter` などです。静的な表の版は、手元の表を読む学習を除いて、学習の flag で固定します(`scaling.STATIC_REVISION`)。この code で書き出した条件を流すには、このファイルを含む commit 以降の checkout が要ります。`research/tests/test_grid_arguments.py` は、こうした学習のすべてについて、既定値を当てたあとの引数を記録と比べます。既定値や例の設定が変わると、このテストが失敗します。引数を意図して変えたときは、`WRITE_GRID_ARGUMENTS=1 pytest research/tests/test_grid_arguments.py` で記録を書き直します。

### 学習の引数(`ResearchTrainingArguments`)

| 引数 | 既定値 | 意味 |
|---|---|---|
| `custom_lr_scheduler` | `null` | transformers にないスケジュール(`prelim_cosine`)。`lr_scheduler_type` の代わりに使う。既定以外の `lr_scheduler_type` や空でない `lr_scheduler_kwargs` と併用するとエラー |
| `decay_all_parameters` | `false` | bias と LayerNorm の重みにも weight decay をかける |
| `max_train_hours` | `null` | 学習がこの時間を超えたら、`output_dir` に checkpoint とファイル `incomplete` を残して止まる(モデルは保存しない)。同じ引数とコードで再び起動すると `output_dir` の最新の完全な checkpoint から再開する(`output_dir/run_identity.json` に記録した commit や引数と違う chunk は、`resume_despite_changes` を指定しない限り再開しない)。checkpoint は、ファイルを fsync してファイル `checkpoint_complete` を書いた時点で完全とみなす。kill で書き込みが途中で切れた checkpoint からは再開しない。完全な checkpoint は新しい 2 つを残す。停止と `checkpoint_hours` の保存は記録の step で行い、DDP ではどれか 1 つの process が時間に達したら全 process が止まる。再開した run は、masked language model、`input_mask_rate`、block diffusion、dropout、data loader の worker、`train_sources` の場合も、CPU では中断のない run と同じ重みで終わる(`research/tests/test_resume_randomness.py`)。マスクを引く run で、マスクを step から引くようになる前に書かれた checkpoint は再開を拒否する。終わった run は checkpoint を消す。時間制限のある job 用 |
| `checkpoint_hours` | `null` | `max_train_hours` と一緒に使い、この時間ごとにも checkpoint を保存する。予告なしに kill された job が失うのはこの時間まで |
| `weight_snapshot_fractions` | `null` | run のこれらの割合の step(記録の step に切り下げ)で重みを `output_dir/snapshot-<step>` に保存する。checkpoint の整理では消さない |
| `kept_checkpoint_fractions` | `null` | run のこれらの割合の step(記録の step に切り下げ)で checkpoint を保存し、その複製を `output_dir/kept-checkpoint-<step>` に残す。後の run は新しい `output_dir` で `--resume_from_checkpoint` にこれを指定して再開し、元の run と同じように続く |
| `ddp_bf16_gradients` | `false` | DDP で勾配の all-reduce を bf16 で行う |
| `downstream_eval_suite` | `null` | `staticlm_research.downstream.SUITES` の suite(`training`、`training_wide`)。dev loss の評価の後に採点し、スコアを `eval_<task>_<shots>shot/<metric>`、モデルの長さに合わせて切った文脈の割合を `eval_<task>_<shots>shot/truncated_share`(W&B では `eval/...`)として `eval_downstream_seconds` と一緒に記録する。extra `downstream` が要る |
| `downstream_eval_steps` | `null` | step がこの値の倍数になる評価のときだけ suite を採点する。未指定なら毎回の評価で採点する |
| `downstream_eval_first_step` | `null` | `downstream_eval_steps` の代わりに、この step、その約 1.41 倍ずつの step(そこでは dev loss も評価する)、最後の step で採点する。点は log token の軸で等間隔になり、同じ step から始める run では同じ step に並ぶ |
| `input_lr_multiplier` | `null` | 入力層のパラメータ(`model.input_embedding.*`)を `learning_rate` のこの倍で学習する。専用のパラメータ group に分け、schedule はほかの group と同じ割合で掛ける。対象は twin の表、`static_small` の入力では射影と学習する行も、`tied` では出力行列を兼ねる表なので両方の層。`use_muon` とは併用できず、パラメータ名が変わる FSDP では例外にする。ライブラリの `learning_rate_multipliers: {input: m}` を設定し、parameter group は以前と同じになる。そのため `optim` は `adamw_torch`、`adamw_torch_fused`、`adafactor`、`sgd` のどれかにする。新しい run ではこの引数を直接使える |

`custom_lr_scheduler: prelim_cosine` は予備実験の scheduler で、step `s` の係数は `min(1, (s+1)/warmup) * 0.5 * (1 + cos(pi * s / max_steps))` です。transformers の `cosine` と違い、cosine が warmup の後ではなく step 0 から始まります。`custom_lr_scheduler` は `lr_scheduler_type` の代わりに使うので、`lr_scheduler_type` と `lr_scheduler_kwargs` は指定しないでください。既定以外の `lr_scheduler_type` か、空でない `lr_scheduler_kwargs` を指定するとエラーになります。`prelim_repro.yaml` から transformers の scheduler に戻すときは、`custom_lr_scheduler` の行を消します。flag では `null` に戻せません。`--custom_lr_scheduler None` は文字列 `None` を渡すことになり、エラーになります。

既定の optimizer は Trainer の AdamW で、bias と LayerNorm の重みには weight decay をかけません。一方 `research/config/train/prelim_repro.yaml` は予備実験と同じく、`optim: adamw_torch`、betas (0.9, 0.95)、全パラメータに `weight_decay: 0.01`(`decay_all_parameters: true`)、勾配の clip 1.0 という設定にしてあります。StaticLM の言語モデルの設定(`examples/config/train/lm_baseline.yaml`、`lm_static.yaml`)にも、`--decay_all_parameters true` で試作と同じ decay をかけられます。

DeepSpeed の設定で `tensor_parallel.autotp_size` を 2 以上にすると AutoTP になります([DeepSpeed AutoTP](#deepspeed-autotp) を参照)。

### 評価の引数(`ResearchEvalArguments`)

| 項目 | 既定値 | 意味 |
|---|---|---|
| `noise_ratios` | `[]` | 文ベクトルに、この比の長さのノイズを足したときの CE も測る。デコーダ専用で、言語モデルではエラーになる |
| `greedy` | `false` | greedy に生成し、語の重なりも測る。デコーダ専用で、言語モデルではエラーになる |
| `flow_steps` | `[32, 8]` | `plan: flow` の `span_lm` での flow のサンプラーの Euler のステップ数。重複のない正の値 |

空のリストはファイルにしか書けません(`noise_ratios: []`)。`span_lm` では、`prefix_length`、`max_new_tokens`、`block_size` を `span_length` の倍数にします。

デコーダの指標は次のとおりです。

| 指標 | 意味 |
|---|---|
| `ce` | トークンの cross-entropy の平均(nats) |
| `ce_q0` 〜 `ce_q3` | 位置を 4 等分したときの、先頭から末尾までの各部分の CE |
| `ce_noise0.2`、`ce_noise0.5` | 文ベクトルの長さの 20% / 50% の長さのランダムな方向を足したときの CE |
| `gen_bag_overlap` | 正しい文ベクトルから greedy に生成したとき、正解のトークンを出せた割合(重複も数える) |
| `gen_bigram_overlap` | 同じことを隣り合う 2 トークンの組で測ったもの |

二段のモデル(`span_lm`)の指標は `ce` で、計画器を回帰で学習するもの(`plan: joint` か `detach`、および `planner_only`)には、予備実験の計画の指標も付きます。`cos_c` と `cos_o` は予測と正解の内容ベクトル・順序ベクトルの cos(区間の平均)、`first_tok_acc` は予測した順序ベクトルに長さ 1 の行が最も近いトークンが区間の先頭のトークンと一致する割合です。`planner_only` では `ce` はありません。

`evaluator_name_or_path` を指定すると、`plan: flow` の `span_lm` も続きを生成します(共通の指標は [docs/ja/guides/training.md](../docs/ja/guides/training.md#生成の質) を参照)。ラベルは、`flow<N>` が `flow_steps` の各ステップ数 `N` の Euler 法で区間ベクトルをサンプルし、区間を greedy に復号したもの、`oracle` が正解の区間ベクトルを同じ方法で復号したものです。区間を復号する間、それより前の区間は自分のトークンのベクトルを使います(試作と同じ)。指標が 2 つ増えます。

| 指標 | 意味 |
|---|---|
| `flow<N>/cos_to_gold_code` | サンプルした区間ベクトルと、正解の区間の本当のベクトルの cos |
| `flow<N>/recode_cos_c`、`recode_cos_o` | サンプルしたベクトルと、そこから復号した区間のベクトルの cos(内容と順序の部分) |

試作との違いは次のとおりです。試作のラベル `flow` と `flow8` は、ここでは `flow32` と `flow8` です。`cos_to_gold_code` はブロックごとに区間で平均してから bootstrap します(試作は (窓, 区間) の組を resample していました。平均は同じで、区間の幅が変わります)。`target: content` では `recode_cos_o` を出しません(試作は正解の順序ベクトルから計算した値を出していました)。

## 下流タスクの評価

`staticlm_research.downstream` は、因果言語モデルを lm-evaluation-harness(`lm_eval`)の決まったタスクの組(suite)で採点します。先に extra を入れてください(`uv sync --extra downstream`)。

```bash
PYTHONPATH=research uv run --extra downstream python -m staticlm_research.downstream outputs/<run> \
  --suite p1 --output_file outputs/<run>/downstream.json
```

| suite | タスク |
|---|---|
| `p1` | LAMBADA-OpenAI(acc、perplexity)、SciQ、ARC-Easy、PIQA、HellaSwag(acc、acc_norm)、BLiMP(acc)、WikiText-2(単語 perplexity、bits per byte)。すべて zero-shot |
| `p1_fewshot` | LAMBADA-OpenAI と SciQ の 1-shot、ARC-Easy と PIQA の 1-shot と 5-shot(512 token を超えるプロンプトが 5% を超える K は外す。1-shot の SciQ は全件で 5.000% なので残し、5-shot の LAMBADA(28%)と SciQ(70%)は外した)。`lambada_openai` には test しかないので、LAMBADA の shot は元の LAMBADA の development set から取る(`lambada_openai_devshots`、`staticlm_research/lm_eval_tasks/`) |
| `training` | LAMBADA-OpenAI(500 問)、SciQ と ARC-Easy(各 300 問)の zero-shot。`downstream_eval_suite` 用 |
| `training_wide` | `training` に PIQA と HellaSwag(各先頭 500 問)と WikiText を足した zero-shot。長い run 用 |

出力ファイルには、タスクごとの指標、その標準誤差、かかった秒数、`truncated_share`(harness がモデルの 512 位置に合わせて左から切った文脈の割合)が入ります。lm_eval の `hf` モデルは、そのままでは StaticLM を正しく採点できません。static モデルの BERT tokenizer には BOS も EOS もないので、harness の既定の符号化は文を `[CLS]` ... `[SEP]` で囲み、文脈と続きを間違った token で切ります。また、文だけを採点するときに前へ置く token もありません。`StaticLMHarnessModel` は特殊 token なしで符号化し、学習文書と同じく、どの文脈も `[CLS]` から始めます。`research/tests/test_downstream.py` は、harness を通した値がモデルの logits から直接計算した値と一致することを確かめます。`tools/check_blimp_by_hand.py MODEL` は、学習済みモデルの BLiMP の 1 paradigm で同じ照合をします。

## sweep

`staticlm_research.sweep` は格子のファイルから run を作り、Slurm に投入します。格子のファイルには軸を書きます。軸はラベルから、そのラベルが加える flag への対応です。run は軸の直積で、名前は `<name>_<label>_<label>...` です。軸を増やしても既存の run の名前は変わりません。`rules` は、`when` に合う run に `flags` や `sbatch` の option を足すか、`skip` で除くか、後の `tier` に回します。書式は `sweep.py` の docstring にあり、`config/sweep/p1_p0_throughput.yaml` が例です。

```bash
PYTHONPATH=research python -m staticlm_research.sweep expand research/config/sweep/p1_p0_throughput.yaml
python -m staticlm_research.sweep launch GRID --root RUN_ROOT --job_prefix slm-x --max_jobs 4 \
  --script RUN_ROOT/runner.sbatch --sbatch_args '-p PARTITION --time=1:00:00 ...'
```

`launch` は各 run を 1 行(`name|wandb group|entry|eval block sizes|train config file|flags`)にして `RUN_ROOT/runs/<grid name>/<run>.txt` に書き、環境変数 `W` と `RUNS` を付けて `--script` を job `<job_prefix>-<run>` として投入します。`outputs/<run>/eval.json` がある run と job が queue にある run は飛ばし、残りを tier と格子の順に、prefix の付いた job が `--max_jobs` 個になるまで投入します(`--share N --others PREFIX ...` を付けると、他の worker の queue にある job が N から残した数まで。ただし `--min_jobs` より下げない)。`--max_attempts` 回失敗した run は諦めます。投入のたびに、その時点で run がどこまで進んでいたかを記録します(`outputs/<run>.launches`)。何も進めなかった job、つまり学習を終えず、時間制限で前回より後の step に止まることもなかった job は、落ちた場合も kill された場合も最後の評価で失敗した場合も、失敗として数えます(`outputs/<run>.stalled-<投入回>`)。数は進んだ投入のたびに数え直すので、長い chunk の連なりは `--max_attempts` 回続けて失敗したときだけ諦めます。待機中に手で cancel した job も何も進めていないので、数えたくなければその印(`outputs/<run>.stalled-<n>`、n は `outputs/<run>.launches` の行数)を消してください。後の tier の run は、それより下の tier に投入を待つ run がないときだけ投入します。下の tier が使わない枠だけを使います。いつ実行しても安全で、各 job の終わりに実行すれば queue が埋まり続けます。 `max_train_hours` で前回より後の step に止まった run は再投入し、checkpoint から再開します。runner がそうした停止(exit 75)を報告するのは、学習がその step を書いて自分で終わったときだけです。Trainer は重み、optimizer、schedule、乱数の状態、データの位置を戻すので、CPU では再開した run が中断のない run と同じ重みで終わります(`research/tests/test_time_limit.py`。学習中に乱数を引く run は `research/tests/test_resume_randomness.py`)。GPU では `torch.compile` と bf16 の kernel がビット単位で決定的ではないため、近い重みで終わります。

`python -m staticlm_research.export RUN_ROOT PAPER_DIR --name p1_grid [--runs 'p1_*']` は `PAPER_DIR/data/p1_grid.csv` を書きます。終わった run(`outputs/<run>/eval.json` がある)ごとに 1 行で、読んだデータの経路(`token_blocks` か `text`)、形と recipe を決める flag、保存した重みから数えた部分ごとのパラメータ数(`params_input`、`params_position`、`params_body`、`params_output`、`params_trainable`、`params_frozen`)、学習した token 数、学習時間、各 job の最初の記録区間(torch.compile の warm-up)を除いた tokens/s、GPU メモリの最大値、GPU、dev CE とその区間、すべての下流タスクの値(`outputs/<run>/downstream*.json`)、W&B の run id、Slurm の job と commit が入ります。`max_train_hours` で複数の job に分かれた run は、時間と速度をすべての job について数えます。重みを残さない run は、パラメータ数を `outputs/<run>/params_by_part.json` から読みます。

`python -m staticlm_research.analyses {latency,profile,table,tokens} RUN_DIR --validation_file DEV.parquet`(`tokens` は `--train_blocks data/token_blocks/fineweb_000` も)は `RUN_DIR/analysis_<name>.json` を書き、export はそれを列 `<name>/<metric>` として行に加えます(scaling の論文の査読実験 E8 と E9)。`latency`: ONNX Runtime の decode step の token あたりと dev テキストの byte あたりの時間。fp32、出力層だけ int8、全線形層 int8 の 3 つを 1 thread と 4 thread で、以前の CPU job と同じ測り方(512 token のテキスト 1 本を空の cache から 1 token ずつ入れ、warm-up 1 回と計測 3 回、文脈長の 3 区間)で測ります。`profile`: 演算子の種類ごとと出力層の kernel 時間の割合。`table`: 固定の表を fp16 か int8 で保存したときのファイルサイズと dev CE の変化。`tokens`: dev の予測対象に占める `[UNK]` の割合とそれを除いた CE、token の頻度順位(1-10、11-100、101-1,000、1,001-10,000、残り)ごとの CE、入力ベクトルのノルムのうち静的な行から来る割合。run に当てはまらない分析(静的な表のない model の `table`)は値を書きません。CPU の job で走らせます。定義は module の docstring にあります。

`staticlm_research.scaling` は、scaling の論文(P1)の設計から格子を書き出します。8 段の body(head の次元 64、d_model / n_layer = 64)。既定は lfm2 の body(LFM2 の短い畳み込みと full attention を畳み込みから交互に並べ、FFN の幅は同じサイズの Llama の body とパラメータ数が揃うように決める。サイズごとの config は `config/model/lfm2/` にあり、`python -m staticlm_research.scaling configs research/config/model/lfm2` で書き出す)、`--body llama` で Llama の body(`config/model/lm_llama.json` に `text_config_overrides`、FFN round(8d/3))、`--body rwkv7` で RWKV-7 の body(round 2 の config `config/model/arch2/lm_rwkv7_<size>.json`。RWKV-7 の time mix と channel mix で、channel mix の幅は Llama の body とパラメータ数が揃うように決める。run は flash-linear-attention の kernel で学習する。`text_config_overrides` の `rwkv7_kernel=fla` は recipe の tag に入るので、round 2 の family `rwkv7` の run 名とは重ならない。FLOPs は recurrence を step の形で数え、head と token ごとに head_dim^2 の積を 4 つとする。512 トークンを超えると、どのサイズも両 family も 1 回に 32 系列ずつ流して 4 回累積する。`processes` 枚の GPU では GPU ごとに 32 系列、累積は 128 / (32 x processes) 回。A100 80GB で S7 のピークが 32 系列で 50.6 GiB、64 系列でメモリ不足になったため。下流タスクを最初に評価する step は RWKV-7 自身の A100 での計測から決める(`scaling.A100_SPEED`)。128 x 2,048 の 1 step の秒数は S0、S2、S4、S5、S7 で、`training_wide` の 1 点の秒数は S0、S2、S4、S7 で測り、その間のサイズは両隣を通る幅のべき乗則で補う。準備は 80 秒とする。512 トークンの run でもこの計測で最初の step を決める)。`table [--body]` はどの段のパラメータ数も出す。7 段のデータ量(FineWeb の 1/8 から 8 ファイル。学習データの先頭の block を使うので、小さいデータ量は大きいデータ量の先頭部分になる。`staticlm tokenize` が書く token block の directory、run root の `data/token_blocks/fineweb_<file>` から読む。学習には 000-006 と 008 をこの順に使い、各 run はそのデータ量が届くものだけを指定する。007 の先頭の block が dev set)、S4 から S7 は micro-batch 64 を 2 回累積、batch 128 x 512、最後の 30% の step で 0 まで線形に下げる warmup_stable_decay、warmup min(N_trainable token、データ量の 20%)、`max_train_hours 3.25`、dev CE を 1 run に 20 回、`training` の下流タスクをおよそ 4 回、です。`table` はパラメータ数と FLOP 数の表、`grid lr_sweep` は学習率の sweep(サイズと family ごとに `--lr_centre` x (N_trainable / 12.85M)^`--lr_exponent` の周りの 5 点。既定は 3e-3 と -0.36 で、どちらも recipe の tag に入る)を出します。最良の学習率が端に来たサイズには、`--extend <family>:<size>:<high|low>` でその側に sqrt(2) 倍の点を 1 段ずつ足せます(ほかの run の名前は変わりません)。どの格子の名前にも recipe(body、model config、schedule と、最初の sweep から変えたときの batch、beta、weight decay、clipping、StaticLM の入力)の tag が入るので、recipe を変えると終わった run を使い回しません。model config は run root の中のパスにします。`fit TABLE.csv` はその sweep の export(1 つの recipe のもの。recipe の列がない行と、recipe の tag、サイズごとの model config、schedule、optimizer の設定、batch、データ量、データの経路が混ざった行は拒否する)から、サイズごとの最良の学習率を log 学習率の放物線の最小点で求め、family ごとに log LR* を log N_trainable に直線で fit します。`grid column --budget B --lr_fit FIT.json` は fit した学習率で 1 つのデータ量の格子を出します。recipe の tag のない fit(手で書いたもの)は recipe と照合しません。body と schedule はどちらの引数でも変えられます。`--model_config`(run root からの相対パス)と `--size_overrides`(`{d}`、`{layers}`、`{heads}`、`{ffn}`)、`--schedule cosine:<下限>` または `wsd:<decay の割合>` です(既定は Llama の body と `wsd:0.3`)。`--warmup`(既定 `tokens`、上の規則)を与えると、どの run の warmup も optimizer の step 数で決めます。`tokens:K`(K は正の整数。`tokens` は K = 1)では、どの family も min(K x StaticLM の学習パラメータ数のトークン, run のトークンの 20%) とし、上限は規則のままです。与えたときだけ recipe の tag に入るので、fit した学習率の格子は同じ warmup で行った sweep の fit だけを受け付けます。run と同じ長さ以上の warmup は受け付けません。`wsd:<share>` では、step 数で与えた warmup と `tokens:K` の warmup が decay に食い込む場合(warmup + round(share x step 数) が run の step 数を超える場合)も受け付けません。`--static_input_lr m`(既定 1、flag なし)は family `static` の run だけに `--input_lr_multiplier m` を加え、twin には加えません。`static` の入力では固定した行がパラメータではないので、倍率がかかるのは射影だけです。1 以外のときだけ tag に入ります。既定以外の入力を受け付けない格子(後述)はこれも受け付けず、`static` を含まない格子、`static` に `--input_lr_multipliers` の軸も与える格子、`static` と比べる `init-*`、`transplant-*`、`foreign-*` の family を含む格子も受け付けません。`--static_input`(既定 `static_small`。ほかに `static`、`static_norm`)は recipe の引数なのでどの格子でも使え、StaticLM(family `static`)の入力をそれに替えます。`static` では、固定した 256 次元の行と射影だけを使い、学習する 64 次元の行を持ちません。run の family 名は `static` のままで、recipe の tag が変わります。warmup と sweep の中心は、twin も含めどの family もこの StaticLM の学習パラメータ数から読みます。fit した学習率の格子は、その入力で行った sweep の fit(同じ tag を持つもの)だけを受け付けます(Llama の body で S0 は 4,235,608、S7 は 107,858,264。2,048 トークンでの warmup は S0 で 16 step、S7 で 411 step。既定の入力では 23 と 418)。既定以外の入力を取れるのは `lr_sweep`、`column`、`flagship`、`canary`、`rates` だけです。`ablation`、`objective`、`arch2`、`arch3` と `block_grid` の P3 の格子は拒否します。これらは `static_small` から 1 か所だけ変えた family と StaticLM を比べるので、`static` だけを差し替えると比較が崩れるためです(ablation では `static` が `static-norm` と同じ run になります)。`table --static_input --table` はその StaticLM を数えます。`--table`(既定 `8m`。ほかに `2m`、`32m-cut`、`32m`)も recipe の引数で、StaticLM の固定した表を、commit を固定して替えます(`scaling.TABLES`)。potion-base-2M(8M と同じ語彙で幅 64)、potion-base-32M の先頭 29,528 行(potion-base-8M の token と id ごとに同じ)を potion-base-8M の tokenizer(`--tokenizer_name_or_path`)とデータで読むもの、potion-base-32M 全体(63,091 token、自身の tokenizer)です。最後のものは `data/token_blocks_potion32m/fineweb_<file>` を読み、一覧は `config/grid/token_blocks_potion32m.json` です(今は 000〜002。これで足りないデータ量は格子が拒否します)。そこでのデータ量はその tokenizer の token 数で、同じ数の potion-base-8M の token より約 4% 多い文章を読みます。学習中の検証データは 007 の同じ先頭 3,000 文書で、2,048 token の系列で 966 本です(potion-base-8M では 1,008 本)。表の幅は変換のパラメータ数に、語彙は出力層のパラメータ数に入る(その表の上のどの family でも)ので、学習率と warmup もそれに従い、tag にも表が入ります。既定以外の入力を拒否する格子は、既定以外の表も拒否します。potion-base-8M から作った表を自分で読む層の family(`normperm`、`_2m` の出力)も、ほかの表を拒否します。`grid rates --budget B --rates S0=<学習率> S4=<学習率> ... [--lr_multipliers ...]` は、fit の代わりに与えた学習率で各サイズを学習します(ほかの表の最初の確認では potion-base-8M の最良の学習率を使う)。名前には学習率の hash が入ります。token あたりの損失は同じ tokenizer どうしでしか比べられません。tokenizer をまたぐときは、`python -m staticlm_research.characters` で学習後の評価が採点する token の文字数を数え(評価の block がライブラリのものと一致することも確かめる)、`staticlm_research.export --characters COUNTS...` で、その tokenizer の run に `bits_per_character` = CE x (block の長さ - 1) x block 数 / (ln 2 x 採点した文字数) の列と `vocab_sha256` の列を足します。使う数えは、その run の tokenizer で、評価したのと同じファイルと block について作ったもの 1 つだけで、ない場合や複数ある場合は止まります。書き出す flag には `tokenizer_name_or_path` も入り、`32m-cut` と `32m` を見分けられます。どの格子でも最大のサイズは tier 1 です。

**Family。** 格子の run は family で名前が付きます。`scaling.py` の `FAMILIES` が各 family を、入力層と出力層(`INPUTS`、`OUTPUTS`: `config_overrides`、幅 `d` での学習するパラメータ数、専用の表があればその表)、recipe と違う場合の body と model config、どの family の fit した学習率の法則を自分の学習パラメータ数で読むか、で定めます。`static` と `twin` は StaticLM と入力を学習する twin で、どの格子でも既定です。run の名前と flag は family を入れる前の格子と同じです。査読 round 1 の対照(論文の `review/round1/experiments.md`)は次のとおりです。`trained`(E1、`static_small_trained`: StaticLM の入力で static な行を表から始めて学習する。twin の法則)、`factored`(E2a、`small_only_norm`: 学習する 64 次元の行と射影のあとに gain 0.02 から始める LayerNorm。StaticLM の法則。学習するパラメータは StaticLM より 254 d 少なく、S2 で 0.51%、S7 で 0.18%。`FAMILIES['factored'].note` と export の `family_note` 列にも書く)、`tied`(E2b、`learned` の入力と `tied` の出力。専用の sweep: `grid lr_sweep --families tied`)、`normperm`(E3: StaticLM が `data/static_tables/potion-base-8M-normperm20-s0` を読む。potion の行を、行の長さで token 数の等しい 20 層に分け、層の中だけで seed 0 で入れ替えた表。`python -m staticlm_research.stratified_table` が書く。StaticLM の法則)。ablation(E7、`grid ablation --lr_fit FIT.json`: S2、0.706B、seed 0-2)は、入力の `static-init`、`small-only`、`static-frozen`、`static-unit`、`static-norm`、`factored`、出力の `out-small64`、`out-init2m`、`out-small2m`、`out-unit2m`(potion-base-2M の行)、位置の `lfm2-nope`、`lfm2-sinus`(RoPE を外した lfm2 の body と、代わりに固定の sinusoid を入力に足したもの。`staticlm_research.position_bodies`、サイズごとの config は `config/model/lfm2/`)、`llama`、`llama-nope`、それに再帰型の body の `lstm`(`staticlm_research.recurrent_body`: pre-norm の残差 LSTM 層を、Llama の body のパラメータ数に最も近くなる層数だけ重ねる。S2 で 6 層。`config/model/lm_lstm6.json` に `text_config_overrides`。StaticLM の法則を自分の学習パラメータ数で読む)です。`gpt2_nopos` と `gpt2_sinusoidal`(`config/model/lm_gpt2_nopos.json`、`lm_gpt2_sinusoidal.json`)は GPT-2 での予備実験の body で、格子の family ではありません。`tools/recurrent_step_onnx.py` は再帰型の body のモデルの decode 1 step を書き出し、検査し、時間を測ります。`grid column` は `--families`、`--sizes` と確認用の軸を取ります。軸は指定したときだけ run の名前に入ります。`--lr_multipliers`(`lr`: fit した学習率の x0.5 から x2 倍。E1、E2b、E4b)、`--input_lr_multipliers`(`inlr`: `input_lr_multiplier`。E4c)、`--data_seeds`(`data`: `data_seed`。初期化の `seed` とは別の batch の順序。E5)です。`grid canary --families ...` は各 family の S2・0.706B の run の最初の 300 step(`--steps`)を、schedule をその長さに縮めて sweep の中心の学習率で出します。export の `family` と `family_note`(run の名前から)、`config_overrides`、`config_name`、`static_model_name_or_path`、`output_static_model_name_or_path`、`input_lr_multiplier`、`data_seed` の列で family を区別できます。`--static_model_name_or_path` を指定する run には、そのとき potion の表を自分で足さない runner が要ります。

**StaticLM の始め方。** 論文 1 の追加実験の family は、`static` の入力の StaticLM の始め方だけを変えます。flag と学習率は StaticLM のものです(`rate_at='static'`: StaticLM の法則を、自分ではなく StaticLM の学習パラメータ数で読む)。`init-table`(`static_init`: static な表を学習する表に写す。射影と body は同じ seed の StaticLM と同じ初期値。学習パラメータは 29,528 x 256 増える)と、その対照の `init-random`(同じ形で、表だけを、行の長さの中央値が 1 の正規分布の行から始める。`--static_table_random_seed 0` の専用の生成器で引くので、違いは表の初期値だけ)。`transplant-frozen` と `transplant-trained` は、入力の射影と body の 1 層目を保存済みの run から取り(`grid column --donor DIR --sizes S`、run root からの相対パスで、大きさは 1 つ、family は donor から始めるものだけ。donor の hash が格子の名前に `_from<16 進 6 桁>` として入る。研究用学習の `--transplant_from DIR`、`staticlm_research/transplant.py`。tensor の形、入力の種類、kernel 以外の body の config、static な表のどれかが違う donor は拒否する)、残りの層は初期化から学習します。`foreign-frozen` と `foreign-trained` は、入力の違う donor(同じ token で学習した、入力の表も学習する比較モデル)から body の 1 層目だけを取ります(`--transplant_layer_only true`)。射影は初期化から学習し、static な行を、その層が学習したときの入力の空間へ写すことになります。donor は body の config と tensor が一致していればよく、入力と表は読みません。`--freeze_transplant true` は取った層を optimizer に入れません。export の `params_trainable` は保存した重みから数えるので、そのときも取った層を含みます。これらの family を含む格子には `--static_input static` が要ります。`--table` には StaticLM と同じく従います(学習する表は選んだ表を、切り詰めるならその切り詰めた表を写し、`transplant-*` の donor も同じ表を読むものに限る)。ablation ではありません。

## FLA の計算方式で学習する RWKV-7

`staticlm_research/mixer_body.py` の `rwkv7` mixer は、ブロック全体の漸化式を `dplr_chunked`(素の PyTorch、float32)で計算します。コンパイル済みの kernel は要りませんが、2,048 トークンでは学習 1 step が Llama 型の数倍かかります。body の `text_config` に `rwkv7_kernel: fla` を書くと(または `--text_config_overrides rwkv7_kernel=fla`)、CUDA 上では flash-linear-attention の chunk 形式の Triton kernel `chunk_rwkv7` で計算します。autocast 下では入力を bf16、decay を float32 で渡し、chunk は FLA の既定の 16 にしました。FLA 自身の RWKV-7 層が使う 64 の chunk は、A100 で 5.8 倍遅かったためです。extra `fla`(`fla-core>=0.6.0,<0.7`)で入ります。入っていないと、CUDA での forward が入れるべき package を示す `ImportError` を出します。設定は `config.json` に保存されるので、どちらで学習したかが学習 1 回ごとに残ります。CUDA 以外と、decode の 1 step、ONNX への書き出しでは素の形を使い、同じ漸化式を計算します。`fla` で学習したモデルも、FLA のない CPU で読み込み、評価し、書き出せます。既定は `dplr_chunked` のままなので、既存の config と学習は変わりません。A100 80GB 1 枚で、S2 の 128 x 2,048 トークンの学習 1 step(コンパイルあり)は `fla` で 385.6 ms、Llama 型の body は 232.6 ms でした(`dplr_chunked` では 1,688 ms)。テストは 10 と 133 位置で 2 種類あります。1 つは float32 での漸化式だけの比較で、相対誤差 2e-3 未満を求めます。符号や chunk の境目の誤りはこのテストで見つかります。もう 1 つは、3 層の body の logits と勾配を bf16 autocast 下で比べるテストで、eager と torch.compile の両方で行います。許容範囲は、素の計算方式の入力を bf16 に丸めたときに生じる変化を基準にし、FLA の差が logits と勾配の中央値でその 2 倍未満であることを求めます。CUDA と FLA が必要で、ほかの環境では skip します。`tools/train_step_time.py` は `--batch`、`--block`、`--no_compile` で学習 1 step 全体を計測します。

## RWKV-8 の DeepEmbed と ROSA

RWKV-8 の 2 つの仕組みを、RWKV-7 の body の選択肢として加えました。既定では使いません(`p1-arch-exploration-5.md` の試し実験)。**DeepEmbed**(body の `text_config` の `deep_embed`、`staticlm_research/mixer_body.py`)は、各層の channel mix の出力に `1 + e_t` を掛けます。`deep_embed=learned` は公開された形で、token と層ごとに学習する行を持ちます(行数は `deep_embed_vocab`)。このとき body は token の id を必要とするので、入力には `static_ids` を使います。`static_ids` は id を bf16 で正確に表せる 2 列にして入力の横に付け、body は幅の違う入力を受け付けません。`deep_embed=static` は固定した表を入力とする形のままで、`e_t = x0_t A` とします。`x0` は body への入力(固定した行を StaticLM の変換に通したもの)で、層ごとに `H x H` の行列を 1 つ学習します。どちらも `e = 0`、つまり DeepEmbed のない body から始まります。**ROSA**(`staticlm_research/rwkv8.py`)は、各位置で suffix automaton が予測する token(今の末尾と最も長く一致する、いちばん新しい過去の箇所の次の token。なければ 0)のベクトルを入力に足します。`static_rosa` はその token の固定した行を学習する `D x H` の変換に通し、`static_rosa_learned` は token ごとに学習する行を使います(公開された `Emb(ROSA(x))`)。学習では ROSA を tensor の形(`rosa`、1 行あたり O(T^2))で計算し、テストで公開された automaton(`rosa_reference`、decode の 1 step が使う形)と一致することを確かめています。ROSA の入力は 1 token だけの step を受け付けないので、系列全体での学習と評価はできますが、書き出した decode step はありません。potion-base-8M で 256 x 4 のとき、増える学習パラメータは DeepEmbed の static が 262,144、learned が 30,236,672、ROSA の static が 65,536、learned が 7,559,168 です。

## ブロック生成(P3)

1 回のネットワーク呼び出しで複数のトークンを出す論文のコードです。`staticlm_research/block_diffusion.py` は `StaticLMForCausalLM` を block diffusion(BD3-LM)の denoiser として学習します。研究用学習で `--block_diffusion_size L` を渡すと次トークン予測の代わりになり、`--block_diffusion_rates LOW HIGH` で mask 率の範囲を決めます(既定は L = 4 と 16 で BD3-LM の値、それ以外は 0 1)。dev の loss は nats per token の bound になり、モデルの config に L と mask トークンが記録されます。`--init_from DIR` は保存済みモデルの重みから学習を始めます。`block_sampler.py` は float64 の厳密な sampler、commit の規則、block の decoder を、PyTorch と `export_onnx_model(..., scores='chosen')` の ONNX グラフの両方で持ちます。`block_grid.py` は P1 の recipe で pilot と grid を書き(`grid --help`、`list`)、`gen_eval.py` は prompt の切り出し、sampling、生成の採点を、`block_likelihood.py` は test bound と lm-evaluation-harness 用のモデルを、`tools/p3_cpu_bench.py` は実際のグラフでの呼び出しと生成の時間計測を行います。

`gen_eval score --postprocess module:function` を指定すると、外部の判定モデルと MAUVE が読む文を、関数 `f(prompt, continuation) -> str` に通します。関数は自分で書いたものでも、ライブラリに入っている `staticlm.truecasing:restore_case` でも構いません。関数の読み込み方は `staticlm serve --postprocess` と同じです。生成の guide にある、規則で文頭を大文字にする関数を使うと、人が書いた参照文の判定モデル(GPT-2 Large)での点が、関数なしより悪くなりました。検証用データの参照文 100 件(prompt 64 token、続き 256 token、CPU で 1 回)で、続きの判定モデル 1 token あたりの平均 NLL は、関数なしの小文字の文で 3.2375、prompt は小文字のまま続きだけ処理すると 3.2903(+0.053、95% 区間 +0.040 〜 +0.065)、両方処理すると 3.2804(+0.043、+0.031 〜 +0.055)でした。続きの 1 文字あたりでは +0.0114 と +0.0090 nats です。このため、論文の数値は、効果のある関数が測定で示されるまで関数なしで計算します。ライブラリの統計的な大文字復元 `staticlm.truecasing:restore_case` も同じように指定できますが、この判定モデルでは測っていません。数値は、`gen_eval.texts` と `judge_nll` の順伝播を呼ぶ使い捨ての script で測ったもので、script は repository に置いていません。関数を指定すると、判定モデルは `f('', prompt)` の後に `f(prompt, continuation)` を読みます(上の 2 つのうち平均が低い方です。両者の差 0.010 そのものは検定していません)。MAUVE は処理した続きを読み、サンプルと参照文は同じように処理します。同じ系列のモデルでの損失、エントロピー、seq-rep-4、distinct-n は token id で計算するので変わりません。出力には `"postprocess": {"function": "module:function", "judge_prompt": "postprocess('', prompt)"}` を記録します。option を指定しなければこの key はなく、出力は以前と byte 単位で同じです。server は client が送った prompt をそのまま関数に渡しますが、ここでの `prompt` は decode した小文字の prompt です。prompt は token の block から切り出すので、大文字を含む元の文がないためです。関数ありの値は、関数なしの値とも、別の関数での値とも比べられません。

## DeepSpeed AutoTP

学習の入口は DeepSpeed AutoTP(Tensor Parallel)も動かせます。各層の重みを、同じ batch を読む GPU のグループに分けます。確かめたのは `model_type: rescan` だけで、ほかのモデルではエラーです。DDP と ZeRO([docs/ja/guides/distributed.md](../docs/ja/guides/distributed.md) を参照)はモデルを問いません。AutoTP では、同じ Tensor Parallel のグループの rank が同じ batch を読み、Trainer は全プロセスで 1 つのグループを作るので、`global_batch_size` を割るデータ並列のプロセス数は 1 です(`autotp_size` は `WORLD_SIZE` と同じにしてください)。

| | 分けるもの | 使う場面 |
|---|---|---|
| DDP | batch。各 GPU がモデル全体と optimizer の状態を持つ | モデルが GPU 1 枚に載るとき。まずはこれ |
| DeepSpeed ZeRO-1 / 2 | batch に加えて、optimizer の状態(1)と勾配(2) | optimizer の状態が載らないとき |
| DeepSpeed AutoTP | 各層の重み。グループ内の GPU は同じ batch を読む | GPU あたりの batch を小さくしても 1 step が遅く、モデルが分割できる幅を持つとき |

デコーダでは、測ったどの比較でも、層を分けるより batch を分けるほうが速くなりました([実測](#実測) を参照)。ただし、実行エンジンと精度の設定がそろっている比較は、DeepSpeed 上の GPU 2 枚の 1 組だけです。ZeRO-1 が 0.0297 s/step、語彙方向の分割ありの AutoTP が 0.0400 s/step でした。それ以外の AutoTP の比較の相手は Trainer の DDP なので、DeepSpeed と Trainer の違いも混ざっています。測った中で最も速かったのは、DDP に `torch_compile` を組み合わせた構成です(GPU 4 枚で GPU 1 枚の 3.0 倍)。AutoTP が効くのは語彙方向の分割をしたときだけです。1 step の大部分を出力層が占めるためです。AutoTP を選ぶのは、モデルが GPU 1 枚に載らなくなったときです。

```bash
PYTHONPATH=research torchrun --standalone --nproc_per_node=2 -m staticlm_research.train \
    research/config/train/distributed.yaml --deepspeed research/config/train/ds_config/ds_zero0_tp.json
```

`research/config/train/ds_config/ds_zero0_tp.json` は、`partition_config` で各 Transformer ブロックを `tensor_parallel.autotp_size` 枚の GPU に分けます。

| パラメータ | 分け方 | 効果 |
|---|---|---|
| `backbone.layers.*.attn.qkv.weight` | column、`shape: [3, -1]` | 各 rank が、まとまった head の q、k、v の行を受け持つ |
| `backbone.layers.*.attn.out.weight` | row | 各 rank の部分出力をグループで足し合わせる |
| `backbone.layers.*.mlp.0.weight` | column | 各 rank が 4H の中間ユニットの一部を受け持つ |
| `backbone.layers.*.mlp.2.weight` | row | 各 rank の部分出力をグループで足し合わせる |

`vocab_parallel_lm_head: true` は出力層を語彙の方向に分け、loss は語彙の断片から計算します(DeepSpeed の分散 cross-entropy)。logits の全体は集めません。`vocab_parallel_embedding: true` は入力のトークン埋め込みを同じように分けます。この 2 つを指定しなければ、出力層と埋め込みは各 rank が全体を持ちます。それ以外(conditioning、位置埋め込み、LayerNorm)も全体を持ちます。

このために、デコーダを AutoTP の規則に合わせています。出力層は `lm_head` という名前の `nn.Linear` で、loss はモデルの `loss_function` hook を通して計算し、AutoTP がそれを語彙並列の loss に置き換えます。attention の head 数は qkv の出力から決めます(AutoTP では各 rank の qkv が自分の head の分しか出力しないため)。静的テーブルは、buffer から固定したパラメータに変えました。AutoTP の保存(DeepSpeed 0.20.2 の `_replace_module_consolidated_state_dict`)はパラメータしか集めないので、buffer のままだと保存したモデルからテーブルが抜けるためです。どれも state dict のキーと計算結果を変えません。以前の版で保存したモデルはこれまでどおり読み込めて、`research/tools/check_prelim_parity.py` も予備実験のコードと 1e-5 以内で一致します。

### 制約

- AutoTP は各 rank にまとまった attention の head を渡すので、`num_attention_heads` が `autotp_size` で割り切れる必要があります(割り切れないとエラー)。4 head なら 4 分割までです。
- AutoTP には Transformer の層が必要です。`gru` と `lstm` の backbone と `num_hidden_layers: 0` はエラーです。
- AutoTP には `zero_optimization.stage3_gather_16bit_weights_on_model_save: true` が必要です。これがないと Trainer はモデルの重みを保存しません(指定しないとエラー)。`output_dir` の直下に保存されたモデルは分割されておらず、GPU 1 枚で読み込めます。
- Trainer の AutoTP は全プロセスで 1 つの Tensor Parallel のグループを作り、全プロセスに同じ batch を渡します。そのため、ここでは AutoTP とデータ並列を組み合わせられません。`autotp_size` はプロセス数と同じにする必要があります(違うとエラー。`research/config/train/ds_config/ds_zero0_tp.json` は GPU 2 枚用です)。DeepSpeed の checkpoint を、`autotp_size` や GPU の枚数を変えて再開することは DeepSpeed が推奨していません。同じ構成で再開してください。
- StaticLM の `num_input_tokens_seen`、`tokens_per_second`、`samples_per_second` は、AutoTP の rank が共有する batch を 1 回だけ数えます。`include_num_input_tokens_seen` を有効にすると、Trainer の `num_input_tokens_seen` と `train_tokens_per_second` は各 rank の batch を足すので、`autotp_size` 倍の値になります([training.md](../docs/ja/guides/training.md#トークン数) を参照)。`optimizer/*` の統計も、各プロセスが持つ分のパラメータだけの値になります。

### 実測

すべて NVIDIA A100-SXM4-40GB、1 ノードでの実測です。設定は既定のもの(`research/config/train/distributed.yaml`: Transformer 1 層、hidden 256、residual、32 トークンの窓、`global_batch_size: 1024`、当時の設定どおり cosine で下げる WSD(今の設定は線形で下げる。[training.md](../docs/ja/guides/training.md#学習率の-scheduler) を参照)、10,000 step。ただし `dispatch_batches` は accelerate の既定の `true`。精度は [この実測の精度](#この実測の精度) を参照)で、DeepSpeed 0.20.2、torch 2.15.0、transformers 5.24.1 を使いました。dev CE は `valid.bin` の先頭 4,000 窓に対する `staticlm eval` の値です。`valid.bin` は `datasets` より前のパイプラインのトークンのファイルで、この 4,000 窓は、[training.md](../docs/ja/guides/training.md#データ) で述べた余りを除けば、`add_special_tokens: false` での WikiText-103 の validation の split の先頭 4,000 ブロックと同じです。step の時間は、最初の区間を除いた log の区間ごとの `seconds_per_step` の平均で、tokens/s は同じ区間の `tokens_per_second` の平均です。最大メモリは rank 0 の `max_memory_allocated`、学習時間は Trainer の `train_runtime` です。各構成は 1 回ずつしか動かしておらず、ノードは他の job と共用だったので、数 % の差は誤差の範囲です。

| 構成 | GPU | 混合精度 | dev CE | tokens/s | s/step | 速度比 | 最大メモリ (GiB) | 学習時間 (s) |
|---|---|---|---|---|---|---|---|---|
| GPU 1 枚 | 1 | Trainer の `bf16` | 2.1891 | 621,000 | 0.0527 | 1.00 | 11.39 | 528 |
| DDP | 2 | Trainer の `bf16` | 2.1884 | 997,000 | 0.0329 | 1.60 | 5.86 | 330 |
| DDP | 4 | Trainer の `bf16` | 2.1878 | 1,486,000 | 0.0222 | 2.38 | 3.07 | 223 |
| AutoTP、語彙方向の分割あり | 2 | DeepSpeed の `torch_autocast` | 2.1888 | 820,000 | 0.0400 | 1.32 | 5.88 | 401 |
| AutoTP、語彙方向の分割あり | 4 | DeepSpeed の `torch_autocast` | 2.1880 | 1,283,000 | 0.0255 | 2.06 | 3.07 | 258 |
| AutoTP、語彙方向の分割なし | 2 | DeepSpeed の `torch_autocast` | 2.1900 | 651,000 | 0.0503 | 1.05 | 11.32 | 510 |
| AutoTP、語彙方向の分割なし | 4 | DeepSpeed の `torch_autocast` | 2.1898 | 652,000 | 0.0503 | 1.05 | 11.26 | 506 |
| ZeRO-1 | 2 | DeepSpeed の `torch_autocast` | 2.1889 | 1,104,000 | 0.0297 | 1.78 | 5.78 | 298 |
| GPU 1 枚、`torch_compile` | 1 | Trainer の `bf16` | 2.1898 | 1,076,000 | 0.0305 | 1.73 | 5.98 | 313 |
| DDP、`torch_compile` | 2 | Trainer の `bf16` | 2.1894 | 1,491,000 | 0.0220 | 2.40 | 4.96 | 239 |
| DDP、`torch_compile` | 4 | Trainer の `bf16` | 2.1877 | 1,888,000 | 0.0175 | 3.02 | 2.62 | 195 |

dev CE はどれも GPU 1 枚の run との差が 0.002 以内で、StaticLM の最初の版で同じ設定を学習した値 2.1868 との差も 0.004 以内です。batch や層を分けても結果は変わっていません。

#### この実測の精度

どの run も、重み、static 埋め込みの表、optimizer の状態を float32 で持ち、行列積を `torch.autocast` のもとで bfloat16 で計算しました。DeepSpeed 自身の `bf16` は使っていません。autocast を有効にする方法は 2 通りです。

- **Trainer の `bf16`**(GPU 1 枚と DDP の行): `research/config/train/distributed.yaml` の `bf16: true` です。DDP は float32 の勾配を all-reduce します。
- **DeepSpeed の `torch_autocast`**(AutoTP と ZeRO-1 の行): `--bf16 False` を指定し、DeepSpeed の設定は `"bf16": {"enabled": false}` と `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}` です。測定時の例の設定はこの形でした([docs/ja/guides/distributed.md](../docs/ja/guides/distributed.md#deepspeed) を参照)。ZeRO では、DeepSpeed 0.20.2 は `nn.Linear` の重みの勾配を bfloat16 で集約します。今回の AutoTP では、どの rank も同じ batch を読むので、勾配のやりとりはありません。

forward と backward の autocast の設定は両方の組で同じです。ただし、組をまたいだ 2 行は、分け方のほかに 2 点が違います。step を動かす実行エンジン(DeepSpeed か Trainer の DDP か)と、ZeRO-1 と DDP の比較では勾配をやりとりするときの精度です。分け方だけの効果を見るなら同じ組の中で比べてください。組をまたいだ差には、この 3 つのどれもが効いている可能性があります。

#### 1 step の内訳

GPU 1 枚で同じモデルと batch を使い、bfloat16 の autocast のもとで、warm-up の 50 step の後の 200 step を CUDA event で計りました。処理を重ねずに計った、1 step あたりのミリ秒です。

| 部分 | 1 層、hidden 256 | 8 層、hidden 256 | 8 層、hidden 1024 |
|---|---|---|---|
| データ(次の batch を待つ時間) | 0.5 | 0.5 | 0.5 |
| forward: 埋め込みと Transformer | 1.9 | 9.3 | 46.2 |
| forward: 出力層と loss | 17.3 | 17.2 | 22.4 |
| backward: 出力層と loss | 23.4 | 23.4 | 34.0 |
| backward: それ以外 | 3.5 | 23.6 | 112.5 |
| optimizer(clip と AdamW) | 0.6 | 0.7 | 4.9 |
| 合計(データを除く) | 46.8 | 74.3 | 220.0 |

1 層のモデルでは、出力層(32,768 位置 x 29,528 クラス)とその loss が step の 87% を占めます。データの読み込みは律速になっていません。

#### 層を深く・幅を広くした場合

1,000 step で速度だけを測りました(s/step と、同じモデルの GPU 1 枚に対する速度比)。上の表と同じく、GPU 1 枚と DDP の列は Trainer の `bf16`、AutoTP の列は DeepSpeed の `torch_autocast` です。

| モデル | GPU 1 枚 | DDP 2 | DDP 4 | AutoTP 2、語彙あり | AutoTP 4、語彙あり | AutoTP 2、語彙なし | AutoTP 4、語彙なし |
|---|---|---|---|---|---|---|---|
| 8 層、hidden 256、4 head | 0.0821 | 0.0607 (1.35) | 0.0522 (1.57) | 0.0750 (1.09) | 0.0602 (1.36) | 0.0857 (0.96) | 0.0806 (1.02) |
| 8 層、hidden 1024、16 head | 0.2264 | 0.1300 (1.74) | 0.0797 (2.84) | 0.2006 (1.13) | 0.1435 (1.58) | 0.2130 (1.06) | 0.1769 (1.28) |

DDP が最も速いままです。AutoTP は層の幅が広いほど伸びますが、hidden 1024 でも DDP には大きく届きません。この大きさでは DeepSpeed のデータ並列を動かしていないので、この差には実行エンジンの違いも含まれます。

#### 速くならなかった構成と、その見立て

- **語彙方向の分割なしの AutoTP**(実測: GPU 2 枚でも 4 枚でも 1.05 倍、最大メモリは GPU 1 枚と同じ)。どの rank も、step の大部分を占める出力層と loss を batch 全体について計算するので、Transformer の層を分けても短くなる部分がわずかです。
- **語彙方向の分割ありの AutoTP が DDP より遅い**(1 step の内訳からの推論。AutoTP 下での profile は取っていません)。AutoTP の各 rank は、埋め込み、conditioning、LayerNorm を batch 全体について計算します。さらに、分けた層と語彙並列の loss のたびに、forward と backward で activation の all-reduce が入ります。DDP はすべての処理を分け、通信は 1 step に 1 回です。同じエンジンと同じ精度の設定で動く ZeRO-1 と比べても AutoTP は遅い(GPU 2 枚で 0.0400 と 0.0297 s/step)ので、GPU 2 枚での差はエンジンの違いだけでは説明できません。GPU 4 枚と深いモデルでは、AutoTP は Trainer の DDP としか比べていません。
- **DDP が線形に伸びない**(GPU 4 枚で 2.38 倍。原因は測っていません)。推測では、GPU あたりの batch が小さくなっても減らない費用があります。たとえば Trainer の step ごとの処理(上の内訳を計った単純なループは 46.8 ms、Trainer では 52.7 ms)と、勾配の all-reduce です。
- **ZeRO-1 が DDP より速い**(1 回の実測で 0.0297 と 0.0329 s/step。原因は測っていません)。この比較は交絡しています。2 つの run は、optimizer の状態を分けるかどうかに加えて、実行エンジンと勾配の精度も違います。推測では、勾配を bfloat16 で集約するので DDP の float32 の all-reduce の半分の量で済むことと、各 rank が optimizer の状態の半分だけを更新することが効いていると見ています。
- **torch.compile**(実測: 1.73 倍、最大メモリは 11.39 GiB から 5.98 GiB)。推論では、コンパイルが logits の float32 への変換と cross-entropy をまとめるので、32,768 x 29,528 の logits の float32 の複製をメモリに書かずに済みます。この部分が step の大半を占めるためです。

まだ測っていないもの: GPU 4 枚と深いモデルでの、同じエンジン上での AutoTP とデータ並列の比較(たとえば同じ `torch_autocast` の設定の ZeRO-1)と、勾配の精度をそろえた DDP と ZeRO-1 の比較。

## ストリームでの `dispatch_batches`

`dispatch_batches` は、`streaming: true` のような iterable な dataset を accelerate が複数のプロセスにどう配るかを決めます。`true`(iterable な dataset での accelerate の既定)では rank 0 が全 rank のブロックを読んで各 rank に分けて送り、`false` では各 rank が列の全体を読んで自分の分だけを残します([docs/ja/guides/distributed.md](../docs/ja/guides/distributed.md#データの読み込み) を参照)。`examples/config/train/lm_static_distributed.yaml` は `false` にしてあります。下の対にした run のどれでも `false` のほうが速かったためです。

これらの run は [実測](#実測) のものとは別です。ReScan デコーダの既定の設定(`research/config/train/distributed.yaml`)を、1 ノードの GPU 2 枚と 4 枚の DDP で 1,000 step 学習しました。データは、StaticLM が `datasets` のパイプラインより前に読んでいた終わりのない窓の列で、`streaming` と同じ iterable な dataset です。それぞれの設定を 4 回ずつ、交互に動かしました。GPU の型とソフトウェアの版は、この run の記録に残っていません。step の時間(s/step)は次のとおりです。

| GPU | `true`(rank 0 が読む)の s/step | `false`(各 rank が読む)の s/step |
|---|---|---|
| 2 | 0.0333、0.0342、0.0355、0.0352(平均 0.0346) | 0.0320、0.0322、0.0324、0.0339(平均 0.0326) |
| 4 | 0.0215、0.0240、0.0231、0.0228(平均 0.0228) | 0.0208、0.0216、0.0224、0.0224(平均 0.0218) |

窓の読み込みはどちらの方法でも軽い処理でした(GPU 1 枚で 1 step あたり 0.5 ms、data loader の worker が担当)。`true` が遅い理由の見立て(推論で、profile は取っていません)は、各 step で rank 0 から batch の形(`broadcast_object_list`)と batch 自体が届くのを待つことです。ただし、それ以前に GPU 2 枚で 200 step だけ動かした smoke では逆の順(0.0332 と 0.0346 s/step、log の区間 3 つ)だったので、差は小さいものです。[実測](#実測) の 10,000 step の DDP の run は、accelerate の既定の `true` で動かしたものです。

## 拡張

### 条件づけを足す

1. `research/staticlm_research/rescan/conditioning.py` の `Conditioning` に名前を足す(例: `GATED = 'gated'`)。
2. `__init__(self, embedding_size, hidden_size)` と `forward(self, sentence_embedding, target_rows) -> (B, T, H)` を持つ `nn.Module` を書く。位置 `t` で使ってよいのは `target_rows[:, :t]` だけ。
3. `CONDITIONINGS` に登録する。
4. テストを足す。`test_logits_do_not_depend_on_later_tokens` は `Conditioning` で parametrize しているので、新しい名前も自動で対象になる。これに加えて、そのモジュールが出すべきベクトルを確かめるテストを書く。

enum に名前があれば、`ReScanConfig` はその名前を受け付けます。

### backbone を足す

1. `research/staticlm_research/backbones.py` の `Backbone` に名前を足す。
2. `(hidden_size, num_hidden_layers, num_attention_heads, max_position_embeddings)` を受け取り、`forward` で `(B, T, H)` を因果的に `(B, T, H)` へ写す `nn.Module` を書く。
3. `BACKBONES` に足す。1 つのクラスで複数の名前を受け持つときは、`RecurrentBackbone` が `gru` と `lstm` でしているように `functools.partial` を使う。
4. `nn.Linear`、`nn.Embedding`、`nn.LayerNorm`、`nn.GRU`、`nn.LSTM` 以外のモジュールを使う場合は、`from_pretrained` が足りない重みを初期化できるよう `ExperimentalPreTrainedModel._init_weights`(`research/staticlm_research/base.py`)を広げる。
5. `activation_checkpointing` に対応させるには、繰り返す層を `transformers.modeling_layers.GradientCheckpointingLayer` にし、`TransformerLayer` と同じく hidden states を位置引数で渡す。そのような層のない backbone は `activation_checkpointing` を拒否する。

### 学習率の scheduler を足す

transformers にある scheduler は `lr_scheduler_type` でそのまま選べます。新しいものを足すとき:

1. `research/staticlm_research/schedulers.py` に `get_<name>_schedule(optimizer, num_warmup_steps, num_training_steps) -> LambdaLR` を書く。
2. `CUSTOM_SCHEDULERS` に登録する。
3. `custom_lr_scheduler: <name>` で選ぶ。独自の scheduler は `lr_scheduler_kwargs` を受け取らないので、設定を変えたものは別の名前で登録する。

### 入れていないもの

予備実験では、これらのモデルより多くの構成を試しました。次のものは意図して入れていません。必要になったら上の registry から足してください。

- デコーダで順序つきの和を 2 本目の目標にする構成(`sd.py` の `target co`): もう 1 本のベクトルを受け取る条件づけとして足せる。`SpanLM` には入っている(`target: content_order`)。`plan: oracle` で `max_position_embeddings` を `span_length` と同じにすると、試作の `--target co` の文ベクトルの実験になる。
- seq2seq のデコーダや、平均・L2 正規化など別の形式の文ベクトル: 条件づけ、または `z` の作り方を変える前処理として足せる。
- 学習中にデコーダの文ベクトルへノイズを加えること: `forward` はすでに `noise_std` を受け取るので、学習の設定からそれを渡せばよい。`SpanLM` では正解の区間ベクトルに対して使える(`plan_noise`)。
