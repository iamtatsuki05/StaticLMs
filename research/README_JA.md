# 研究用のコード

このディレクトリには StaticLMs の開発で使った研究用モデルと実験ツールを置いています。`staticlms` パッケージには含まれません。wheel と sdist は `research/` を除いて作成され、`import staticlms` もここから何も読み込みません。

- `staticlms_research/`: パッケージ `staticlms_research` です。ReScan デコーダ(`ReScanDecoder`、`model_type: rescan`)と二段構成の言語モデル(`SpanLM`、`model_type: span_lm`)、各モデルの backbone と条件づけ、`prelim_cosine` の scheduler(`schedulers.py`)、`ResearchTrainingArguments`(`custom_lr_scheduler`、`decay_all_parameters`、DeepSpeed AutoTP)と `ResearchTrainer`、`ResearchEvalArguments`(`noise_ratios`、`greedy`、`flow_steps`)と研究用モデルの評価指標(`eval_metrics.py`)、さらに CLI エントリポイントの `staticlms_research.train` と `staticlms_research.evaluate` を備えています。`import staticlms_research` を実行すると `rescan` と `span_lm` が Auto クラスに登録されます。
- `config/`: これらのモデルの JSON 設定、学習・評価用の YAML 設定、および AutoTP 用の DeepSpeed 設定 `train/ds_config/ds_zero0_tp.json` です。
- `tools/check_prelim_parity.py`: 予備実験の試作コードとの数値照合スクリプトです(下の 1 節)。試作コードは `main` ブランチにはなく、タグ [`archive/prelim-2026-12-04`](https://github.com/iamtatsuki05/StaticLMs/tree/archive/prelim-2026-12-04/research/prelim) の `research/prelim/` に保存しています。
- `staticlms_research/sweep.py` と `config/sweep/`: Slurm 用の実験グリッド定義と launcher です([sweep](#sweep))。`staticlms_research/export.py` は完了した run を CSV の集計表にまとめます。`staticlms_research/analyses.py` は保存済みのチェックポイントを再学習なしで分析します(CPU での decode 遅延・prefill・スループット・メモリ、int8 量子化、静的テーブルの保存精度、token 頻度別の loss)。`staticlms_research/scaling.py` は因果言語モデルのスケーリング実験グリッドと学習率のべき乗則 fit を生成します。そのグリッドの ablation や対照実験では、`staticlms_research/position_bodies.py`(位置表現の変種)、`staticlms_research/recurrent_body.py`(残差 LSTM の backbone)、`staticlms_research/stratified_table.py`(ノルム層化シャッフル表)を使います([sweep](#sweep))。
- `staticlms_research/downstream.py` と `tools/check_blimp_by_hand.py`: lm-evaluation-harness による下流タスク評価です([下流タスクの評価](#下流タスクの評価))。
- `tests/`: 上記モジュールのテスト一式です。

## 動かし方

`staticlms_research` はパッケージとしてインストールしません。`uv sync` の後、リポジトリのルートで `research` を `PYTHONPATH` に指定して実行します。

```bash
PYTHONPATH=research uv run python -m staticlms_research.train research/config/train/default.yaml
PYTHONPATH=research uv run python -m staticlms_research.evaluate research/config/eval/default.yaml
uv run pytest research/tests
```

両エントリポイントは `staticlms train` や `staticlms eval` と同じく設定ファイルとフラグを読み込み([docs/ja/guides/configuration.md](../docs/ja/guides/configuration.md) を参照)、[設定](#設定) にある研究用の引数も受け取ります。`static_lm` モデルの学習・採点にも対応しています。GPU 1 枚あたり 1 プロセスで分散学習を実行する例は次のとおりです。

```bash
PYTHONPATH=research torchrun --standalone --nproc_per_node=<GPUs> -m staticlms_research.train \
    research/config/train/distributed.yaml
```

`pyproject.toml` の `pythonpath` に `research` が入っているため、`uv run pytest` と `uv run tox` では StaticLMs 本体のテストと一緒に `research/tests` も実行されます。

### 通常のトークンの行だけを入れ替える

トークンと表の行の対応がどれだけ重要かを調べるには、`--bins` の代わりに `--derange_non_special` を指定します。通常のトークンはすべて別の行を参照し、`tokenizer.json` で特殊トークンと指定されたものは元の行を使います。同じトークナイザーとシードを使えば、表の幅が違っても同じ順序に並べ替えられます。対応表とトークナイザーのハッシュは `stratified_table.json` に記録されます。出力先には新規または空のディレクトリを指定してください。

```bash
PYTHONPATH=research uv run python -m staticlms_research.stratified_table --static_model input_table --derange_non_special --seed 42 shuffled_table
```

## 予備実験の再現

StaticLMs は 1 ファイルの試作コード `sd.py` から切り出した実装です。試作コードは `flow.py`、補助スクリプト、seq2seq 実験 `s2s/` とともに `main` から外し、タグ `archive/prelim-2026-12-04` の `research/prelim/` に保存しました。試作との整合は重みに対する logits・コーパスからのトークン列・学習後の dev CE の 3 点で確認しています。

### 1. 同じ重みで同じ logits

`research/tools/check_prelim_parity.py` は `sd.py` を import してモデルを組み立て、全重みを乱数で初期化して StaticLM 側の対応モデルへコピーし、1 バッチ分の logits と loss を float32 で比較します。

- デコーダ: `Span`(`--mode span --plan true --target c`)と `ReScanDecoder`。backbone 5 通り(Transformer 0 層・1 層・4 層、GRU 1 層、LSTM 1 層)と条件づけ 3 通りの組み合わせ
- 二段の言語モデル: `Span`(`--mode span` と `--mode planner`)と `SpanLM`、および `flow.py` と `plan: flow` の `SpanLM`(下を参照)

試作コードはタグから作業ツリー外のディレクトリへ展開して使います。

```bash
mkdir -p /tmp/prelim
git fetch origin tag archive/prelim-2026-12-04  # only in a clone without tags, such as a shallow one
git archive archive/prelim-2026-12-04 research/prelim | tar -x -C /tmp/prelim
PYTHONPATH=research uv run python research/tools/check_prelim_parity.py --sd_path /tmp/prelim/research/prelim/sd.py \
    --output research/tests/data/prelim_rescan_parity.npz \
    --span_output research/tests/data/prelim_span_parity.npz
```

デコーダ 15 通りはすべて差が 4.8e-7 以内、二段モデル 22 通りは 3.6e-7 以内、flow 4 通りは差 0.0 で一致しました(許容誤差 1e-5)。`.npz` には入力と重みと `sd.py` の出力を保存してあり、`research/tests/test_prelim_parity.py` が `sd.py` なしで CI 上で同じ比較を実行します。

言語モデル(`StaticLMForCausalLM`)は `sd.py` の `Direct` とは重み単位で照合していません。backbone を transformers のモデル(既定は GPT-2)に置き換え、重みの初期化・ラベルのずらし方・BOS 位置を持たない仕様も transformers に揃えたためです。同じ重みを入れても `Direct` の logits とは一致しません。学習結果の再測定は 3 節で扱います。

#### オプションの対応

| `sd.py` | StaticLMs |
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

`sd.py --mode direct` の学習設定は次のように対応しますが、モデル自体は同一ではありません(上を参照)。

| `sd.py --mode direct` | StaticLMs(`model_type: static_lm`) |
|---|---|
| `--in_table learned/static/static_small/static_unit/small_only` | `input_embedding: learned/static/static_small/static_unit/small_only` |
| `--layers N` | `text_config.n_layer: N` (`--text_config_overrides n_layer=N`) |
| `--T 512` | `text_config.n_positions: 512` |
| `--bs 64` | `per_device_train_batch_size: 64` |
| `--max_eval_windows 480 --eval_bs 16` | `examples/config/eval/lm.yaml` の `max_eval_samples: 480`、`per_device_eval_batch_size: 16` |

既定の `text_config` にある GPT-2 層のパラメータ構成は試作のブロックと同じです。[docs/ja/conceptual/architecture.md](../docs/ja/conceptual/architecture.md#言語モデル) のパラメータ数が transformers 移行前よりいずれも 256 少ないのは、BOS 用の行やベクトルがなくなったためです。`static_small` と `small_only` では幅 64 の小テーブルからも BOS 行がなくなります。

#### 二段の言語モデル

`Span` を `--K 4 --T 16 --plan_layers 1`(4 区間)で構築し、`--plan`(`joint`、`detach`、`free`、`true`)・`--cond`・`--target` の全組み合わせ(実現器 1 層)に加えて、`--plan true --noise 0.3`(目標 2 通り)、`--mode planner`(目標 2 通り)、実現器 0 層、`--lam 0.5 --gamma 0.85` を比較します。全 22 通りで差は 3.6e-7 以内(大半は 0.0)です。ノイズを使う条件では同じ `torch.manual_seed` の直後に両モデルを学習 mode で実行し、同一の乱数ノイズを生成させています。

| `sd.py --mode span` / `--mode planner` | StaticLMs(`model_type: span_lm`) |
|---|---|
| `--plan joint/detach/free/true` | `plan: joint/detach/free/oracle` |
| `--mode planner` | `planner_only: true`(`plan: joint` と併用) |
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
| `plan_out.*` | `plan_head.*`(`--target c` では先頭 `D` 行のみ) |
| `tok.weight`、`offs.weight` | `token_embedding.weight`、`offset_embedding.weight` |
| `Wc.weight` | `content_conditioning.sentence_proj.weight` |
| `Wo.weight`、`log_s` | `order_conditioning.proj.weight`、`order_conditioning.log_scale` |
| `real.*`、`out.*` | `backbone.*`、`lm_head.*` |
| `Eu`、`gk` | 保存せず `static_table` と `gamma` から計算 |

出力値に影響しない実装差がいくつかあります。`sd.py` は区間ベクトルの前半・後半を常に両方予測しますが、`target: content` の `SpanLM` は内容側の半分だけを予測します(`sd.py` でも順序側は参照も回帰もされません)。また `SpanLM` は `order_conditioning` を `content_order` のときだけ、`log_scale` を `residual` のときだけ生成しますが、`sd.py` は未使用の `Wo` と `log_s` も保持します。`--plan true_unit`、`--tok_static`、`--arch gru/lstm` は文ベクトル復号用のオプションであり、`SpanLM` には含めていません。

#### flow matching

`flow.py` は `--plan true`(ノイズ 0.3)の `Span` 実現器と、独自の計画器・速度 MLP を持つ `PlanFlow` を別々に学習する構成でしたが、`plan: flow` の `SpanLM` は両者を 1 つのモデルに統合しています。検査では `--K 4 --T 16 --plan_layers 1 --layers 1` で `--code co` と `c` のそれぞれに `--uncond` の有無を組み合わせ、`PlanFlow` の標準化統計をバッチから設定しました。比較対象は学習 loss・`fit_to_data` の標準化統計・全区間の計画器の文脈ベクトル・同一文脈と seed からの 4 ステップ生成サンプル 1 回です。学習 loss はノイズ付き正解計画に対する実現器の CE と flow loss の和で、同じ seed の直後に学習 mode で実行して計画ノイズ・時刻・補間経路のノイズを揃えています。4 通りすべてで全項目が差 0.0 で一致しました。検査にあたっては flow ヘッドの MLP を標準偏差 0.3 / sqrt(fan-in) で出力が 1 程度になるよう初期化したうえで、入力層の文脈側の列を 30 倍に拡大しています。等倍のままでは文脈が flow loss を 1e-3 程度しか動かさず、loss 比較だけでは文脈配線の誤りを検出できないためです。30 倍にすると条件付きと無条件の loss 差が 0.17〜0.53 に広がり、計画器のどの重みも loss を 1e-4 より大きく変化させます。

幅 1,024 の MLP を保存すると 1 通りあたり約 30 MB 増えるため、この 4 通りは `prelim_span_parity.npz` に含めていません。CI 上での flow モデルの確認は振る舞いテストのみなので、`FlowHead` を変更した際は `flow.py` に対してこのスクリプトを実行してください。

| `flow.py` | StaticLMs(`plan: flow`) |
|---|---|
| `--code co/c` | `target: content_order/content` |
| `--uncond` | `flow_unconditional: true` |
| `--noise 0.3` | `plan_noise: 0.3` |
| `--plan_layers`、`--layers`、`--K`、`--gamma` | `planner_layers`、`num_hidden_layers`、`span_length`、`gamma` |
| loss の `ce + fl` | `plan_loss_weight: 1.0` |
| `--flow_steps 32` と固定の 8 | `research/config/eval/lm_generation.yaml` の `flow_steps: [32, 8]` |
| `--prefix 256 --gen_spans 8 --eval_windows 256` | `prefix_length: 256`、`max_new_tokens: 64`、`max_eval_samples: 256` |
| 評価用の `sv_d_L8.pt` と直接型のサンプル `sv_d_L1/L2/L8` | `evaluator_name_or_path`(8 層の `static_lm`)。`sample_t<T>` の行は直接型のモデルをそれぞれ `model_name_or_path` にして `staticlms eval` を実行 |

| `flow.py` の `PlanFlow` | `SpanLM` |
|---|---|
| `small.weight`、`sum_in.*`、`bos`、`planner.*` | `planner.small.weight`、`planner.sum_in.*`、`planner.bos`、`planner.backbone.*` |
| `mu`、`sd` | `flow.code_mean`、`flow.code_std` |
| `inp.*`、`blocks.*`、`out.*` | `flow.inp.*`、`flow.blocks.*`、`flow.out.*` |

実現器のキーは上の表と同じ対応です。`flow_unconditional` の `SpanLM` は計画器を持ちませんが、`PlanFlow` は未使用の計画器を保持します。`fit_to_data` は `seed` で抽出した学習ブロック 256 個を使います(`streaming` 時は先頭 1,000 ブロックの shuffle buffer から抽出)。一方 `flow.py` は独自の乱数生成器で 256 個の窓を無作為抽出していました。

言語モデル設定での dev CE と生成評価の数値(3 節)はまだ再測定していません。

### 2. 同じコーパスから同じトークンのファイル

以前のバージョンの `staticlm-prepare` コマンドが出力した `valid.bin`、`test.bin`、`table.npy` は、試作の `prep_data.py` の出力と 1 バイト単位で一致していました(MD5 が同一)。`train.bin` は照合していません。また 3 節のクラスタ学習でも `staticlm-prepare` が出力した `train.bin` は使っておらず、job の `train_file` に試作のデータディレクトリ(`sd-prelim/data/`)の `train.bin` を指定して学習しました。

`staticlm-prepare` は廃止され、同梱の WikiText-103 設定は `add_special_tokens: false` で `datasets` からコーパスを読み込みます([training.md](../docs/ja/guides/training.md#データ) を参照)。トークン列自体は同じで、wikitext-2 の train split を連結したトークン列は `staticlm-prepare` の `.bin` と一致しました(2,303,695 トークン)。ただし 1,000 行ごとの batch で末尾の端数ブロックを捨てるため、先頭 1,000 行より後ろではブロック境界が試作の窓とずれます。validation split の長さ 32 のブロック 4,000 個のうち `valid.bin` の窓と一致するのは先頭 2,813 個で、残りは捨てた端数トークンの分だけずれます。長さ 512 のブロック 465 個(試作では 466 窓)では先頭 175 個が一致します(WikiText-103 と同じ validation split を持つ wikitext-2 で測定)。

### 3. 同じ設定で同じ dev の CE

`research/config/train/prelim_repro.yaml` は試作の学習条件を再現する設定です。スケジュールは `prelim_cosine`(warmup 300)・学習率 1e-3、optimizer は AdamW(betas (0.9, 0.95)・全パラメータへの weight decay 0.01・勾配 clip 1.0)を使います。Transformer 1 層を bf16 autocast・seed 0 で、1 step あたり 32,768 トークン(GPU 1 枚で長さ 32 のブロック 1,024 個)x 10,000 step 学習する構成です。dev スコアには validation split の先頭 4,000 ブロックの平均 CE を使います(`research/config/eval/default.yaml`)。下の表は `datasets` パイプライン移行前に `valid.bin` の先頭 4,000 窓で採点した結果です。同じモデルを現在のコードで採点し直すと、共通部分が先頭 2,813 ブロックに限られるため(2 節)、値はわずかに変わります。

Trainer は試作とは別の乱数列からバッチを作るため、bit 単位では一致しません。試作の値との差が 0.03 nats 以内に収まることを目標としています。

リポジトリのルートで `datasets` のキャッシュをノードのローカルディスクまたは scratch に置き([training.md](../docs/ja/guides/training.md#キャッシュとオフラインのノード) を参照)、各 run を GPU 1 枚で実行するコマンドは次のとおりです。

```bash
export HF_DATASETS_CACHE=/path/to/scratch/hf_datasets
export PYTHONPATH=research
for c in residual raw; do
  uv run python -m staticlms_research.train research/config/train/prelim_repro.yaml --config_overrides conditioning=$c \
      --output_dir outputs/prelim_$c
  uv run python -m staticlms_research.train research/config/train/default.yaml --config_overrides conditioning=$c \
      --output_dir outputs/wsd_$c
done
for name in prelim_residual prelim_raw wsd_residual wsd_raw; do
  uv run python -m staticlms_research.evaluate research/config/eval/default.yaml \
      --model_name_or_path outputs/$name --output_file outputs/$name/eval.json
done
```

#### 結果

各 run に RTX 3090 を 1 枚使いました(全 4 run、1 本あたり約 16 分)。実行したのはリポジトリを pull request 単位で再構成する前の初期バージョンの StaticLMs で、dataloader worker の seed 設定を変更する前の commit です。モデル・データ・学習コード自体は現在と同じですが、`dataloader_num_workers: 4` ではバッチ順序が変わるため、再実行しても完全に同じ数値にはなりません。dev CE は 32 トークン窓 4,000 個の平均で、角括弧内は窓単位の bootstrap 95% 区間です。

| 設定 | 条件づけ | dev の CE | 試作 | 差 |
|---|---|---|---|---|
| `prelim_repro.yaml` | `residual` | 2.3338 [2.3172, 2.3510] | 2.3332 | +0.0006 |
| `prelim_repro.yaml` | `raw` | 3.0203 [3.0002, 3.0416] | 3.0339 | -0.0136 |
| `default.yaml`(WSD) | `residual` | 2.1868 [2.1710, 2.2033] | | |
| `default.yaml`(WSD) | `raw` | 2.7771 [2.7576, 2.7979] | | |

`prelim_repro` の 2 本はいずれも試作との差が 0.03 nats 以内に収まりました。`residual` の 2.3338 は A100 で試作を再実行した値(2.3338)とも小数第 4 位まで一致しますが、別々の run です。丸める前の平均は StaticLMs が 2.33381、試作の再実行が 2.33379 で、区間は [2.3172, 2.3510] と [2.3176, 2.3508] でした。greedy 生成の一致率も試作に近く、`residual` で bag 0.578 / bigram 0.198(試作 0.575 / 0.194)、`raw` で 0.445 / 0.165(試作 0.438 / 0.164)です。各数値は単一 seed の結果であり seed 間のばらつきを含みますが、その幅はここでは測っていません。WSD の行は当時の未調整の既定設定(cosine decay)を記録した値です。現在の `default.yaml` は線形 decay を使うため([training.md](../docs/ja/guides/training.md#学習率の-scheduler) を参照)、再実行すると別の scheduler で学習されます。

## モデル

ReScan デコーダ(`ReScanDecoder`)は、文中のトークンの static 埋め込み(model2vec の埋め込み)を足し合わせた文ベクトルから元の文を復元します。二段構成の言語モデル(`SpanLM`)は続く数トークンの区間ごとにまずベクトルを予測し、そのベクトルから区間内のトークンを生成します。どちらも StaticLM の言語モデルと同じ形式で static 埋め込み表を読み込みます([docs/ja/conceptual/architecture.md](../docs/ja/conceptual/architecture.md) を参照)。

### データの形

| 名前 | 形 | 意味 |
|---|---|---|
| `input_ids` | `(B, T)` long | 復元したい文(正解) |
| `labels` | `(B, T)` long | ふつうは `input_ids` と同じ。`-100` は loss で無視する |
| 文ベクトル `z` | `(B, D)` float32 | 既定では `E[input_ids].sum(1)`。`sentence_embedding` で外から渡すこともできる |
| `logits` | `(B, T, V)` | `logits[:, t]` がトークン `t` を予測する(言語モデルではトークン `t + 1`) |

学習のバッチは `{"input_ids": (B, T), "labels": (B, T)}` です。`z` はモデル内部で計算するため、データパイプライン側で埋め込み表を意識する必要はありません。

### forward

```
shifted   = [BOS, x_0, ..., x_{T-2}]                     # BOS は id V。埋め込みの行を 1 つ足してある
hidden_t  = token_embedding(shifted_t)
          + conditioning(z, E[x])_t                      # (B, T, H)。x_{<t} だけを使う
          + offset_embedding_t                           # 位置ごとに学習するベクトル
logits    = lm_head(backbone(hidden))
loss      = cross_entropy(logits.float(), labels)
```

位置 `t` が参照できるのは `z` と `t` より前のトークンだけです。`research/tests/test_modeling_rescan.py` で、すべての backbone と条件づけについて未来のトークンに依存しないことを検証しています。

`generate(sentence_embedding, num_tokens)` は 1 トークンごとに forward 全体を 1 回実行して greedy に復号します。ここで扱う文長(32 トークン)なら十分高速です。`transformers` の `GenerationMixin.generate` は最後のプロンプト位置から KV cache を使って次トークンを予測する仕組みですが、`ReScanDecoder` の `forward` は暗黙の BOS から位置 `t` でトークン `t` を採点し KV cache も持たないため、専用の `generate` を実装しています。

```python
from transformers import AutoModel, AutoTokenizer

import staticlms_research  # rescan と span_lm を Auto クラスに登録する

tokenizer = AutoTokenizer.from_pretrained('minishlab/potion-base-8M')
model = AutoModel.from_pretrained('outputs/default').eval()  # ReScanDecoder
ids = tokenizer('the cat sat on the mat', add_special_tokens=False, return_tensors='pt').input_ids

z = model.sentence_embedding(ids)  # (1, 256): static な行の和
decoded = model.generate(z, num_tokens=ids.shape[1])  # ベクトルだけから greedy に生成する
print(tokenizer.decode(decoded[0]))
```

### 条件づけ

条件づけモジュールは `z` をデコーダへどう入力するかを定め、`z` と正解トークンの static 埋め込み `E[x]` から位置ごとに 1 本のベクトルを返します。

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

Transformer ブロック(`CausalSelfAttention`、`TransformerLayer`)は `nn.TransformerEncoderLayer` や transformers のモデルを使わず、約 40 行のコードで定義しています。`att.qkv` と `attn.qkv`、`n1` と `norm1` のようにパラメータが試作と 1 対 1 に対応するため([state dict のキーの対応](#state-dict-のキーの対応) を参照)、`check_prelim_parity.py` で試作の重みをそのまま読み込んで logits を 1e-5 以内で一致させられます。`nn.TransformerEncoderLayer` は射影の分割方法や名前が異なり、eval mode で fused kernel に切り替わるため state dict のキーも数値も一致しません。なお attention 演算自体は PyTorch の `F.scaled_dot_product_attention`、RNN の backbone は `nn.GRU` / `nn.LSTM` です。StaticLMs 本体の言語モデルには保存済みの試作出力がないため、transformers のモデルをそのまま使っています。

### 二段の言語モデル

`SpanLM` は予備実験の試作(`sd.py --mode span` と `--mode planner`)に対応する二段構成の言語モデルです。ブロックを `K = span_length` トークン(同梱設定では 8)ずつの区間に分割し、計画器が先行区間から各区間のベクトルを予測し、実現器がそのベクトルから区間内のトークンを生成します。

| 名前 | 形 | 意味 |
|---|---|---|
| 内容ベクトル `c_s` | `(B, S, D)` | `sum_k E[x_{s,k}]`。区間の static な行の和 |
| 順序ベクトル `o_s` | `(B, S, D)` | `sum_k gamma^k E[x_{s,k}] / norm(E[x_{s,k}])`。指数減衰で語順の情報も保持する |
| 区間ベクトル `z_s` | `(B, S, D)` または `(B, S, 2D)` | `c_s`(`target: content`)または `[c_s; o_s]`(`target: content_order`) |

計画器(`SpanPlanner`)は各区間について内容ベクトル・順序ベクトル・重みを反転した順序ベクトル・小さな学習埋め込みの区間和と末尾 4 トークン分から要約ベクトルを作ります。その要約列を学習可能な BOS ベクトルの後ろに 1 区間ずらして並べ、`TransformerBackbone` を適用したあと `plan_head` で予測区間ベクトルへ射影します。区間 `s` が参照するのは区間 `0 .. s-1` だけです。

実現器はブロック全体を処理する因果 Transformer で、各位置の入力にその区間の射影済みベクトルを加算する構造です。`content_conditioning` はデコーダの `raw` または `residual` モジュールを区間内で適用し、順序側には専用の射影を使います。`residual` の場合は区間内オフセットごとに学習される `exp(log_scale[k])`(初期値 `gamma^-k`)を掛け、`offset_embedding` で区間内の位置を表します。

`plan` は実現器に渡す区間ベクトルと計画器の学習方法を指定します。

| `plan` | 実現器が読むもの | loss |
|---|---|---|
| `joint` | 予測 | CE + `plan_loss_weight` x 回帰。どちらも計画器に届く |
| `detach` | 予測(勾配を止める) | 同じ。ただし計画器に届くのは回帰だけ |
| `free` | 予測(自由な潜在) | CE |
| `oracle` | 正解の区間ベクトル(計画器なし)。学習中は `plan_noise` を加算 | CE |
| `flow` | 正解の区間ベクトル。学習中は `plan_noise` を加算 | CE + `plan_loss_weight` x flow ヘッドの flow matching loss |

回帰 loss はベクトルの前半・後半それぞれで二乗誤差を合計し、区間で平均した値です。`planner_only: true` は実現器を除き、計画器を回帰 loss だけで学習します(`sd.py --mode planner`)。`plan: flow`(試作の `flow.py` に対応)では、回帰予測の代わりに `FlowHead` が flow matching で区間ベクトルをサンプルする構成です。学習開始前に `fit_to_data` が `seed` で抽出した学習ブロック 256 個から `flow.code_mean` と `flow.code_std` を求めて重みと一緒に保存し、区間ベクトルを標準化します。ガウスノイズから標準化ベクトルへの線形補間経路 `z_t = (1 - t) noise + t z` 上で、幅 1,024・4 ブロックの残差 MLP が `z_t`・計画器の文脈・`t` の正弦波特徴から速度 `z - noise` を予測する仕組みです。生成時は `generate(prompt, num_spans, flow_steps)` が次の区間ベクトルを Euler 法でサンプルして区間ごとに greedy 復号し、`decode_spans` は外から与えたベクトル列を復号します。`flow_unconditional: true` は計画器の文脈を渡さない無条件の基準設定です。

`plan: oracle` と `flow` の学習では各位置が自身の区間の正解ベクトル(区間内の後続トークンを含む)を受け取るため、学習時に厳密な因果性を保つのは予測計画を使う設定だけです。推論時の `flow` 生成はサンプルした区間ベクトルと既生成トークンだけを参照します。

`span_lm` で `plan: joint` または `detach` を使う場合、学習中の `loss`(および `exp(loss)` であるログの `perplexity`)には重み付き回帰 loss が含まれるため CE とは一致しません。純粋な `ce` は `staticlms_research.evaluate` で測定してください。`plan: flow` でも学習 `loss` は CE と重み付き flow matching loss の和であり、評価時の `ce` は正解区間ベクトルを与えたときの CE になります。

### registry と Hugging Face との関係

- `staticlms_research.rescan.conditioning.CONDITIONINGS: dict[Conditioning, type[nn.Module]]`
- `staticlms_research.backbones.BACKBONES: dict[Backbone, factory]`

`Conditioning` と `Backbone` は `StrEnum`、`ReScanConfig`(`model_type = "rescan"`)と `SpanLMConfig`(`"span_lm"`)は `PreTrainedConfig` です。`import staticlms_research` を実行すると、設定クラスが `AutoConfig` に、`ReScanDecoder` と `SpanLM` が `AutoModel` と `AutoModelForCausalLM` の両方に登録されます。両モデルとも DeepSpeed AutoTP で保存できるよう static 埋め込み表を固定パラメータ `static_table` として保持します(StaticLMs 本体のモデルは buffer として保持)。重みの初期化は基準実験に合わせて PyTorch 既定の `reset_parameters` のままにしています。

### パッケージの構成

```
research/staticlms_research/
  base.py           モデルの基底クラス(初期化、activation checkpointing の確認)
  backbones.py      自前の Transformer と RNN のブロック
  rescan/           configuration_rescan.py、modeling_rescan.py、conditioning.py
  span_lm/          configuration_span_lm.py、modeling_span_lm.py
  schedulers.py     prelim_cosine
  training_args.py  ResearchTrainingArguments、AutoTP の検査
  trainer.py        ResearchTrainer
  eval_metrics.py   ResearchEvalArguments と研究用のモデルの指標
  train.py、evaluate.py   エントリポイント
```

## 設定

エントリポイントは `staticlms train` と `staticlms eval` の全引数に加えて([docs/ja/guides/configuration.md](../docs/ja/guides/configuration.md) を参照)、以下の引数を受け取ります。`config_name` を指定しない場合、`model_type` には `rescan` と `span_lm` も指定可能です。未知の `conditioning` や、選択した `plan` では使われない `span_lm` オプションなど、モデルが受け付けない設定値は学習開始前にエラーになります。また `rescan` と `span_lm` では `mlm: true`、`packing: true`、`text_config_overrides` もエラーです。

`model_type: rescan`(ReScan デコーダ)

| 項目 | 既定値 | 意味 |
|---|---|---|
| `backbone` | `transformer` | `transformer`、`gru`、`lstm` |
| `conditioning` | `residual` | `raw`、`show_rows`、`residual`([条件づけ](#条件づけ) を参照) |
| `hidden_size` | 256 | デコーダの幅 |
| `num_hidden_layers` | 1 | backbone の層数。`transformer` では `0` も使える |
| `num_attention_heads` | 4 | attention の head 数 |
| `max_position_embeddings` | 32 | 文の最大トークン数 |

`model_type: span_lm`(二段構成の言語モデル、[二段の言語モデル](#二段の言語モデル) を参照)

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
| `plan_noise` | 0.0 | 学習中に realizer が読む真の span ベクトルに加算するノイズの相対的な大きさ(`plan=oracle` か `flow`) |
| `planner_only` | `false` | planner だけを回帰損失で学習する(`plan=joint` のみ) |
| `flow_unconditional` | `false` | flow の head に planner の文脈を渡さない無条件の基準線(`plan=flow` のみ) |

同梱の学習設定は `research/config/train/` にあります。デコーダ用が `default.yaml` と `prelim_repro.yaml`、二段モデル用が `lm_span.yaml` と `lm_flow.yaml`、複数 GPU 用が `distributed.yaml`(既定設定に `global_batch_size: 1024` を指定したもの)です。評価設定はデコーダ用が `research/config/eval/default.yaml`、`lm_flow.yaml` の生成評価用が `research/config/eval/lm_generation.yaml` です。

グリッド生成モジュール(`staticlms_research.scaling`、`.encoder_grid`、`.block_grid`)が出力する各 run は、いずれも `research/config/grid/base.yaml` を起点とする構成です。このファイルには `optim`、`adam_epsilon`、`logging_nan_inf_filter` など、指定しなければサンプル設定や上流の既定値に委ねられる値が固定されています。ローカルの表を読む run を除き、静的埋め込み表のコミットもフラグで固定されます(`scaling.STATIC_REVISION`)。生成したグリッドの実行には `base.yaml` が追加された commit 以降の checkout が必要です。`research/tests/test_grid_arguments.py` は全グリッド run の解決済み引数をスナップショットと照合しており、既定値やサンプル設定が変わるとテストが失敗します。意図して引数を変更した場合は `WRITE_GRID_ARGUMENTS=1 pytest research/tests/test_grid_arguments.py` で記録を更新してください。

### 学習の引数(`ResearchTrainingArguments`)

| 引数 | 既定値 | 意味 |
|---|---|---|
| `custom_lr_scheduler` | `null` | transformers にないスケジュール(`prelim_cosine`)。`lr_scheduler_type` の代わりに使う。既定以外の `lr_scheduler_type` や空でない `lr_scheduler_kwargs` と併用するとエラー |
| `decay_all_parameters` | `false` | bias と LayerNorm の重みにも weight decay をかける |
| `max_train_hours` | `null` | 時間制限付き job 用の設定。この時間に達した記録 step で停止し、最終モデルの代わりに checkpoint と `incomplete` を `output_dir` に残す(DDP ではいずれか 1 プロセスが上限に達した時点で全プロセスが停止)。同一の引数・commit で再起動すると `output_dir` 内の最新の完全な checkpoint から再開し、完全な checkpoint は新しい 2 つを保持する。ファイルの `fsync` 後に `checkpoint_complete` が書かれた時点で完全とみなすため、途中終了した書き込みからは再開しない。`output_dir/run_identity.json` と異なる commit や引数は `resume_despite_changes` がない限り拒否する。CPU 上では masked LM、`input_mask_rate`、block diffusion、dropout、data loader worker、`train_sources` を使う場合でも中断なしの run と bit 単位で同じ重みに到達する(`research/tests/test_resume_randomness.py`)。step 単位のマスク乱数化より前に書かれたマスク付き run の checkpoint は拒否され、完走した run は途中 checkpoint を削除する |
| `checkpoint_hours` | `null` | `max_train_hours` と併用し、この時間ごとにも記録 step で checkpoint を保存して強制終了時の損失時間を抑える |
| `weight_snapshot_fractions` | `null` | run 全体の指定割合の step(記録 step に切り下げ)で重みを `output_dir/snapshot-<step>` に保存し、ローテーション対象から外す |
| `kept_checkpoint_fractions` | `null` | run 全体の指定割合の step(記録 step に切り下げ)で checkpoint の複製を `output_dir/kept-checkpoint-<step>` に残し、別 `output_dir` の後続 run が `--resume_from_checkpoint` でそこから継続できるようにする |
| `ddp_bf16_gradients` | `false` | DDP で勾配の all-reduce を bf16 で行う |
| `downstream_eval_suite` | `null` | dev loss 評価の直後に `staticlms_research.downstream.SUITES`(`training`、`training_wide`)を採点し、スコアを `eval_<task>_<shots>shot/<metric>`、モデルの最大長に切り詰めた文脈の割合を `eval_<task>_<shots>shot/truncated_share`(W&B では `eval/...`)として `eval_downstream_seconds` とともに記録する。extra `downstream` が必要 |
| `downstream_eval_batch_size` | `null` | 下流評価だけに使うバッチサイズ（既定は64）。評価中にメモリが不足するときに小さくします。学習や開発データの損失計算のバッチサイズは変わりません。 |
| `downstream_eval_steps` | `null` | step がこの値の倍数にあたる評価時のみ suite を採点する。未指定なら毎回の評価で採点する |
| `downstream_eval_first_step` | `null` | `downstream_eval_steps` の代わりに、指定 step とその約 1.41 倍ごとの step(dev loss も同時に評価)および最終 step で採点し、log token 軸上で等間隔かつ同一開始 step の run 間で揃った評価点を取る |
| `input_lr_multiplier` | `null` | 入力層パラメータ(`model.input_embedding.*`)を専用 parameter group に分け、主スケジュールと同じ減衰比を保ったまま学習率をこの倍率にする。対象は比較用の学習可能埋め込みモデル(`twin` family)の埋め込み表、`static_small` の射影と小さな学習表、および入出力で表を共有する `tied` の両層。`use_muon` やパラメータ名が変わる FSDP とは併用できない。内部で StaticLMs の `learning_rate_multipliers: {input: m}` を同じ parameter group 構成で設定するため、`optim` は `adamw_torch`、`adamw_torch_fused`、`adafactor`、`sgd` のいずれかに限られる。新規 run では `learning_rate_multipliers` を直接指定できる |

`custom_lr_scheduler: prelim_cosine` は予備実験の scheduler で、step `s` の係数は `min(1, (s+1)/warmup) * 0.5 * (1 + cos(pi * s / max_steps))` です。transformers の `cosine` が warmup 完了後に減衰を始めるのに対し、こちらは step 0 から cosine が始まります。`lr_scheduler_type` の代わりに使うため、`lr_scheduler_type` と `lr_scheduler_kwargs` は未指定のままにしてください(既定以外の `lr_scheduler_type` や空でない `lr_scheduler_kwargs` を渡すとエラーになります)。`prelim_repro.yaml` から transformers 標準の scheduler に戻す際は `custom_lr_scheduler` の行を削除します。コマンドラインから `--custom_lr_scheduler None` を渡すと文字列 `None` と解釈されてエラーになるため、フラグで `null` には戻せません。

既定の optimizer は Trainer の AdamW で、bias と LayerNorm の重みには weight decay をかけません。一方 `research/config/train/prelim_repro.yaml` は予備実験に合わせて `optim: adamw_torch`、betas (0.9, 0.95)、全パラメータへの `weight_decay: 0.01`(`decay_all_parameters: true`)、勾配 clip 1.0 を指定しています。StaticLM の言語モデル設定(`examples/config/train/lm_baseline.yaml`、`lm_static.yaml`)にも `--decay_all_parameters true` を付ければ試作と同じ weight decay を適用できます。

DeepSpeed 設定で `tensor_parallel.autotp_size` を 2 以上にすると AutoTP が有効になります([DeepSpeed AutoTP](#deepspeed-autotp) を参照)。

### 評価の引数(`ResearchEvalArguments`)

| 項目 | 既定値 | 意味 |
|---|---|---|
| `noise_ratios` | `[]` | 文ベクトルにこの比率の長さのノイズを加算したときの CE も測る。デコーダ専用で、言語モデルではエラー |
| `greedy` | `false` | greedy に生成し、語の重なりも測る。デコーダ専用で、言語モデルではエラー |
| `flow_steps` | `[32, 8]` | `plan: flow` の `span_lm` での flow サンプラーの Euler ステップ数。重複のない正の値 |

空リストは設定ファイルでのみ指定できます(`noise_ratios: []`)。`span_lm` では `prefix_length`、`max_new_tokens`、`block_size` をすべて `span_length` の倍数にします。

デコーダの指標は次のとおりです。

| 指標 | 意味 |
|---|---|
| `ce` | トークンの cross-entropy の平均(nats) |
| `ce_q0` 〜 `ce_q3` | 位置を 4 等分したときの、先頭から末尾までの各部分の CE |
| `ce_noise0.2`、`ce_noise0.5` | 文ベクトルの長さの 20% / 50% のランダムな方向ベクトルを加算したときの CE |
| `gen_bag_overlap` | 正しい文ベクトルから greedy に生成したとき、正解のトークンを出せた割合(重複も数える) |
| `gen_bigram_overlap` | 同じことを隣り合う 2 トークンの組で測ったもの |

二段モデル(`span_lm`)の指標は `ce` です。計画器を回帰で学習する設定(`plan: joint`、`detach`、および `planner_only`)では、予測ベクトルと正解ベクトルの区間平均コサイン類似度 `cos_c`・`cos_o` と、予測順序ベクトルに単位行ベクトルが最も近いトークンが区間先頭トークンと一致する割合 `first_tok_acc` も出力されます。`planner_only` では `ce` は計算されません。

`evaluator_name_or_path` を指定すると、`plan: flow` の `span_lm` でも続きを生成して採点します(共通の指標は [docs/ja/guides/training.md](../docs/ja/guides/training.md#生成の質) を参照)。ラベルは `flow_steps` の各ステップ数 `N` の Euler 法で区間ベクトルをサンプルして greedy 復号したものが `flow<N>`、参照文の正解区間ベクトルを同様に復号したものが `oracle` です。試作と同じく、ある区間を復号する間は先行区間には自身のトークンから計算したベクトルを使います。加えて次の 2 種類の指標が記録されます。

| 指標 | 意味 |
|---|---|
| `flow<N>/cos_to_gold_code` | サンプルした区間ベクトルと、正解の区間の本当のベクトルの cos |
| `flow<N>/recode_cos_c`、`recode_cos_o` | サンプルしたベクトルと、そこから復号した区間のベクトルの cos(内容と順序の部分) |

試作との違いは 3 点です。試作のラベル `flow` と `flow8` は `flow32` と `flow8` に変わりました。`cos_to_gold_code` はブロックごとに区間平均を取ってから bootstrap します。試作は (窓, 区間) の組を resample していたため、平均は同じでも信頼区間の幅が異なります。さらに `target: content` では `recode_cos_o` を出力しません(試作では参照文の順序ベクトルから計算した値を出していました)。

## 下流タスクの評価

`staticlms_research.downstream` は因果言語モデルを lm-evaluation-harness(`lm_eval`)の定義済みタスクセット(suite)で採点します。事前に extra をインストールしてください(`uv sync --extra downstream`)。

```bash
PYTHONPATH=research uv run --extra downstream python -m staticlms_research.downstream outputs/<run> \
  --suite p1 --output_file outputs/<run>/downstream.json
```

| suite | タスク |
|---|---|
| `p1` | 因果言語モデルのスケーリング実験用 zero-shot セット: LAMBADA-OpenAI(acc、perplexity)、SciQ、ARC-Easy、PIQA、HellaSwag(acc、acc_norm)、BLiMP(acc)、WikiText-2(単語 perplexity、bits per byte) |
| `p1_fewshot` | LAMBADA-OpenAI と SciQ の 1-shot、および ARC-Easy と PIQA の 1-shot・5-shot。512 token を超えるプロンプトが 5% を超える shot 数は除外しており、全件で 5.000% の SciQ 1-shot は残し、5-shot の LAMBADA(28%)と SciQ(70%)は外している。`lambada_openai` には test しかないため、LAMBADA の例題は元の LAMBADA development set から取得する(`lambada_openai_devshots`、`staticlms_research/lm_eval_tasks/`) |
| `training` | LAMBADA-OpenAI(500 問)、SciQ・ARC-Easy(各 300 問)の zero-shot。`downstream_eval_suite` 用 |
| `training_wide` | `training` に PIQA・HellaSwag(各先頭 500 問)と WikiText を加えた zero-shot。長期 run 用 |

出力ファイルには各タスクの指標、標準誤差、所要秒数、および `truncated_share`(モデルの最大長 512 に収まるよう左から切り詰めた文脈の割合)が記録されます。`lm_eval` 標準の `hf` モデルでは StaticLM を正しく採点できません。static モデルの BERT tokenizer には BOS も EOS もないため、既定の符号化では文が `[CLS]` ... `[SEP]` で囲まれて続きの境界がずれ、単文採点時に先頭へ置くトークンも欠けるからです。`StaticLMHarnessModel` は特殊トークンを付けずに符号化し、学習文書と同じくすべての文脈を `[CLS]` から始めます。`research/tests/test_downstream.py` で harness 経由のスコアがモデルの logits から直接計算した値と一致することを検証しており、`tools/check_blimp_by_hand.py MODEL` でも学習済みモデルの BLiMP 1 paradigm について同じ照合を行えます。

## GLUE

`python -m staticlms_research.glue finetune|cbow|table` はエンコーダを GLUE dev セットで追加学習または採点し、`(task, rate, seed)` ごとに 1 つの JSON を出力します(プロトコルの詳細はモジュールの docstring を参照)。`python -m staticlms_research.glue_wandb DIR... --group p2-glue` は指定ディレクトリの結果を `(model, protocol, rate)` ごとの W&B run(`--group` は任意の W&B グループ名で、ここでは `p2-glue`)に summary スカラーとして送信するツールです。アップロードは渡したディレクトリの内容をそのまま反映するため、事前学習 run の一部のディレクトリだけを渡して再実行すると他のタスクや seed のスコアが summary から消えます。毎回その事前学習 run の全結果ディレクトリを渡してください。マシンのホスト名(代わりに固定の名前を送ります)・git の remote や commit・システム統計・ローカルパスは送信されず、絶対パスや run root の外を指すモデルのパスは拒否されます。

## sweep

`staticlms_research.sweep` は YAML グリッド定義から run を展開して Slurm に投入します。グリッドファイルにはラベルと追加フラグの対応を表す軸を並べ、軸の直積として `<name>_<label>_<label>...` という名前の run が作られるため、後から軸にラベルを増やしても既存の run 名は変わりません。`rules` を使うと `when` 条件に合う run への `flags` や `sbatch` オプションの付与、`skip` による除外、後の `tier` への繰り下げを指定できます。書式は `sweep.py` の docstring にあり、`config/sweep/p1_p0_throughput.yaml` が設定例です。

```bash
PYTHONPATH=research python -m staticlms_research.sweep expand research/config/sweep/p1_p0_throughput.yaml
python -m staticlms_research.sweep launch GRID --root RUN_ROOT --job_prefix slm-x --max_jobs 4 \
  --script RUN_ROOT/runner.sbatch --sbatch_args '-p PARTITION --time=1:00:00 ...'
```

`launch` は各 run を 1 行(`name|wandb group|entry|eval block sizes|train config file|flags`)として `RUN_ROOT/runs/<grid name>/<run>.txt` に書き出し、環境変数 `W` と `RUNS` を設定して `--script` を Slurm job `<job_prefix>-<run>` として投入します。`outputs/<run>/eval.json` が既にある run や queue 内の run はスキップ対象です。残りを tier とグリッドの順で、prefix 付き job が `--max_jobs` 個に達するまで投入します。`--share N --others PREFIX ...` を付けた場合は他ワーカーの queue 内 job が `N` から残した枠まで投入し、`--min_jobs` は下回りません。投入のたびにその時点の進捗が `outputs/<run>.launches` に記録されます。学習完了にも前回より進んだ step での時間制限停止にも至らなかった job は、クラッシュ・強制終了・最終評価失敗のいずれも停滞(`outputs/<run>.stalled-<投入回>`)扱いです。進捗があればカウントはリセットされるため、複数 chunk にまたがる長期 run でも `--max_attempts` 回連続で停滞したときだけ打ち切られます。待機中に手動で cancel した job にも停滞記録(`outputs/<run>.stalled-<n>`、`n` は `outputs/<run>.launches` の行数)が残るため、回数に含めない場合はそのファイルを削除してください。上位 tier の run は、下位 tier の run がすべて完了・queue 内・打ち切り済みのいずれかになったときに限り空き枠へ入ります。`launch` はいつ実行しても安全で、各 job の末尾で呼べば queue を満たし続けられる設計です。`max_train_hours` により新しい step の checkpoint を書いて自律停止した run(exit 75)は、次回の `launch` で再投入されて checkpoint から再開します。`ResearchTrainer` が重み・optimizer・schedule・乱数状態・データ位置を復元するため、CPU での再開結果は中断なしの run と bit 単位で同一です(`research/tests/test_time_limit.py` および乱数を使う run 向けの `research/tests/test_resume_randomness.py`)。GPU では `torch.compile` と bf16 kernel が bit 単位で決定的ではないため、わずかな浮動小数点差が生じます。

`python -m staticlms_research.export RUN_ROOT PAPER_DIR --name p1_grid [--runs 'p1_*']` は完了した各 run(`outputs/<run>/eval.json` があるもの)を 1 行にまとめた `PAPER_DIR/data/p1_grid.csv` を出力します。各行には入力データの形式(`token_blocks` か `text`)、構造と recipe のフラグ、および保存済み重みから集計した部位別パラメータ数(`params_input`、`params_position`、`params_body`、`params_output`、`params_trainable`、`params_frozen`、重みを残さない run では `outputs/<run>/params_by_part.json` の値)が入ります。あわせて学習トークン数・全 job 合算の学習時間と定常 `tokens/s`(`torch.compile` の warm-up にあたる各 job 最初の記録区間を除外)・最大 GPU メモリ・GPU 名・dev CE と信頼区間・全下流タスクのスコア(`outputs/<run>/downstream*.json`)・W&B の run id・Slurm の job id と commit も並ぶ形式です。

`python -m staticlms_research.analyses ANALYSIS RUN_DIR --validation_file DEV.parquet --train_blocks data/token_blocks/fineweb_000` は保存済みチェックポイントに対して推論速度・量子化・埋め込み表精度・語彙頻度の事後分析を行い、`export` が `<name>/<metric>` 列として結合する `RUN_DIR/analysis_<name>.json` を出力します。ONNX の decode step 分析で比較するグラフは 4 種類です。`fp32`、ONNX Runtime の動的量子化による出力層のみ int8 と全線形層 int8、および先頭 32 個の学習ブロックで MinMax 校正して入力スケールを固定する全線形層の静的量子化(QDQ、出力は float)を比べます。時間計測を伴う分析は warm-up 1 回のあとグラフ順を毎回反転させながら 4 回計測し、1 thread と 4 thread での中央値を記録する手順です。

- `latency`: 空の cache から 512 token の dev テキスト 1 本を復号するときの、文脈長 3 区間における token あたりおよび検証テキスト 1 byte あたりの decode 時間です。
- `prefill`: 16・64・256・511 token のプロンプトを 1 回で処理する最初のトークンまでの時間(10 回の平均)と、同じラウンドで 1 token ずつ順に入れたときの時間を比較します。
- `throughput`: バッチサイズ 1・8・32 での decode step 時間と `tokens/s` です。
- `memory`: `onnxruntime` と `numpy` だけを使う別プロセス(`staticlms_research/ort_probe.py`)で 1 グラフを動かしたときの、import 後・モデル読み込み後・バッチ 1 と 32 で 512 位置を復号した後の最大常駐メモリ、および cache(KV・畳み込み・再帰状態)と重みのバイト数です。
- `profile`: 1 step あたりのミリ秒、演算子種別ごとの kernel 時間比率、および出力層の比率です。
- `int8`: 先頭 512 個の dev ブロックをバッチ 1 で 1 位置ずつ復号したときの各グラフの dev CE(動的量子化ではバッチ内の行で入力スケールが共有されるためバッチ 1 で評価)、`fp32` からの変化量と信頼区間、および PyTorch での CE です。
- `int8_suite`: バッチ 1 の各 ONNX グラフと PyTorch で採点した学習中用の `training` 下流タスク suite です(extra `downstream` が必要)。
- `table` と `tokens`(PyTorch): `table` は固定テーブルを fp16 または行ごとの int8 で保存したときのファイルサイズと dev CE の変化を測ります。`tokens` は dev の予測対象に占める `[UNK]` の割合と `[UNK]` を除いた CE、学習データ上の頻度順位(`1-10`、`11-100`、`101-1,000`、`1,001-10,000`、それ以下)別の CE、および入力埋め込みノルムに占める static 行の寄与率を出力します。

対象外の分析(static テーブルを持たないモデルに対する `table` など)は指標を書き出しません。いずれも CPU job として実行します(厳密な定義はモジュールの docstring を参照)。`python research/tools/ladder_models.py OUT --tokenizer RUN_DIR` は、重みの値に依存しない速度・メモリ計測向けに、全サイズ・backbone・family の乱数初期化モデルを生成します。

`staticlms_research.scaling` は 8 段階のモデルサイズ(`S0`〜`S7`、head 次元 64、`d_model / n_layer = 64`)にわたる因果言語モデルのスケーリング実験グリッドを生成し、学習率のスケーリング則を fit するモジュールです。既定の `lfm2` body は LFM2 の短い畳み込みと full attention を畳み込み始まりで交互に並べ、各サイズで Llama body とパラメータ数が揃うよう FFN 幅を調整しています(設定は `config/model/lfm2/` にあり、`python -m staticlms_research.scaling configs research/config/model/lfm2` で生成)。`--body llama` は Llama body(`config/model/lm_llama.json` に `text_config_overrides`、FFN 幅 `round(8d/3)`)を選びます。`--body rwkv7` は Llama body と同数パラメータになるよう channel mix 幅を合わせた RWKV-7 body(`config/model/arch2/lm_rwkv7_<size>.json`)を選び、flash-linear-attention の kernel(`text_config_overrides` の `rwkv7_kernel=fla`)で学習する設定です。`rwkv7_kernel=fla` は recipe tag に入るため、構造探索グリッド `arch2` の family `rwkv7` とは名前が重なりません。RWKV-7 の FLOPs は step 形式の漸化式に基づき head・token あたり `head_dim^2` の積 4 回として数えます。文脈長が 512 token を超える場合、A100 80GB 上の `S7` は系列数 32 でピーク 50.6 GiB に収まる一方、64 ではメモリ不足になります。そのため全サイズ・両既定 family とも、GPU 1 枚なら 32 系列 x 4 回累積、`processes` 枚の GPU なら GPU ごとに 32 系列・累積 `128 / (32 x processes)` 回で学習する構成です。RWKV-7 で下流タスクを最初に評価する step は A100 実測コスト(`scaling.A100_SPEED`)から文脈長を問わず決まります(`S0, S2, S4, S5, S7` での `128 x 2,048` 1 step 秒数、`S0, S2, S4, S7` での `training_wide` 評価秒数、中間サイズの隣接幅べき乗補間、初期準備 80 秒)。

データ量は FineWeb の `1/8`〜`8` ファイルの 7 段階です。`staticlms tokenize` が出力した run root 配下の `data/token_blocks/fineweb_<file>` の先頭ブロックから順に読みます(学習用は `000-006` と `008` の順で小さい予算が大きい予算の厳密な先頭部分になり、`007` の先頭ブロックが dev set)。バッチは `128 x 512`(`S4`〜`S7` は micro-batch 64 x 2 回累積)、スケジュールは末尾 30% の step で 0 まで線形減衰する `warmup_stable_decay`、warmup は `min(N_trainable token, データ量の 20%)` です。`max_train_hours 3.25` のもとで、1 run あたり dev CE を 20 回・`training` 下流タスクを約 4 回評価します。

`table [--body]` は各サイズのパラメータ数と FLOP 数を表示します。`grid lr_sweep` が生成するのは、`--lr_centre x (N_trainable / 12.85M)^--lr_exponent`(既定は `3e-3` と `-0.36` で両方とも recipe tag に含まれる)を中心とするサイズ・family ごと 5 点の学習率 sweep です。最良学習率が端に張り付いたサイズには `--extend <family>:<size>:<high|low>` で既存の run 名を保ったまま外側に `sqrt(2)` 倍の点を 1 段ずつ追加できます。すべてのグリッド名には recipe の tag が入ります(body・run root 相対パスの model config・schedule に加え、初回 sweep から変更した optimizer の batch・betas・weight decay・clipping・sweep 中心・文脈長・StaticLM の入力形式)。fit 済み学習率を使うグリッド(`column`、`ablation`)には参照する学習率則の `fit_tag` も入るため、recipe や fit を更新した際に古い run を誤って再利用しません。model config は run root の中のパスにします。`fit TABLE.csv` は単一 recipe の sweep 集計表を読み、log 学習率上の放物線の頂点から各サイズの最良学習率を求めて、family ごとに `log LR*` を `log N_trainable` へ直線回帰します(recipe 列の欠落や tag・サイズ別 config・schedule・optimizer 設定・batch・データ量・データ経路の混在は拒否し、手書きの tag なし JSON は照合を省略)。fit した学習率のグリッドは、recipe tag の異なる sweep の fit を拒否します。この tag には `--warmup`、`--static_input`、`--table` も含まれます。`grid column --budget B --lr_fit FIT.json` は fit した学習率で 1 データ量分のグリッドを出力するコマンドです。`lr_sweep` と `column` はどちらも `--model_config`・`--size_overrides`(`{d}`、`{layers}`、`{heads}`、`{ffn}`)および `--schedule cosine:<下限>` または `wsd:<decay 割合>`(既定は Llama body と `wsd:0.3`)を受け取ります。

`--warmup`(既定は上の規則の `tokens`)を指定すると、全 family の warmup を固定 optimizer step 数にするか、`tokens:K`(`K` は正の整数、`tokens` は `K = 1` に相当)で `min(K x StaticLM の学習パラメータ数分の token, run 総 token の 20%)` に変更できます。指定時のみ recipe tag に入り、run 長以上の warmup や `wsd:<share>` の減衰区間と重なる設定(`warmup + round(share x steps) > steps`)はエラーです。`--static_input_lr m`(既定 1、1 以外のときのみフラグと tag に付与)は `static` family のみに `--input_lr_multiplier m` を渡し、比較用の学習可能埋め込みモデル(`twin`)には適用しません(`--static_input static` では固定行が学習パラメータを持たないため射影のみに倍率がかかる)。別入力を禁止するグリッド・`static` を含まないグリッド・`static` に `--input_lr_multipliers` 軸を付けるグリッド・`static` と比較する `init-*` や `transplant-*` や `foreign-*` を含むグリッドでは拒否されます。

`--static_input`(既定 `static_small`、他に `static`、`static_norm`)は対応グリッド(`lr_sweep`、`column`、`flagship`、`canary`、`rates`)で `static` family の入力層を切り替え、新しい recipe tag のもとで family 名 `static` を維持します。`static` では固定 256 次元行と射影のみを使って 64 次元の学習表を除き、`twin` を含む全 family の warmup と sweep 中心をその StaticLM の学習パラメータ数から計算する仕組みです(Llama body では `S0` が `4,235,608`、`S7` が `107,858,264` で、文脈長 2,048 での warmup は `static_small` の 23・418 step に対し 16・411 step)。1 要素ずつ差し替えて `static_small` と比較するグリッド(`ablation`、`objective`、`arch2`、`arch3`、および `block_grid` のブロック拡散グリッド)は、`static` が `static-norm` 等と重なって 1 要素ずつの対照が保てなくなるため別の `--static_input` や `--table` を拒否します。`--table`(既定 `8m`、他に `2m`、`32m-cut`、`32m`)は固定 commit(`scaling.TABLES`)の別テーブルへ切り替え、`table --static_input --table` でパラメータ数を集計可能です。選択できるのは `potion-base-2M`(8M と同じ 29,528 語彙・幅 64)、`potion-base-32M` の先頭 29,528 行(`potion-base-8M` と同じ token ID 順)を `potion-base-8M` の tokenizer(`--tokenizer_name_or_path`)とデータで読む `32m-cut`、および独自の 63,091 語彙 tokenizer で `config/grid/token_blocks_potion32m.json` の `data/token_blocks_potion32m/fineweb_<file>`(現在は `000-002`、不足する予算は拒否)を読む `32m` の 3 種類です。`32m` では同じ token 数で約 4% 多いテキストを含み、学習中の dev set は `007` の同じ先頭 3,000 文書(長さ 2,048 で `966` 系列、`potion-base-8M` では `1,008` 系列)になります。テーブル幅は射影、語彙数は出力層のパラメータ数に入るため学習率・warmup・tag も連動し、`potion-base-8M` 由来の専用表を使う family(`normperm`、`*_2m` 出力)は別テーブルを拒否します。`grid rates --budget B --rates S0=<学習率> S4=<学習率> ... [--lr_multipliers ...]` は fit の代わりに明示したサイズ別学習率(グリッド名に hash を付与)で実行するコマンドです(別テーブルの初回確認では `potion-base-8M` の最良学習率を使用)。異なる tokenizer 間で比較する際は、`python -m staticlms_research.characters` で事後評価対象ブロックの文字数を数え(ライブラリのブロック切り出しとの一致も検証)、`staticlms_research.export --characters COUNTS...` で対応する一意な文字数集計から `bits_per_character`(`CE x (block 長 - 1) x block 数 / (ln 2 x 採点文字数)`)と `vocab_sha256` を追加します。書き出される `tokenizer_name_or_path` フラグで `32m-cut` と `32m` も区別可能です。

どのグリッドでも最大サイズは tier 1 に配置されます。`grid flagship --lr_fit FIT.json --families F --sizes S [--gpus 1|2]` が生成するのは最長の 0.5T token 学習(文脈長 2,048・`128 x 2,048` で `1,907,349` step)です。検証用文書を除いた FineWeb クロール `config/grid/token_blocks_flagship.json`(`data/token_blocks/fineweb_flagship_<n>`)を読み、1 ノード上の GPU 1 枚または 2 枚の DDP(既定 2 枚、runner が `NPROC` プロセスで起動)で実行します。あわせて 195 時間単位のジョブと 1 時間ごとの checkpoint・進行度 `0.0226`〜`0.723` の 6 点での重みスナップショット・`90%` 時点での完全な再開用 checkpoint を設定します。

**Family。** グリッド内の各 run は `scaling.py` の `FAMILIES` で定義された family 名を持ち、入出力層(`INPUTS`、`OUTPUTS`)・固有の body や model config・自身の学習パラメータ数で参照する学習率則が定まります。既定の 2 family は StaticLM(`static`、`static_small` 入力)と比較用の学習可能埋め込みモデル(`twin`、通常の学習されるトークン埋め込み表を持つ同サイズ基準)です。対照実験用の family は設計要素を切り分けます。`trained`(`static_small_trained`)は static 行をテーブル初期値から学習し、`twin` の学習率則を使います。`factored`(`small_only_norm`)は 64 次元の学習表と射影の直後に初期 gain 0.02 の LayerNorm を置き、StaticLM の学習率則を使う family です(StaticLM より学習パラメータが `254 d` 少なく `S2` で `0.51%`、`S7` で `0.18%` の差になり、`FAMILIES['factored'].note` と export の `family_note` 列に記録)。`tied` は `learned` 入力と入出力共有の `tied` 出力を組み合わせ、`grid lr_sweep --families tied` で個別に sweep します。`normperm` は `python -m staticlms_research.stratified_table` で `potion-base-8M` の行を L2 ノルム順の等頻度 20 層内で seed 0 により入れ替えた `data/static_tables/potion-base-8M-normperm20-s0` を読む StaticLM、`static-normperm` は `--static_input static` の recipe で同じ入れ替え表を `static` 入力から読む family です(他の入力モードでは拒否)。

ablation グリッド(`grid ablation --lr_fit FIT.json`、`S2`・`0.706B`・seed `0-2`)は入力・出力・位置表現・再帰型 body の変種を網羅します。入力変種は `static-init`・`small-only`・`static-frozen`・`static-unit`・`static-norm`・`factored`、出力変種は `potion-base-2M` の行を使う `out-small64`・`out-init2m`・`out-small2m`・`out-unit2m` です。位置表現の変種は `staticlms_research.position_bodies` と `config/model/lfm2/` による RoPE なしの `lfm2-nope` と固定正弦波を加える `lfm2-sinus`、および `llama` と `llama-nope` を含みます。再帰型 body の `lstm`(`staticlms_research.recurrent_body`)は Llama body のパラメータ数に最も近い層数の pre-norm 残差 LSTM で、`S2` では `config/model/lm_lstm6.json` と `text_config_overrides` による 6 層構成とし、`tools/recurrent_step_onnx.py` で ONNX decode 1 step を検証・計測します。`gpt2_nopos` と `gpt2_sinusoidal`(`config/model/lm_gpt2_nopos.json`、`lm_gpt2_sinusoidal.json`)は GPT-2 予備実験用の body でありグリッドの family ではありません。

既定グリッドの外側に構造探索用のパイロットグリッドも用意しています。`grid arch2 --families ...`(`S2`・`0.353B`、`--static_rates` / `--twin_rates` により sweep 中心に対して StaticLM を `x1, x2, x4`、`twin` を `x0.71, x1.41, x2.83` で振り、参照として `llama`・`llama-twin`・`static`・`twin` を追加可能)は、定数状態 mixer を積む `mixer_body` と、入力直後に 1 層の残差因果畳み込みを置く `llama_frontconv`(`staticlms_research/front_conv.py`、`llama-conv4`・`llama-conv1` と各 `-twin`)を比較するグリッドです。`mixer_body` には本体 `staticlms.models.mixer_body` の `rwkv7` と、`staticlms_research/mixer_body.py` が追加する `conv`・`delta`・`mlstm` および attention と delta 則を並置する `hymba` があり、`python -m staticlms_research.scaling arch2-configs` が `config/model/arch2/` に Llama 同数パラメータの `cd`・`rwkv7`・`mlstm`・`hymba` と各 `-twin` を出力します。推論・学習時間の計測には `tools/mixer_step_onnx.py`(`--length` 指定可、GPT-2・Llama・LFM2 の ONNX 出力と交互計測)と `tools/train_step_time.py` を使います。`grid arch3 --families ...`(`S2`・`0.353B`、`static` と `twin` を参照として StaticLM を `x0.5, x0.71`、`twin` を `x0.71` で評価)が比較するのは、`static_small` に各位置終端のハッシュ化 bigram・trigram 表(`input_variants.NgramInput`、`262,139 x 32` が 2 表)を学習または乱数固定で連結する `ngram-learned`・`ngram-frozen`(`static_small_ngram` / `_frozen`)と、Llama body の層を 2 回繰り返す `llama_loop`(`loop_body.py`、`llama-loop2`・`llama-loop2-twin` および重み非共有 8 層の対照 `llama-deep2`)です。decode step の検証・計測は `tools/arch3_step_onnx.py` で行います。

`grid column` には `--families`、`--sizes` と、指定時のみ run 名へ入る感度確認用の軸として `--lr_multipliers`(`lr`、fit 学習率の `x0.5`〜`x2` 倍)、`--input_lr_multipliers`(`inlr`、`input_lr_multiplier`)、`--data_seeds`(`data`、重み初期化の `seed` と独立にバッチ順序を変える `data_seed` で、未指定時は `--seed n --data_seed n` として同じ `seed` を共有)を渡せます。`grid canary --families ...` は各 family の `S2`・`0.706B` 設定を 300 step(`--steps`)に短縮し sweep 中心の学習率で動作確認するコマンドです。export の `family`、`family_note`、`config_overrides`、`config_name`、`static_model_name_or_path`、`output_static_model_name_or_path`、`input_lr_multiplier` 列と run 名中の `_d<n>_` ラベルで全 family と確認軸を識別できます。`--static_model_name_or_path` を持つ run には既定の potion テーブル指定を重複付与しない runner が必要です。

**StaticLM の初期値と層移植。** 初期値・層移植の family 群は `--static_input static` の StaticLM に対して学習開始時の状態だけを変え、フラグと学習率は StaticLM と同一にします(`rate_at='static'` により、自身のパラメータ数ではなく StaticLM の学習パラメータ数に対する学習率則を使用)。`init-table`(`static_init`、static テーブルを学習可能な表へコピーし、射影と body は同一 seed の StaticLM と同じ初期値から始めて学習パラメータが `29,528 x 256` 増加)とその対照である `init-random`(表の初期値だけを `--static_table_random_seed 0` の専用の乱数列から生成した行ノルム中央値 1 のガウス乱数行に置換)は埋め込み表の初期値を比較する family です。`transplant-frozen` と `transplant-trained` は保存済み run から入力射影と body 第 1 層を移植し、上位層を初期値から学習します(`grid column --donor DIR --sizes S` は run root 相対パス・単一サイズ・donor 系 family 専用でグリッド名に `_from<16 進 6 桁>` を付与し、学習引数 `--transplant_from DIR` を扱う `staticlms_research/transplant.py` は tensor 形状・入力形式・kernel 以外の body 設定・static テーブルが異なる donor を拒否)。`foreign-frozen` と `foreign-trained` は同じ語彙で学習した比較用の学習可能埋め込みモデル(`twin`)の donor から body 第 1 層だけを移植し(`--transplant_layer_only true`)、乱数初期化した射影に static 行をその層の入力空間へ写させる構成です(donor の body 設定と tensor のみ照合し、入力層と表は読まない)。`--freeze_transplant true` を付けると移植した層を optimizer から外しますが、保存された重みから集計する export の `params_trainable` には含まれます。これらの family を含むグリッドには `--static_input static` が必要で、`--table` の指定にも StaticLM と同様に従います(学習表は選択・切り詰め後の表をコピーし、`transplant-*` の donor も同じ表を使うものに限る)。

## FLA カーネルで学習する RWKV-7

`staticlms.models.mixer_body` の `rwkv7` mixer は既定ではブロック全体の漸化式を素の float32 PyTorch 実装 `dplr_chunked` で計算します。専用 kernel のビルドは不要ですが、文脈長 2,048 トークンでは学習 1 step に Llama body の数倍の時間がかかります。body の `text_config` に `rwkv7_kernel: fla` を設定すると(または `--text_config_overrides rwkv7_kernel=fla`)、CUDA 上では flash-linear-attention の chunk 型 Triton kernel `chunk_rwkv7` に切り替わる仕組みです。autocast 下では入力が bf16・decay が float32・chunk 幅が FLA 既定の 16 で動作します(FLA 自身の RWKV-7 層が使う chunk 幅 64 は A100 で 5.8 倍低速でした)。利用には extra `fla`(`fla-core>=0.6.0,<0.7`)が必要で、未導入のまま CUDA で forward を呼ぶとパッケージ名を示す `ImportError` が送出されます。設定は `config.json` に記録される一方、CPU 実行・1 step ずつの decode・ONNX エクスポートでは常に同じ漸化式の素の実装を使うため、`fla` で学習したモデルも FLA なしの CPU 環境でそのまま読み込み・評価・エクスポートが可能です。既存の config と挙動を変えないよう既定値は `dplr_chunked` のままにしています。A100 80GB 1 枚での `S2`・`128 x 2,048` トークンのコンパイル済み学習 1 step は、`dplr_chunked` の 1,688 ms に対し `fla` では 385.6 ms でした(Llama body は 232.6 ms)。検証テストは系列長 10 と 133 の 2 段階で、符号や chunk 境界の不具合を検出する float32 漸化式単体の比較(相対誤差 `2e-3` 未満)と、3 層 body の bf16 autocast 下での eager・`torch.compile` 両モードの logits・勾配比較(logits と勾配の中央値が、素の実装の入力を bf16 に丸めたときの変化量の 2 倍未満に収まることを確認)を行います。CUDA と FLA がない環境では自動 skip の対象です。学習 1 step 全体の所要時間は `tools/train_step_time.py`(`--batch`、`--block`、`--no_compile`)で計測できます。

## ブロック生成

1 回のネットワーク呼び出しで複数トークンを生成するブロック拡散(BD3-LM)の研究用モジュール群です。`staticlms_research/block_diffusion.py` は `StaticLMForCausalLM` をブロック拡散 denoiser として学習します。研究用学習で `--block_diffusion_size L` を指定すると次トークン予測から切り替わり、`--block_diffusion_rates LOW HIGH` でマスク率の範囲が決まります(既定は `L = 4` と `16` が BD3-LM の値、それ以外は `0 1`)。dev loss は 1 トークンあたりの変分上界(nats)になり、`config.json` には `L` とマスクトークンを記録する仕様です。`--init_from DIR` を渡せば保存済みチェックポイントの重みから学習を開始できます。`block_sampler.py` は float64 の厳密なサンプラー・確定規則・ブロックデコーダを PyTorch と ONNX(`export_onnx_model(..., scores='chosen')`)の両方で実装しています。スケーリング実験と同じ学習 recipe に基づくパイロット・本実験グリッドの生成は `block_grid.py`(`grid --help`、`list`)、プロンプト切り出し・生成・採点は `gen_eval.py`、テスト上界の計算と lm-evaluation-harness 用モデルアダプタは `block_likelihood.py`、実グラフでの呼び出し・生成速度計測は `tools/p3_cpu_bench.py`(ブロック拡散の CPU ベンチマークスクリプト)が担う構成です。

`gen_eval score --postprocess module:function` を指定すると、外部判定モデルと MAUVE に渡すテキストへ関数 `f(prompt, continuation) -> str`(自作関数または同梱の `staticlms.truecasing:restore_case`、`staticlms serve --postprocess` と同じ形式で読み込み)を適用します。事前検証として dev 文書の参照文 100 件(プロンプト 64 token・続き 256 token・CPU 1 回実行)で生成ガイドの規則ベースで文頭を大文字にする関数を試しました。その結果、人間が書いた参照文に対する GPT-2 Large の平均 NLL(続きの判定モデル 1 token あたり)は関数なしの小文字文の 3.2375 に対し、続きのみ処理すると 3.2903(`+0.053`、95% 区間 `+0.040`〜`+0.065`)、プロンプトと続きの両方を処理すると 3.2804(`+0.043`、`+0.031`〜`+0.055`)へ悪化しています(続き 1 文字あたりでは `+0.0114` と `+0.0090` nats、`gen_eval.texts` と `judge_nll` を呼ぶ検証スクリプトで測定)。そのため、効果のある関数が測定で示されるまでは `--postprocess` を付けずに採点します。統計モデルで大文字を戻す `staticlms.truecasing:restore_case` も同じ方法で指定できますが、GPT-2 Large での測定は行っていません。関数を指定した場合、判定モデルは上の 2 通りのうち平均 NLL が低かった `f('', prompt)` に続けて `f(prompt, continuation)` を読み(両者の差 `0.010` 自体は未検定)、MAUVE はサンプルと参照文の双方で処理後の続きを読みます。一方、同系列モデルでの NLL・エントロピー・`seq-rep-4`・`distinct-n` は token ID 列から計算するため変わりません。出力 JSON には `"postprocess": {"function": "module:function", "judge_prompt": "postprocess('', prompt)"}` が記録され、未指定時はこのキー自体が出力されず従来と byte 単位で一致します。クライアントの入力文字列をそのまま受け取る `staticlms serve` と異なり、ここでは小文字化済み token block から復号したプロンプトを `prompt` に渡します。大文字を含む原文が存在しないためです。また、関数ありのスコアは関数なしや別関数のスコアとは比較できません。

## DeepSpeed AutoTP

学習エントリポイントは DeepSpeed AutoTP(Tensor Parallel)にも対応しており、同じ batch を読む GPU グループ間で各層の重みを分割します。動作確認済みは `model_type: rescan` のみで、他のモデルではエラーになります。DDP と ZeRO([docs/ja/guides/distributed.md](../docs/ja/guides/distributed.md) を参照)はモデル種別を問いません。AutoTP では同一 Tensor Parallel グループ内の全 rank が同じ batch を読み、Trainer は全プロセスで単一のグループを作るため、`global_batch_size` を割るデータ並列プロセス数は 1 です(`autotp_size` は `WORLD_SIZE` と一致させます)。

| | 分けるもの | 使う場面 |
|---|---|---|
| DDP | batch。各 GPU がモデル全体と optimizer の状態を持つ | モデルが GPU 1 枚に載るとき。まずはこれ |
| DeepSpeed ZeRO-1 / 2 | batch に加えて、optimizer の状態(1)と勾配(2) | optimizer の状態が載らないとき |
| DeepSpeed AutoTP | 各層の重み。グループ内の GPU は同じ batch を読む | GPU あたりの batch を小さくしても 1 step が遅く、モデルが分割できる幅を持つとき |

デコーダでは測定したすべての条件で、層を分割するより batch を分割するほうが高速でした([実測](#実測) を参照)。ただし実行エンジンと精度設定が揃った比較は DeepSpeed 上の GPU 2 枚構成 1 組のみで、ZeRO-1 が 0.0297 s/step、語彙分割ありの AutoTP が 0.0400 s/step でした。他の AutoTP 比較は Trainer の DDP が相手のため、DeepSpeed と Trainer のエンジン差も含まれています。測定中で最速だったのは DDP と `torch_compile` の組み合わせです(GPU 4 枚で GPU 1 枚の 3.0 倍)。1 step の大半を出力層が占めるため AutoTP で速度が上がるのは語彙方向に分割したときだけであり、AutoTP が適するのはモデルが GPU 1 枚に収まらなくなった場合です。

```bash
PYTHONPATH=research torchrun --standalone --nproc_per_node=2 -m staticlms_research.train \
    research/config/train/distributed.yaml --deepspeed research/config/train/ds_config/ds_zero0_tp.json
```

`research/config/train/ds_config/ds_zero0_tp.json` は `partition_config` を使って各 Transformer ブロックを `tensor_parallel.autotp_size` 枚の GPU に分割します。

| パラメータ | 分け方 | 効果 |
|---|---|---|
| `backbone.layers.*.attn.qkv.weight` | column、`shape: [3, -1]` | 各 rank が、まとまった head の q、k、v の行を受け持つ |
| `backbone.layers.*.attn.out.weight` | row | 各 rank の部分出力をグループで足し合わせる |
| `backbone.layers.*.mlp.0.weight` | column | 各 rank が 4H の中間ユニットの一部を受け持つ |
| `backbone.layers.*.mlp.2.weight` | row | 各 rank の部分出力をグループで足し合わせる |

`vocab_parallel_lm_head: true` は出力層を語彙方向に分割し、logits 全体を集約せず語彙断片から直接 loss を計算します(DeepSpeed の分散 cross-entropy)。`vocab_parallel_embedding: true` も同様に入力トークン埋め込みを分割します。この 2 つのフラグを外すと出力層と埋め込みは各 rank が全体を保持し、それ以外の層(conditioning、位置埋め込み、LayerNorm)も常に各 rank が全体を保持します。

この仕組みに合わせるため、デコーダは AutoTP の規約に従っています。出力層は `lm_head` という名前の `nn.Linear` とし、モデルの `loss_function` hook 経由で計算する loss を AutoTP が語彙並列 loss に置き換えます。attention の head 数は入力幅ではなく qkv の出力次元から逆算します(AutoTP では各 rank の qkv が担当 head 分しか出力しないため)。また AutoTP の保存処理(DeepSpeed 0.20.2 の `_replace_module_consolidated_state_dict`)は buffer を集約せずパラメータのみを集めるため、保存済みモデルからテーブルが欠落しないよう静的テーブルを固定パラメータにしました。いずれも state dict のキー名や計算結果は変えないため、以前のバージョンで保存したモデルもそのまま読み込め、`research/tools/check_prelim_parity.py` も試作コードと 1e-5 以内で一致します。

### 制約

- AutoTP は各 rank に整数個の attention head を割り当てるため、`num_attention_heads` が `autotp_size` で割り切れる必要があります(割り切れないとエラー)。4 head なら最大 4 分割です。
- AutoTP には Transformer 層が必要です。`gru` と `lstm` の backbone や `num_hidden_layers: 0` はエラーになります。
- AutoTP には `zero_optimization.stage3_gather_16bit_weights_on_model_save: true` が必要で、未指定だと Trainer が重みを保存できないためエラーにします。`output_dir` 直下に保存されたモデルは統合済みのため GPU 1 枚で読み込めます。
- Trainer の AutoTP は全プロセスで 1 つの Tensor Parallel グループを作って同じ batch を配るため、データ並列とは併用できません。`autotp_size` はプロセス数と一致させる必要があり、異なるとエラーになります(`research/config/train/ds_config/ds_zero0_tp.json` は GPU 2 枚用)。また DeepSpeed の checkpoint を異なる `autotp_size` や GPU 枚数で再開することは DeepSpeed 側で非推奨とされているため、同じ構成で再開してください。
- StaticLMs の `num_input_tokens_seen`、`tokens_per_second`、`samples_per_second` は AutoTP の全 rank が共有する batch を 1 回だけ数えます。一方 `include_num_input_tokens_seen` を有効にすると、Trainer 標準の `num_input_tokens_seen` と `train_tokens_per_second` は各 rank の batch を合算するため `autotp_size` 倍の値になります([training.md](../docs/ja/guides/training.md#トークン数) を参照)。`optimizer/*` の統計も各プロセスが保持するパラメータ分のみの値です。

### 実測

測定環境はすべて 1 ノード上の NVIDIA A100-SXM4-40GB(DeepSpeed 0.20.2、torch 2.15.0、transformers 5.24.1)です。学習条件には `research/config/train/distributed.yaml` の既定設定(Transformer 1 層・hidden 256・residual 条件づけ・32 トークン窓・`global_batch_size: 1024`・10,000 step・当時の設定だった cosine decay の WSD)と accelerate 既定の `dispatch_batches: true` を使いました。現在の WSD 設定は線形 decay に変わっています([training.md](../docs/ja/guides/training.md#学習率の-scheduler) を参照、精度設定は [この実測の精度](#この実測の精度) を参照)。dev CE は `datasets` パイプライン移行前のトークンファイル `valid.bin` の先頭 4,000 窓に対する `staticlms eval` の値です。この 4,000 窓は [training.md](../docs/ja/guides/training.md#データ) に記載した端数処理の差を除けば、`add_special_tokens: false` での WikiText-103 validation split の先頭 4,000 ブロックに対応します。step 時間と `tokens/s` は最初の記録区間を除いたログ区間の `seconds_per_step` と `tokens_per_second` の平均、最大メモリは rank 0 の `max_memory_allocated`、学習時間は Trainer の `train_runtime` です。各構成 1 回ずつの計測で他ジョブとノードを共有していたため、数 % の差は誤差範囲とみなせます。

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

dev CE はいずれも GPU 1 枚の run と 0.002 以内、初期バージョンの StaticLMs で同じ設定を学習した 2.1868 とも 0.004 以内で一致しており、batch や層の分割で学習結果は変わりません。

#### この実測の精度

すべての run で重み・static 埋め込み表・optimizer 状態は float32 で保持し、行列積を `torch.autocast` 下の bfloat16 で実行しました。DeepSpeed 独自の `bf16` モードは使っていません。autocast の有効化経路は次の 2 通りです。

- **Trainer の `bf16`**(GPU 1 枚と DDP の行): `research/config/train/distributed.yaml` の `bf16: true` を使います。DDP は float32 の勾配を all-reduce します。
- **DeepSpeed の `torch_autocast`**(AutoTP と ZeRO-1 の行): `--bf16 False` を渡し、DeepSpeed 設定側で `"bf16": {"enabled": false}` と `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}` を有効にします(測定当時のサンプル設定と同じ形、[docs/ja/guides/distributed.md](../docs/ja/guides/distributed.md#deepspeed) を参照)。ZeRO 使用時は DeepSpeed 0.20.2 が `nn.Linear` 重みの勾配を bfloat16 で集約します。今回の AutoTP では全 rank が同じ batch を読むため勾配通信自体が発生しません。

したがって forward と backward の autocast 条件は両グループで共通ですが、グループ間を比較する際は分割方式のほかに step の実行エンジン(DeepSpeed か Trainer DDP か)と、ZeRO-1 対 DDP では勾配通信の精度も異なります。分割方式単独の差を見るには同一グループ内で比較してください。グループ間の差にはこれら 3 要因のいずれも影響している可能性があります。

#### 1 step の内訳

GPU 1 枚・同一モデル・同一 batch・bfloat16 autocast の条件で、warm-up 50 step 後の 200 step を処理の重なりなしで CUDA event により計測した 1 step あたりの所要時間(ミリ秒)です。

| 部分 | 1 層、hidden 256 | 8 層、hidden 256 | 8 層、hidden 1024 |
|---|---|---|---|
| データ(次の batch を待つ時間) | 0.5 | 0.5 | 0.5 |
| forward: 埋め込みと Transformer | 1.9 | 9.3 | 46.2 |
| forward: 出力層と loss | 17.3 | 17.2 | 22.4 |
| backward: 出力層と loss | 23.4 | 23.4 | 34.0 |
| backward: それ以外 | 3.5 | 23.6 | 112.5 |
| optimizer(clip と AdamW) | 0.6 | 0.7 | 4.9 |
| 合計(データを除く) | 46.8 | 74.3 | 220.0 |

1 層モデルでは出力層(32,768 位置 x 29,528 クラス)と loss が 1 step の 87% を占めており、データ読み込みはボトルネックではありません。

#### 層を深く・幅を広くした場合

1,000 step で速度のみを測定した結果です(s/step、括弧内は同一モデルの GPU 1 枚に対する速度比)。上の表と同様、GPU 1 枚と DDP は Trainer の `bf16`、AutoTP は DeepSpeed の `torch_autocast` を使っています。

| モデル | GPU 1 枚 | DDP 2 | DDP 4 | AutoTP 2、語彙あり | AutoTP 4、語彙あり | AutoTP 2、語彙なし | AutoTP 4、語彙なし |
|---|---|---|---|---|---|---|---|
| 8 層、hidden 256、4 head | 0.0821 | 0.0607 (1.35) | 0.0522 (1.57) | 0.0750 (1.09) | 0.0602 (1.36) | 0.0857 (0.96) | 0.0806 (1.02) |
| 8 層、hidden 1024、16 head | 0.2264 | 0.1300 (1.74) | 0.0797 (2.84) | 0.2006 (1.13) | 0.1435 (1.58) | 0.2130 (1.06) | 0.1769 (1.28) |

ここでも DDP が最速です。AutoTP は隠れ層幅が広がるほど改善しますが、hidden 1024 でも DDP には届きません。このサイズでは DeepSpeed のデータ並列を測っていないため、差には実行エンジンの違いも含まれます。

#### 速くならなかった構成と、その見立て

- **語彙方向の分割なしの AutoTP**(実測で GPU 2 枚・4 枚とも 1.05 倍、最大メモリも GPU 1 枚と同等): 全 rank が step の大半を占める出力層と loss を batch 全体に対して計算するため、Transformer 層だけを分割しても短縮幅はごくわずかです。
- **語彙方向の分割ありの AutoTP が DDP より遅い**(AutoTP 下の profile は未取得で、1 step 内訳からの推論): AutoTP では各 rank が埋め込み・conditioning・LayerNorm を batch 全体に対して計算し、さらに分割層と語彙並列 loss ごとに forward・backward で activation の all-reduce が発生します。一方 DDP は全計算を分割し、通信も 1 step に 1 回だけです。同一エンジン・同一精度設定の ZeRO-1 と比べても AutoTP は遅いため(GPU 2 枚で 0.0400 対 0.0297 s/step)、GPU 2 枚での差はエンジン差だけでは説明できません。GPU 4 枚と多層モデルでは Trainer の DDP とのみ比較しています。
- **DDP が線形に伸びない**(GPU 4 枚で 2.38 倍、原因は未計測): GPU あたりの batch が小さくなっても減らない固定費があるためと推定されます。たとえば Trainer の step オーバーヘッド(上の単純ループ 46.8 ms に対し Trainer は 52.7 ms)や勾配の all-reduce です。
- **ZeRO-1 が DDP より速い**(1 回の実測で 0.0297 対 0.0329 s/step、原因は未計測): この 2 本は optimizer 状態の分割有無だけでなく実行エンジンと勾配通信精度も異なるため要因が交絡しています。勾配を bfloat16 で集約して通信量が DDP の float32 all-reduce の半分で済むことと、各 rank が optimizer 状態の半分だけを更新することが寄与していると推定されます。
- **torch.compile**(実測で 1.73 倍、最大メモリが 11.39 GiB から 5.98 GiB に減少): コンパイルにより logits の float32 キャストと cross-entropy が融合され、step の大半を占める 32,768 x 29,528 の float32 logits のメモリ書き出しが省かれるためと推論されます。

GPU 4 枚や多層モデルにおける同一エンジン上での AutoTP 対データ並列(同じ `torch_autocast` 設定の ZeRO-1 など)、および勾配通信精度を揃えた DDP 対 ZeRO-1 は未計測です。

## ストリームでの `dispatch_batches`

`dispatch_batches` は、`streaming: true` のような iterable dataset を accelerate が複数プロセスへどう配分するかを切り替えます([docs/ja/guides/distributed.md](../docs/ja/guides/distributed.md#データの読み込み) を参照)。iterable dataset での accelerate 既定値である `true` では rank 0 が全 rank 分のブロックを読んでスライスを配布し、`false` では各 rank がストリーム全体を読みながら担当スライスだけを残します。下の対比較すべてで `false` のほうが速かったため、`examples/config/train/lm_static_distributed.yaml` では `false` を設定しています。

以下の計測は [実測](#実測) とは別の実験です。ReScan デコーダの既定設定(`research/config/train/distributed.yaml`)を 1 ノード上の GPU 2 枚・4 枚の DDP で 1,000 step 学習し、`datasets` パイプライン移行前の無限窓ストリーム(`streaming` と同じ iterable dataset)を読み込みました。両設定を交互に 4 回ずつ実行しています(使用した GPU 型番とソフトウェアのバージョンは記録に残っていません)。step 時間(s/step)は次のとおりです。

| GPU | `true`(rank 0 が読む)の s/step | `false`(各 rank が読む)の s/step |
|---|---|---|
| 2 | 0.0333、0.0342、0.0355、0.0352(平均 0.0346) | 0.0320、0.0322、0.0324、0.0339(平均 0.0326) |
| 4 | 0.0215、0.0240、0.0231、0.0228(平均 0.0228) | 0.0208、0.0216、0.0224、0.0224(平均 0.0218) |

窓の読み込み自体は data loader worker が担う軽い処理です(GPU 1 枚で 1 step あたり 0.5 ms)。`true` が遅くなる理由(profile 未取得の推論)は、毎 step で rank 0 からのバッチ構造(`broadcast_object_list`)とバッチ本体の転送待ちが入るためと考えられます。ただし先行して GPU 2 枚で 200 step だけ動かした短時間テストでは逆の順序(0.0332 対 0.0346 s/step、ログ区間 3 つ)だったため、差は小さいものです。なお [実測](#実測) の 10,000 step DDP run は accelerate 既定の `true` で実行しています。

## 拡張

### 条件づけの追加

1. `research/staticlms_research/rescan/conditioning.py` の `Conditioning` に列挙値を追加します(例: `GATED = 'gated'`)。
2. `__init__(self, embedding_size, hidden_size)` と `forward(self, sentence_embedding, target_rows) -> (B, T, H)` を持つ `nn.Module` を実装します。位置 `t` で参照してよいのは `target_rows[:, :t]` のみです。
3. `CONDITIONINGS` に登録します。
4. テストを追加します。`test_logits_do_not_depend_on_later_tokens` は `Conditioning` で parametrize されているため新しい列挙値も自動で検査されます。あわせて出力ベクトルの値を検証するテストを書きます。

enum に名前を追加すれば、`ReScanConfig` でそのまま指定できるようになります。

### backbone の追加

1. `research/staticlms_research/backbones.py` の `Backbone` に列挙値を追加します。
2. `(hidden_size, num_hidden_layers, num_attention_heads, max_position_embeddings)` を受け取り、`forward` で `(B, T, H)` を因果的に `(B, T, H)` へ写す `nn.Module` を実装します。
3. `BACKBONES` に登録します。1 つのクラスで複数の名前を扱う場合は、`RecurrentBackbone` が `gru` と `lstm` で行っているように `functools.partial` を使います。
4. `nn.Linear`、`nn.Embedding`、`nn.LayerNorm`、`nn.GRU`、`nn.LSTM` 以外のモジュールを使う場合は、`from_pretrained` が未読み込みの重みを初期化できるよう `ExperimentalPreTrainedModel._init_weights`(`research/staticlms_research/base.py`)を拡張します。
5. `activation_checkpointing` に対応させる場合は、反復する各層を `transformers.modeling_layers.GradientCheckpointingLayer` のサブクラスにし、`TransformerLayer` と同じく hidden states を位置引数で渡します。対応層を持たない backbone は `activation_checkpointing` を拒否します。

### 学習率スケジューラの追加

transformers 標準の scheduler は `lr_scheduler_type` でそのまま選べます。独自のスケジューラを追加する手順は次のとおりです。

1. `research/staticlms_research/schedulers.py` に `get_<name>_schedule(optimizer, num_warmup_steps, num_training_steps) -> LambdaLR` を実装します。
2. `CUSTOM_SCHEDULERS` に登録します。
3. `custom_lr_scheduler: <name>` で指定します。独自スケジューラは `lr_scheduler_kwargs` を受け取らないため、設定違いは別名で登録します。

### 入れていないもの

予備実験ではこれらのモデルより広い構成を試しましたが、以下の要素は意図して省いています。必要になった場合は上の registry から追加してください。

- デコーダで順序付き和を 2 本目の目標ベクトルにする構成(`sd.py` の `target co`): 追加ベクトルを受け取る条件づけとして実装できます。`SpanLM` には実装済みで(`target: content_order`)、`plan: oracle` かつ `max_position_embeddings` を `span_length` と等しくすれば試作の `--target co` 文ベクトル実験と一致します。
- seq2seq デコーダや、平均・L2 正規化など別形式の文ベクトル: 条件づけ、または `z` を作る前処理として追加できます。
- 学習時のデコーダ文ベクトルへのノイズ注入: `forward` はすでに `noise_std` 引数を持つため、学習設定から渡すだけで対応できます。`SpanLM` では正解区間ベクトルに対して `plan_noise` として実装済みです。
