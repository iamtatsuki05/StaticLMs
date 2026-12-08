# 複数 GPU での学習

StaticLMs は複数 GPU での学習に Trainer とその integration をそのまま使います。DDP は `torchrun` か `accelerate launch`、DeepSpeed の ZeRO は `TrainingArguments.deepspeed`、モデルのコンパイルは `torch_compile` で有効にします。Tensor Parallel には transformers の plan を使い、`parallelism_config.tp_size` で指定してください([Tensor Parallel](#tensor-parallel)を参照)。StaticLMs 側では `global_batch_size` のキー、StaticLM のモデル用の分割 plan、意図せず挙動が変わる設定を起動時に止める検査を用意しています。DeepSpeed AutoTP(`tensor_parallel.autotp_size` が 1 以外)は StaticLMs では受け付けません。AutoTP は `research/` 配下の研究用コードでのみ使っています([research/README_JA.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README_JA.md#deepspeed-autotp)を参照)。

## 全体の batch を固定して GPU を増やす

critical batch size を超えると、batch を大きくしても収束までに必要な step 数は減らなくなります。batch を広げずに GPU を増やして学習を速くするには、全プロセス合計での optimizer 1 step あたりのブロック数を固定し、各 GPU に均等に分担させます。

```yaml
global_batch_size: 1024          # per_device_train_batch_size の代わり
gradient_accumulation_steps: 1
```

StaticLMs は `per_device_train_batch_size = global_batch_size / (データ並列のプロセス数 x gradient_accumulation_steps)` を計算します。GPU 1 枚なら 1,024、2 枚なら 512、4 枚なら 256 です。割り切れない場合や、`per_device_train_batch_size` も指定した場合はエラーになります。CLI は値が既定の 8 でも 2 つの併用を拒否します。Python から `StaticLMTrainingArguments` を作る場合は、既定値の 8 以外を指定したときだけエラーになります。`examples/config/train/lm_static_distributed.yaml` は `lm_static.yaml` を `global_batch_size: 64` に変えた設定です。

データ並列のプロセス数とは別々の batch を読むプロセスの数で、StaticLMs は環境変数 `WORLD_SIZE` から取得します。`torchrun`、`accelerate launch`、`deepspeed` の各 launcher は全プロセスにこの変数を設定します(launcher なしで `staticlms train` を実行したときは 1 プロセスです)。Trainer の作成後には Trainer 側の全体 batch(`get_total_train_batch_size`)が `global_batch_size` と一致するかも検査します。1 つのプロセスから複数の GPU が見える状態で起動すると、Trainer がモデルを `nn.DataParallel` で包むため、この検査でエラーになります。

optimizer の 1 step あたりのトークン数は `global_batch_size x block_size` で決まり、同梱の設定では GPU の枚数にかかわらず 32,768 です。

## 起動

GPU 1 枚につき 1 プロセスを起動してください。

```bash
torchrun --standalone --nproc_per_node=4 --no-python staticlms train examples/config/train/lm_static_distributed.yaml
accelerate launch --num_processes=4 --no_python staticlms train examples/config/train/lm_static_distributed.yaml
```

`--no-python`(accelerate では `--no_python`)を付けると、`staticlms train` コマンド自体を直接起動できます(Python の script ファイルを渡す形式ではありません)。

## データの読み込み

ノード内ではまず rank 0 がテキストをトークン化して `datasets` のキャッシュに書き込み(`main_process_first`)、残りの rank はそのキャッシュを開きます。全 rank が同じブロック集合を参照する仕組みです([training.md](training.md#データ)を参照)。通常の学習データは map-style の dataset です。accelerate が seed つきで 1 回シャッフルしたブロック列を分割し、各 rank は毎 batch で自分の担当分だけを読みます。一方 `streaming: true` では 1 本の iterable な列になるため、複数プロセスへの配り方を `accelerator_config.dispatch_batches` で選びます。

- `true`(iterable dataset での accelerate の既定): rank 0 が全 rank 分のブロックを読み、各 rank に担当分を配る。
- `false`: 各 rank が `IterableDatasetShard` で列全体を読み、自分の担当分だけを残す。

どちらの方式でも各 rank には重複なく別々のブロックが渡ります。2 プロセスでの実行を 1 プロセスの実行と突き合わせるテストで、ブロックの割り当てと loss の履歴が一致することを確認済みです。map-style の dataset では accelerate の既定が `false` であり、`examples/config/train/lm_static_distributed.yaml` は `streaming` 使用時も `false` に揃えています。`research/` の研究用 ReScan デコーダで両設定を交互に測定した run では、ストリーム読み込み時に `false` のほうが 1 step あたり 4〜6% 高速でした。それ以前の短い run では逆の順序でした(測定条件は [research/README_JA.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README_JA.md#ストリームでの-dispatch_batches) を参照)。

## DDP と ZeRO の使い分け

| 方式 | GPU 間で分割するもの | 選ぶ目安 |
|---|---|---|
| DDP | batch のみ。各 GPU がモデル全体と optimizer の状態を保持 | モデルと optimizer が GPU 1 枚に収まるとき(基本の選択肢) |
| DeepSpeed ZeRO-1 / 2 | batch に加え、optimizer の状態(1)と勾配(2) | optimizer の状態が GPU 1 枚に収まらないとき |

このリポジトリでは StaticLMs 本体のモデルについて複数 GPU での速度をまだ測定していません。複数 GPU の実測値は [research/README_JA.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README_JA.md#実測) にまとめてあります。1 step の大半を出力層が占める研究用の ReScan デコーダで、DDP・ZeRO-1・AutoTP・`torch_compile` を比較したものです。採用する前に手元のモデルと機材で測定してください。

## Tensor Parallel

全体の batch を固定したまま DDP のプロセス数を増やすと、GPU 1 枚あたりの batch が小さくなったところで速度が頭打ちになります。Tensor Parallel は各層を分割する方式で、グループ内の全プロセスが同じ batch を読み、attention と feed-forward の各層を分担して計算します。Trainer の `parallelism_config`(accelerate の `ParallelismConfig`)にプロセス数と等しい `tp_size` を設定してください。

```yaml
parallelism_config:
  tp_size: 2
global_batch_size: 64
```

```bash
torchrun --standalone --nproc_per_node=2 --no-python staticlms train path/to/tensor_parallel.yaml
```

モデルの構築後、`staticlms.tensor_parallel.shard_model` が `BODY_PLANS` の定義に従って各層を分割します。

| 部分 | 分け方 |
|---|---|
| attention(`llama`、`lfm2`) | query・key・value の射影は head 単位、出力の射影は入力次元で分割。`lfm2` の head ごとの query・key の norm は分割せず、勾配をグループ内で合算 |
| feed-forward | gate と up の射影は列、down の射影は行で分割 |
| `lfm2` の短い畳み込み | 入力射影の B・C・x の各部分と畳み込みチャネルを分割し、出力射影は行で分割 |
| `learned` の出力層とその loss | 語彙方向に分割。loss は logits を集約せず分割したまま softmax を計算 |
| ほか(入力層、norm、rotary の表、ほかの出力層) | 全プロセスが全体を保持 |

学習結果は同じ `global_batch_size` で 1 プロセス実行した場合と丸め誤差の範囲で一致します。テストでは 2 種類の本体と分割あり・なしの出力層に対し、勾配累積・clipping・評価を有効にして CPU の 1 プロセスと 2 プロセスを比較しています。loss・勾配の norm・optimizer の統計・トークン数・保存した重みが一致することを確認済みです。保存されるモデルは分割のない通常の形式になるため、1 プロセスでそのまま読み込めます。

次の制約を満たさない設定はすべて起動時にエラーになります。

- モデルが `StaticLMForCausalLM` かつ Transformer が `llama` または `lfm2` であり、attention の head 数と key/value の head 数(`lfm2` では hidden size も)が `tp_size` で割り切れること。
- `tp_size` がプロセス数と一致すること。1 つのグループで 1 つの batch を読む構成のみ対応しており、データ並列との併用はできません(`dp_replicate_size`、`dp_shard_size`、`cp_size`、`sp_size` は 1 のままにします)。
- `use_muon`(Muon は重み行列全体を直交化するため)、`deepspeed`、`torch_compile`(分割モデルでは未検証)とは併用できません。accelerate 1.12 以降が必要です。
- 途中からの再開はできません。transformers は分割した重みを保存できても、分割したモデルへ読み戻せないためです。`save_strategy: 'no'` にするか、重みのみ保存する `save_only_model: true` を使ってください。`resume_from_checkpoint` はエラーになります。
- `learned` の出力層を使う場合、すべてのプロセスが少なくとも 1 行を持てるだけの `vocab_size` が必要です。
- 学習専用です。分割されたモデルは各プロセス担当分の logits しか返さないため、生成と評価には保存後のモデルを使ってください。

accelerate が `parallelism_config` を受け付けるのは GPU 実行時のみで、CPU プロセスでは accelerate 側のエラーになります。

GPU での実測は NVIDIA RTX PRO 6000 Blackwell 2 枚を積んだ 1 ノード(2 プロセス)で行いました。幅 384・6 層の `lfm2` 本体を使い、全体 batch 128(512 トークンのブロック)、bf16、120 step で 2 回測定しています。コンパイルなしでは Tensor Parallel が毎秒 0.25M トークン(GPU 1 枚の 0.77 倍)、DDP が 0.65M トークン(同 2.0 倍)でした。`torch_compile` つきの DDP は 1.12M トークンでしたが、コンパイルした GPU 1 枚は測っていないため DDP 単体のスケーリング倍率は算出できません。このモデル規模では DDP のほうが高速であり、4 プロセスやさらに大きいサイズでの比較は未計測です。float32(TF32 無効、全体 batch 64、200 step)での精度検証では、`lfm2` 本体の loss は全 step で GPU 1 枚と相対誤差 1.3e-5 以内に収まりました(dev loss は 5.68111 対 5.68119)。同じ幅と深さの Llama 本体は 30 step まで 3e-7 以内で一致したあと、勾配の norm が跳ねた step で最大 2.4e-3 まで離れました(dev loss は 6.21822 対 6.22266)。その step で丸め誤差が増幅されたためと推定していますが、GPU 1 枚での再実行による切り分けは行っていません。

## DeepSpeed

Linux かつ CUDA 環境で extra をインストールしてください。macOS には DeepSpeed をインストールできません。

```bash
pip install 'staticlms[distributed]'
```

DeepSpeed の設定ファイルは `deepspeed` 引数で渡します。`examples/config/train/ds_config/` に `ds_zero1.json` と `ds_zero2.json` の例を用意しています。

```bash
torchrun --standalone --nproc_per_node=2 --no-python staticlms train examples/config/train/lm_static_distributed.yaml \
    --deepspeed examples/config/train/ds_config/ds_zero1.json
```

- 同梱の設定例では `"fp16": {"enabled": "auto"}` と `"bf16": {"enabled": "auto"}` を指定しており、Trainer の `fp16` と `bf16` に連動します。`bf16: true` にすると、DeepSpeed の `bf16` モードは静的テーブルを含むモデル全体を bfloat16 に変換します。これに対し DeepSpeed なしの Trainer で `bf16: true` にした場合は、重みとテーブルを float32 に保ったまま行列積だけを bfloat16 で計算します。DeepSpeed でも同じ挙動にするには、`bf16: false` にした上で JSON 側の 2 項目を `"bf16": {"enabled": false}` と `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}` に書き換えてください。`"auto"` 設定での実行速度は未計測です。
- 設定 JSON に `optimizer` や `scheduler` の項目があるとエラーになります。DeepSpeed 側で独自に生成すると `optim` や `lr_scheduler_type` が無視されるため、optimizer と scheduler は Trainer で管理します。batch size と勾配の clip は `"auto"` になっており、Trainer から引き継がれます。
- DeepSpeed が入っていない環境で `deepspeed` を指定すると、必要な extra 名を示すエラーになります。
- `accelerate config` や `accelerate launch --use_deepspeed` のように accelerate 側で DeepSpeed を有効にするとエラーになります。Trainer に設定が渡らず上記の事前検査が働かなくなるため、`deepspeed` 引数で渡してください。

## torch.compile

`torch_compile: true` は Trainer の機能で、学習開始前にモデルを `torch.compile` でコンパイルします。最初の数 step はコンパイル処理のため時間がかかり、その後の高速化の度合いはモデル構造に依存します。研究用の ReScan デコーダを GPU 1・2・4 枚で動かした実測値は [research/README_JA.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README_JA.md#実測) を参照してください。

## 制約

- DeepSpeed のテスト(`tests/cli/test_deepspeed.py`)を実行するには、Linux、CUDA 対応 GPU 2 枚以上、`distributed` extra が必要です。条件を満たさない環境では自動で skip されるため、検証時は GPU ノードで実行してください。

## ライブラリと StaticLMs の役割分担

| 処理 | 担当 |
|---|---|
| プロセスの起動、DDP、勾配の all-reduce | `torchrun` / `accelerate launch`、Trainer |
| ノードあたり 1 回のトークン化、各 rank へのブロック配分 | transformers(`main_process_first`)、accelerate(sampler の分割。`streaming` では `DataLoaderDispatcher` か `IterableDatasetShard`) |
| ZeRO による分割、保存時の重み集約 | `TrainingArguments.deepspeed` 経由の DeepSpeed |
| モデルのコンパイル | Trainer の `torch_compile` |
| `global_batch_size` の計算と検証 | StaticLMs(Trainer には全体 batch を指定する引数がないため) |
| Tensor Parallel の層分割とデバイスの mesh | transformers の tensor parallel plan / style、accelerate の `ParallelismConfig` |
| `llama`・`lfm2` 本体の分割 plan、語彙分割 loss、グループあたり 1 回の評価集計 | StaticLMs(`staticlms.tensor_parallel`、`StaticLMTrainer.evaluation_loop`): transformers 標準の `lfm2` plan はトークン表しか分割せず、accelerate の `gather_for_metrics` はグループ内の各プロセスを重複して数えるため |
| DeepSpeed 設定内の `optimizer` / `scheduler` 指定や DeepSpeed 未導入の拒否 | StaticLMs(そのままでは設定が無視されるか実行途中で失敗するため) |
| 同じ batch を読む Tensor Parallel の rank を重複計上しない throughput 指標 | StaticLMs(Trainer 標準のトークン数は全 rank 分を合算するため) |
