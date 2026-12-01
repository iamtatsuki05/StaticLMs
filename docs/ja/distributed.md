# 複数 GPU での学習

staticlm は、複数 GPU での学習を Trainer とその integration に任せています。DDP は `torchrun` か `accelerate launch`、DeepSpeed の ZeRO と AutoTP(Tensor Parallel)は `TrainingArguments.deepspeed`、コンパイルは `torch_compile` です。staticlm 独自の分散処理のコードはありません。staticlm が足すのは、`global_batch_size` のキー、run を黙って変えてしまう設定を止める検査、AutoTP が層を分割できるデコーダの 3 つです。

## 全体の batch を固定して GPU を増やす

critical batch size を超えると、batch を大きくしても必要な step 数は減らなくなります。batch を大きくせずに学習を速くするには、全プロセス合計の optimizer 1 step あたりのブロックの数を固定し、各 GPU に分担させます。

```yaml
global_batch_size: 1024          # per_device_train_batch_size の代わり
gradient_accumulation_steps: 1
```

staticlm は `per_device_train_batch_size = global_batch_size / (データ並列のプロセス数 x gradient_accumulation_steps)` を計算します。GPU 1 枚なら 1,024、2 枚なら 512、4 枚なら 256 です。割り切れない場合と、`per_device_train_batch_size` も指定した場合はエラーです(`per_device_train_batch_size` は既定の 8 のままにしてください)。`config/train/distributed.yaml` は、既定の設定を `global_batch_size: 1024` にしたものです。

データ並列のプロセス数とは、別々の batch を読むプロセスの数で、staticlm は環境変数 `WORLD_SIZE` から読みます。`torchrun`、`accelerate launch`、`deepspeed` の launcher は全プロセスにこの変数を設定し、普通に `staticlm-train` を動かせば 1 プロセスです。AutoTP では、同じ Tensor Parallel のグループの rank が同じ batch を読み、Trainer は全プロセスで 1 つのグループを作るので、データ並列のプロセス数は 1 です(`autotp_size` は `WORLD_SIZE` と同じにしてください)。Trainer を作った後には、Trainer 自身の全体の batch(`get_total_train_batch_size`)が `global_batch_size` と一致するかを確かめます。1 つのプロセスが複数の GPU を見る場合は、Trainer がモデルを `nn.DataParallel` で包むため、この確認でエラーになります。

optimizer の 1 step あたりのトークン数 = `global_batch_size x block_size` で、同梱の設定では GPU の枚数によらず 32,768 です。

## 起動

GPU 1 枚につき 1 プロセスを起動します。

```bash
torchrun --standalone --nproc_per_node=4 scripts/train/train.py config/train/distributed.yaml
accelerate launch --num_processes=4 scripts/train/train.py config/train/distributed.yaml
```

Slurm では、`scripts/slurm/train_eval_multi_gpu.sbatch` が、割り当てられた GPU の数だけプロセスを `torchrun` で起動して学習し、その後に評価します。同じ種類の GPU を 1 ノードで確保してください。

```bash
sbatch --gres=gpu:a100:4 \
    --export=ALL,STATICLM_ROOT=$PWD,CONFIG=config/train/distributed.yaml,EVAL_CONFIG=config/eval/default.yaml,NAME=ddp4 \
    code/scripts/slurm/train_eval_multi_gpu.sbatch
```

## データの読み込み

まず rank 0 がテキストを `datasets` のキャッシュにトークン化し(`main_process_first`)、同じノードのほかの rank はその後でキャッシュを読むので、どの rank も同じブロックを持ちます([training.md](training.md#データ) を参照)。学習データは map-style の dataset で、accelerate がブロックを seed つきで 1 回シャッフルした列を分割し、各 rank はどの batch でも自分の取り分を読みます。`streaming: true` のときは代わりに 1 本の iterable な列になり、accelerate にはこれを複数のプロセスに配る方法が 2 つあります。`accelerator_config.dispatch_batches` で選びます。

- `true`(iterable dataset での accelerate の既定): rank 0 が全 rank 分のブロックを読み、各 rank にその分を送る。
- `false`: 各 rank が `IterableDatasetShard` を通して列の全体を読み、自分の分だけを残す。

どちらの場合も、各 rank は別々のブロックを受け取り、同じブロックを 2 つの rank が読むことはありません。2 プロセスで動かしてこれを 1 プロセスの run と比べ、loss の履歴が一致することも確かめるテストがあります。`config/train/distributed.yaml` は `dispatch_batches: false` にしてあります。staticlm が `datasets` のパイプラインより前に読んでいた終わりのない窓の列(`streaming` と同じ iterable な dataset)で、対にして交互に動かしたどの run でも速かったためです(DDP、1,000 step、それぞれ 4 回)。map-style の dataset では `false` が accelerate の既定です。

| GPU | `true`(rank 0 が読む)の s/step | `false`(各 rank が読む)の s/step |
|---|---|---|
| 2 | 0.0333、0.0342、0.0355、0.0352(平均 0.0346) | 0.0320、0.0322、0.0324、0.0339(平均 0.0326) |
| 4 | 0.0215、0.0240、0.0231、0.0228(平均 0.0228) | 0.0208、0.0216、0.0224、0.0224(平均 0.0218) |

窓の読み込みはどちらの方法でも軽い処理でした(GPU 1 枚で 1 step あたり 0.5 ms、data loader の worker が担当)。`true` が遅い理由の見立て(推論で、profile は取っていません)は、各 step で rank 0 から batch の形(`broadcast_object_list`)と batch 自体が届くのを待つことです。ただし、それ以前に GPU 2 枚で 200 step だけ動かした smoke では逆の順(0.0332 と 0.0346 s/step、log の区間 3 つ)だったので、差は小さいものです。[実測](#実測) の 10,000 step の DDP の run は、accelerate の既定の `true` で動かしたものです。

## DDP、ZeRO、AutoTP の使い分け

| | 分けるもの | 使う場面 |
|---|---|---|
| DDP | batch。各 GPU がモデル全体と optimizer の状態を持つ | モデルが GPU 1 枚に載るとき。まずはこれ |
| DeepSpeed ZeRO-1 / 2 | batch に加えて、optimizer の状態(1)と勾配(2) | optimizer の状態が載らないとき |
| DeepSpeed AutoTP | 各層の重み。グループ内の GPU は同じ batch を読む | GPU あたりの batch を小さくしても 1 step が遅く、モデルが分割できる幅を持つとき |

staticlm のデコーダでは、測ったどの比較でも、層を分けるより batch を分けるほうが速くなりました([実測](#実測) を参照)。ただし、実行エンジンと精度の設定がそろっている比較は、DeepSpeed 上の GPU 2 枚の 1 組だけです。ZeRO-1 が 0.0297 s/step、語彙方向の分割ありの AutoTP が 0.0400 s/step でした。それ以外の AutoTP の比較の相手は Trainer の DDP なので、DeepSpeed と Trainer の違いも混ざっています。測った中で最も速かったのは、DDP に `torch_compile` を組み合わせた構成です(GPU 4 枚で GPU 1 枚の 3.0 倍)。AutoTP が効くのは語彙方向の分割をしたときだけです。1 step の大部分を出力層が占めるためです。AutoTP を選ぶのは、モデルが GPU 1 枚に載らなくなったときです。

## DeepSpeed

extra を入れます(Linux と CUDA が必要です。DeepSpeed は macOS には入りません)。

```bash
pip install 'staticlm[distributed]'
```

設定は `deepspeed` で渡します。`config/train/ds_config/` に `ds_zero1.json`、`ds_zero2.json`、`ds_zero0_tp.json`(AutoTP)の例があります。

```bash
torchrun --standalone --nproc_per_node=2 scripts/train/train.py config/train/distributed.yaml \
    --deepspeed config/train/ds_config/ds_zero1.json
```

- **精度**: 例の設定は `"fp16": {"enabled": "auto"}` と `"bf16": {"enabled": "auto"}` なので、DeepSpeed は `fp16` と `bf16` に従います。`bf16: true` のとき、DeepSpeed の `bf16` は静的テーブルを含むモデル全体を bfloat16 にし、文ベクトルの和も bfloat16 で計算します。DeepSpeed を使わない Trainer の `bf16: true` は、重みとテーブルを float32 のまま、行列積だけを bfloat16 で計算します。DeepSpeed でこの挙動にするには、`bf16: false` にして、上の 2 項目を `"bf16": {"enabled": false}` と `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}` に置き換えます。下の実測はこの autocast の設定で取ったもので、`"auto"` の設定ではまだ測っていません。
- **optimizer と scheduler は Trainer のもの**: `optimizer` か `scheduler` の節がある設定はエラーです。DeepSpeed が自分のものを作り、`optim`、`lr_scheduler_type`、`custom_lr_scheduler`、`decay_all_parameters` を無視してしまうためです。batch size と勾配の clip は `"auto"` にしてあり、Trainer が値を入れます。
- **DeepSpeed が入っていない**場合、`deepspeed` の指定は extra の名前を示すエラーになります。
- **設定は `deepspeed` で渡します**。accelerate 側で DeepSpeed を選ぶ(`accelerate config`、`accelerate launch --use_deepspeed`)とエラーになります。この場合 Trainer に設定が渡らず、ここに書いた検査がどれも働かないためです。

### AutoTP

`config/train/ds_config/ds_zero0_tp.json` は、`partition_config` で各 Transformer ブロックを `tensor_parallel.autotp_size` 枚の GPU に分けます。

| パラメータ | 分け方 | 効果 |
|---|---|---|
| `backbone.layers.*.attn.qkv.weight` | column、`shape: [3, -1]` | 各 rank が、まとまった head の q、k、v の行を受け持つ |
| `backbone.layers.*.attn.out.weight` | row | 各 rank の部分出力をグループで足し合わせる |
| `backbone.layers.*.mlp.0.weight` | column | 各 rank が 4H の中間ユニットの一部を受け持つ |
| `backbone.layers.*.mlp.2.weight` | row | 各 rank の部分出力をグループで足し合わせる |

`vocab_parallel_lm_head: true` は出力層を語彙の方向に分け、loss は語彙の断片から計算します(DeepSpeed の分散 cross-entropy)。logits の全体は集めません。`vocab_parallel_embedding: true` は入力のトークン埋め込みを同じように分けます。この 2 つを指定しなければ、出力層と埋め込みは各 rank が全体を持ちます。それ以外(conditioning、位置埋め込み、LayerNorm)も全体を持ちます。

このために、デコーダを AutoTP の規則に合わせています。出力層は `lm_head` という名前の `nn.Linear` で、loss はモデルの `loss_function` hook を通して計算し、AutoTP がそれを語彙並列の loss に置き換えます。attention の head 数は qkv の出力から決めます(AutoTP では各 rank の qkv が自分の head の分しか出力しないため)。静的テーブルは、buffer から固定したパラメータに変えました。AutoTP の保存(DeepSpeed 0.20.2 の `_replace_module_consolidated_state_dict`)はパラメータしか集めないので、buffer のままだと保存したモデルからテーブルが抜けるためです。どれも state dict のキーと計算結果を変えません。以前の版で保存したモデルはこれまでどおり読み込めて、`scripts/tools/check_prelim_parity.py` も予備実験のコードと 1e-5 以内で一致します。

## torch.compile

`torch_compile: true` は Trainer の機能で、学習の前にモデルを `torch.compile` でコンパイルします。最初の数 step はコンパイルのぶん遅くなります。GPU 1 枚では、既定の設定が 1.73 倍速くなり、最大メモリは半分になりました(下の表)。

## 実測

すべて NVIDIA A100-SXM4-40GB、1 ノードでの実測です。設定は既定のもの(`config/train/distributed.yaml`: Transformer 1 層、hidden 256、residual、32 トークンの窓、`global_batch_size: 1024`、当時の設定どおり cosine で下げる WSD(今の設定は線形で下げる。[training.md](training.md#学習率の-scheduler) を参照)、10,000 step。ただし `dispatch_batches` は accelerate の既定の `true`。精度は [この実測の精度](#この実測の精度) を参照)で、DeepSpeed 0.20.2、torch 2.15.0、transformers 5.24.1 を使いました。dev CE は `valid.bin` の先頭 4,000 窓に対する `staticlm-eval` の値です。`valid.bin` は `datasets` より前のパイプラインのトークンのファイルで、この 4,000 窓は、[training.md](training.md#データ) で述べた余りを除けば、`add_special_tokens: false` での WikiText-103 の validation の split の先頭 4,000 ブロックと同じです。step の時間は、最初の区間を除いた log の区間ごとの `seconds_per_step` の平均で、tokens/s は同じ区間の `tokens_per_second` の平均です。最大メモリは rank 0 の `max_memory_allocated`、学習時間は Trainer の `train_runtime` です。各構成は 1 回ずつしか動かしておらず、ノードは他の job と共用だったので、数 % の差は誤差の範囲です。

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

dev CE はどれも GPU 1 枚の run との差が 0.002 以内で、staticlm の最初の版で同じ設定を学習した値 2.1868 との差も 0.004 以内です。batch や層を分けても結果は変わっていません。

### この実測の精度

どの run も、重み、static 埋め込みの表、optimizer の状態を float32 で持ち、行列積を `torch.autocast` のもとで bfloat16 で計算しました。DeepSpeed 自身の `bf16` は使っていません。autocast を有効にする方法は 2 通りです。

- **Trainer の `bf16`**(GPU 1 枚と DDP の行): `config/train/distributed.yaml` の `bf16: true` です。DDP は float32 の勾配を all-reduce します。
- **DeepSpeed の `torch_autocast`**(AutoTP と ZeRO-1 の行): `--bf16 False` を指定し、DeepSpeed の設定は `"bf16": {"enabled": false}` と `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}` です。測定時の例の設定はこの形でした([DeepSpeed](#deepspeed) を参照)。ZeRO では、DeepSpeed 0.20.2 は `nn.Linear` の重みの勾配を bfloat16 で集約します。今回の AutoTP では、どの rank も同じ batch を読むので、勾配のやりとりはありません。

forward と backward の autocast の設定は両方の組で同じです。ただし、組をまたいだ 2 行は、分け方のほかに 2 点が違います。step を動かす実行エンジン(DeepSpeed か Trainer の DDP か)と、ZeRO-1 と DDP の比較では勾配をやりとりするときの精度です。分け方だけの効果を見るなら同じ組の中で比べてください。組をまたいだ差には、この 3 つのどれもが効いている可能性があります。

### 1 step の内訳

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

### 層を深く・幅を広くした場合

1,000 step で速度だけを測りました(s/step と、同じモデルの GPU 1 枚に対する速度比)。上の表と同じく、GPU 1 枚と DDP の列は Trainer の `bf16`、AutoTP の列は DeepSpeed の `torch_autocast` です。

| モデル | GPU 1 枚 | DDP 2 | DDP 4 | AutoTP 2、語彙あり | AutoTP 4、語彙あり | AutoTP 2、語彙なし | AutoTP 4、語彙なし |
|---|---|---|---|---|---|---|---|
| 8 層、hidden 256、4 head | 0.0821 | 0.0607 (1.35) | 0.0522 (1.57) | 0.0750 (1.09) | 0.0602 (1.36) | 0.0857 (0.96) | 0.0806 (1.02) |
| 8 層、hidden 1024、16 head | 0.2264 | 0.1300 (1.74) | 0.0797 (2.84) | 0.2006 (1.13) | 0.1435 (1.58) | 0.2130 (1.06) | 0.1769 (1.28) |

DDP が最も速いままです。AutoTP は層の幅が広いほど伸びますが、hidden 1024 でも DDP には大きく届きません。この大きさでは DeepSpeed のデータ並列を動かしていないので、この差には実行エンジンの違いも含まれます。

### 速くならなかった構成と、その見立て

- **語彙方向の分割なしの AutoTP**(実測: GPU 2 枚でも 4 枚でも 1.05 倍、最大メモリは GPU 1 枚と同じ)。どの rank も、step の大部分を占める出力層と loss を batch 全体について計算するので、Transformer の層を分けても短くなる部分がわずかです。
- **語彙方向の分割ありの AutoTP が DDP より遅い**(1 step の内訳からの推論。AutoTP 下での profile は取っていません)。AutoTP の各 rank は、埋め込み、conditioning、LayerNorm を batch 全体について計算します。さらに、分けた層と語彙並列の loss のたびに、forward と backward で activation の all-reduce が入ります。DDP はすべての処理を分け、通信は 1 step に 1 回です。同じエンジンと同じ精度の設定で動く ZeRO-1 と比べても AutoTP は遅い(GPU 2 枚で 0.0400 と 0.0297 s/step)ので、GPU 2 枚での差はエンジンの違いだけでは説明できません。GPU 4 枚と深いモデルでは、AutoTP は Trainer の DDP としか比べていません。
- **DDP が線形に伸びない**(GPU 4 枚で 2.38 倍。原因は測っていません)。推測では、GPU あたりの batch が小さくなっても減らない費用があります。たとえば Trainer の step ごとの処理(上の内訳を計った単純なループは 46.8 ms、Trainer では 52.7 ms)と、勾配の all-reduce です。
- **ZeRO-1 が DDP より速い**(1 回の実測で 0.0297 と 0.0329 s/step。原因は測っていません)。この比較は交絡しています。2 つの run は、optimizer の状態を分けるかどうかに加えて、実行エンジンと勾配の精度も違います。推測では、勾配を bfloat16 で集約するので DDP の float32 の all-reduce の半分の量で済むことと、各 rank が optimizer の状態の半分だけを更新することが効いていると見ています。
- **torch.compile**(実測: 1.73 倍、最大メモリは 11.39 GiB から 5.98 GiB)。推論では、コンパイルが logits の float32 への変換と cross-entropy をまとめるので、32,768 x 29,528 の logits の float32 の複製をメモリに書かずに済みます。この部分が step の大半を占めるためです。

まだ測っていないもの: GPU 4 枚と深いモデルでの、同じエンジン上での AutoTP とデータ並列の比較(たとえば同じ `torch_autocast` の設定の ZeRO-1)と、勾配の精度をそろえた DDP と ZeRO-1 の比較。

## 制約

- AutoTP は各 rank にまとまった attention の head を渡すので、`num_attention_heads` が `autotp_size` で割り切れる必要があります(割り切れないとエラー)。4 head なら 4 分割までです。
- AutoTP には Transformer の層が必要です。`gru` と `lstm` の backbone と `num_hidden_layers: 0` はエラーです。
- AutoTP には `zero_optimization.stage3_gather_16bit_weights_on_model_save: true` が必要です。これがないと Trainer はモデルの重みを保存しません(指定しないとエラー)。保存された `final/` のモデルは分割されておらず、GPU 1 枚で読み込めます。
- Trainer の AutoTP は全プロセスで 1 つの Tensor Parallel のグループを作り、全プロセスに同じ batch を渡します。そのため、ここでは AutoTP とデータ並列を組み合わせられません。`autotp_size` はプロセス数と同じにする必要があります(違うとエラー。`config/train/ds_config/ds_zero0_tp.json` は GPU 2 枚用です)。DeepSpeed の checkpoint を、`autotp_size` や GPU の枚数を変えて再開することは DeepSpeed が推奨していません。同じ構成で再開してください。
- staticlm の `num_input_tokens_seen`、`tokens_per_second`、`samples_per_second` は、AutoTP の rank が共有する batch を 1 回だけ数えます。`include_num_input_tokens_seen` を有効にすると、Trainer の `num_input_tokens_seen` と `train_tokens_per_second` は各 rank の batch を足すので、`autotp_size` 倍の値になります([records.md](records.md#トークン数) を参照)。
- DeepSpeed のテスト(`tests/staticlm/train/test_deepspeed.py`)は、Linux、CUDA の GPU 2 枚以上、extra が必要で、それ以外の環境では skip されます。GPU のノードで実行してください。

## ライブラリに任せたものと staticlm が持つもの

| 部分 | 担当 |
|---|---|
| プロセスの起動、DDP、勾配の all-reduce | `torchrun` / `accelerate launch`、Trainer |
| トークン化をノードごとに 1 回にする、ブロックを rank に配る | transformers(`main_process_first`)、accelerate(sampler の分割。`streaming` では `DataLoaderDispatcher` か `IterableDatasetShard`) |
| ZeRO、AutoTP、語彙並列の loss、保存時の重みの集約 | `TrainingArguments.deepspeed` 経由の DeepSpeed |
| コンパイル | Trainer の `torch_compile` |
| `global_batch_size` | staticlm: Trainer に全体の batch の設定がないため |
| DeepSpeed の `optimizer` / `scheduler` の節、分割できないモデルでの AutoTP、DeepSpeed の未導入を止める | staticlm: 止めないと黙って無視されるか、遅れて失敗するため |
| AutoTP の rank を 1 回だけ数える throughput の指標 | staticlm: Trainer のトークン数は全 rank を足すため |
