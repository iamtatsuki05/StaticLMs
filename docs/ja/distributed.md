# 複数 GPU での学習

rescan は、複数 GPU での学習を Trainer とその integration に任せています。DDP は `torchrun` か `accelerate launch`、DeepSpeed の ZeRO と AutoTP(Tensor Parallel)は `TrainingArguments.deepspeed`、コンパイルは `torch_compile` です。rescan 独自の分散処理のコードはありません。rescan が足すのは、`global_batch_size` のキー、run を黙って変えてしまう設定を止める検査、AutoTP が層を分割できるデコーダの 3 つです。

## 全体の batch を固定して GPU を増やす

critical batch size を超えると、batch を大きくしても必要な step 数は減らなくなります。batch を大きくせずに学習を速くするには、全プロセス合計の optimizer 1 step あたりの窓の数を固定し、各 GPU に分担させます。

```yaml
training:
  global_batch_size: 1024          # per_device_train_batch_size の代わり
  gradient_accumulation_steps: 1
```

rescan は `per_device_train_batch_size = global_batch_size / (データ並列のプロセス数 x gradient_accumulation_steps)` を計算します。GPU 1 枚なら 1,024、2 枚なら 512、4 枚なら 256 です。割り切れない場合と、`per_device_train_batch_size` も指定した場合はエラーです(それを指定している設定をコマンドラインで上書きするときは `--training.per_device_train_batch_size=None` を足します)。`config/train/distributed.yaml` は、既定の設定を `global_batch_size: 1024` にしたものです。

データ並列のプロセス数とは、別々の batch を読むプロセスの数で、rescan は環境変数 `WORLD_SIZE` から読みます。`torchrun`、`accelerate launch`、`deepspeed` の launcher は全プロセスにこの変数を設定し、普通に `rescan-train` を動かせば 1 プロセスです。AutoTP では、同じ Tensor Parallel のグループの rank が同じ batch を読み、Trainer は全プロセスで 1 つのグループを作るので、データ並列のプロセス数は 1 です(`autotp_size` は `WORLD_SIZE` と同じにしてください)。Trainer を作った後には、Trainer 自身の全体の batch(`get_total_train_batch_size`)が `global_batch_size` と一致するかを確かめます。1 つのプロセスが複数の GPU を見る場合は、Trainer がモデルを `nn.DataParallel` で包むため、この確認でエラーになります。

optimizer の 1 step あたりのトークン数 = `global_batch_size x max_positions` で、同梱の設定では GPU の枚数によらず 32,768 です。

## 起動

GPU 1 枚につき 1 プロセスを起動します。

```bash
torchrun --standalone --nproc_per_node=4 scripts/train/train.py config/train/distributed.yaml
accelerate launch --num_processes=4 scripts/train/train.py config/train/distributed.yaml
```

Slurm では、`scripts/slurm/train_eval_multi_gpu.sbatch` が、割り当てられた GPU の数だけプロセスを `torchrun` で起動して学習し、その後に評価します。同じ種類の GPU を 1 ノードで確保してください。

```bash
sbatch --gres=gpu:a100:4 --export=ALL,RESCAN_ROOT=$PWD,DATA_DIR=/path/to/data,CONFIG=config/train/distributed.yaml,NAME=ddp4 \
    code/scripts/slurm/train_eval_multi_gpu.sbatch
```

## データの読み込み

学習データは終わりのない 1 本の窓の列です。accelerate には、これを複数のプロセスに配る方法が 2 つあり、`training.accelerator_config.dispatch_batches` で選びます。

- `true`(iterable dataset での accelerate の既定): rank 0 が全 rank 分の窓を読み、各 rank にその分を送る。
- `false`: 各 rank が `IterableDatasetShard` を通して列の全体を読み、自分の分だけを残す。

どちらでも、各 rank は別々の窓を受け取り、同じ窓を 2 つの rank が読むことはありません。2 プロセスで動かしてこれを 1 プロセスの run と比べ、loss の履歴が一致することも確かめるテストがあります。MEASURED_DISPATCH

## DDP、ZeRO、AutoTP の使い分け

| | 分けるもの | 使う場面 |
|---|---|---|
| DDP | batch。各 GPU がモデル全体と optimizer の状態を持つ | モデルが GPU 1 枚に載るとき。まずはこれ |
| DeepSpeed ZeRO-1 / 2 | batch に加えて、optimizer の状態(1)と勾配(2) | optimizer の状態が載らないとき |
| DeepSpeed AutoTP | 各層の重み。グループ内の GPU は同じ batch を読む | GPU あたりの batch を小さくしても 1 step が遅く、モデルが分割できる幅を持つとき |

MEASURED_CHOICE

## DeepSpeed

extra を入れます(Linux と CUDA が必要です。DeepSpeed は macOS には入りません)。

```bash
pip install 'rescan[distributed]'
```

設定は `training.deepspeed` で渡します。`config/deepspeed/` に `zero1.json`、`zero2.json`、`autotp.json` の例があります。

```bash
torchrun --standalone --nproc_per_node=2 scripts/train/train.py config/train/distributed.yaml \
    --training.deepspeed=config/deepspeed/zero1.json --training.bf16=False
```

`False` は大文字の F で書いてください。コマンドラインは Python のリテラルとして読むので、`false` は文字列になります。

- **精度**: 例の設定は `"bf16": {"enabled": false}` と `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}` にしてあるので、`training.bf16` は `False` にします(そうしないと Trainer が不一致を報告します)。DeepSpeed 自身の `bf16` は静的テーブルを含むモデル全体を bfloat16 にし、文ベクトルの和も bfloat16 で計算します。autocast なら、重みとテーブルは float32 のまま行列積だけを bfloat16 で計算するので、Trainer の `bf16: true` と同じになります。
- **optimizer と scheduler は Trainer のもの**: `optimizer` か `scheduler` の節がある設定はエラーです。DeepSpeed が自分のものを作り、`optim`、`lr_scheduler_type`、`custom_lr_scheduler`、`decay_all_parameters` を無視してしまうためです。batch size と勾配の clip は `"auto"` にしてあり、Trainer が値を入れます。
- **DeepSpeed が入っていない**場合、`deepspeed` の指定は extra の名前を示すエラーになります。
- **設定は `training.deepspeed` で渡します**。accelerate 側で DeepSpeed を選ぶ(`accelerate config`、`accelerate launch --use_deepspeed`)とエラーになります。この場合 Trainer に設定が渡らず、ここに書いた検査がどれも働かないためです。

### AutoTP

`config/deepspeed/autotp.json` は、`partition_config` で各 Transformer ブロックを `tensor_parallel.autotp_size` 枚の GPU に分けます。

| パラメータ | 分け方 | 効果 |
|---|---|---|
| `backbone.layers.*.attn.qkv.weight` | column、`shape: [3, -1]` | 各 rank が、まとまった head の q、k、v の行を受け持つ |
| `backbone.layers.*.attn.out.weight` | row | 各 rank の部分出力をグループで足し合わせる |
| `backbone.layers.*.mlp.0.weight` | column | 各 rank が 4H の中間ユニットの一部を受け持つ |
| `backbone.layers.*.mlp.2.weight` | row | 各 rank の部分出力をグループで足し合わせる |

`vocab_parallel_lm_head: true` は出力層を語彙の方向に分け、loss は語彙の断片から計算します(DeepSpeed の分散 cross-entropy)。logits の全体は集めません。`vocab_parallel_embedding: true` は入力のトークン埋め込みを同じように分けます。この 2 つを指定しなければ、出力層と埋め込みは各 rank が全体を持ちます。それ以外(conditioning、位置埋め込み、LayerNorm)も全体を持ちます。

このために、デコーダを AutoTP の規則に合わせています。出力層は `lm_head` という名前の `nn.Linear` で、loss はモデルの `loss_function` hook を通して計算し、AutoTP がそれを語彙並列の loss に置き換えます。attention の head 数は qkv の出力から決めます(AutoTP では各 rank の qkv が自分の head の分しか出力しないため)。静的テーブルは、buffer から固定したパラメータに変えました。AutoTP の保存(DeepSpeed 0.20.2 の `_replace_module_consolidated_state_dict`)はパラメータしか集めないので、buffer のままだと保存したモデルからテーブルが抜けるためです。どれも state dict のキーと計算結果を変えません。以前の版で保存したモデルはこれまでどおり読み込めて、`scripts/tools/check_prelim_parity.py` も予備実験のコードと 1e-5 以内で一致します。

## torch.compile

`training.torch_compile: true` は Trainer の機能で、学習の前にモデルを `torch.compile` でコンパイルします。最初の数 step はコンパイルのぶん遅くなります。MEASURED_COMPILE

## 実測

MEASURED_TABLE

## 制約

- AutoTP は各 rank にまとまった attention の head を渡すので、`num_heads` が `autotp_size` で割り切れる必要があります(割り切れないとエラー)。4 head なら 4 分割までです。
- AutoTP には Transformer の層が必要です。`gru` と `lstm` の backbone と `num_layers: 0` はエラーです。
- AutoTP には `zero_optimization.stage3_gather_16bit_weights_on_model_save: true` が必要です。これがないと Trainer はモデルの重みを保存しません(指定しないとエラー)。保存された `final/` のモデルは分割されておらず、GPU 1 枚で読み込めます。
- Trainer の AutoTP は全プロセスで 1 つの Tensor Parallel のグループを作り、全プロセスに同じ batch を渡します。そのため、ここでは AutoTP とデータ並列を組み合わせられません。`autotp_size` はプロセス数と同じにする必要があります(違うとエラー。`config/deepspeed/autotp.json` は GPU 2 枚用です)。DeepSpeed の checkpoint を、`autotp_size` や GPU の枚数を変えて再開することは DeepSpeed が推奨していません。同じ構成で再開してください。
- AutoTP では、Trainer の `num_input_tokens_seen` と `train_tokens_per_second` が各 rank の batch を足すので、`autotp_size` 倍の値になります。rescan の `tokens_per_second` と `samples_per_second` は 1 回だけ数えます([records.md](records.md) を参照)。
- DeepSpeed のテスト(`tests/rescan/train/test_deepspeed.py`)は、Linux、CUDA の GPU 2 枚以上、extra が必要で、それ以外の環境では skip されます。GPU のノードで実行してください。

## ライブラリに任せたものと rescan が持つもの

| 部分 | 担当 |
|---|---|
| プロセスの起動、DDP、勾配の all-reduce | `torchrun` / `accelerate launch`、Trainer |
| 窓の列を rank に配る | accelerate(`DataLoaderDispatcher`、`IterableDatasetShard`) |
| ZeRO、AutoTP、語彙並列の loss、保存時の重みの集約 | `TrainingArguments.deepspeed` 経由の DeepSpeed |
| コンパイル | Trainer の `torch_compile` |
| `global_batch_size` | rescan: Trainer に全体の batch の設定がないため |
| DeepSpeed の `optimizer` / `scheduler` の節、分割できないモデルでの AutoTP、DeepSpeed の未導入を止める | rescan: 止めないと黙って無視されるか、遅れて失敗するため |
| AutoTP の rank を 1 回だけ数える throughput の指標 | rescan: Trainer のトークン数は全 rank を足すため |
