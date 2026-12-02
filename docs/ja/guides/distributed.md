# 複数 GPU での学習

staticlm は、複数 GPU での学習を Trainer とその integration に任せています。DDP は `torchrun` か `accelerate launch`、DeepSpeed の ZeRO は `TrainingArguments.deepspeed`、コンパイルは `torch_compile` です。staticlm 独自の分散処理のコードはありません。staticlm が足すのは、`global_batch_size` のキーと、run を黙って変えてしまう設定を止める検査の 2 つです。DeepSpeed AutoTP(Tensor Parallel)は staticlm のモデルで確かめていないので、`tensor_parallel.autotp_size` が 1 以外の設定は staticlm が拒否します。研究用のコードはこれを使います([research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md#deepspeed-autotp) を参照)。

## 全体の batch を固定して GPU を増やす

critical batch size を超えると、batch を大きくしても必要な step 数は減らなくなります。batch を大きくせずに学習を速くするには、全プロセス合計の optimizer 1 step あたりのブロックの数を固定し、各 GPU に分担させます。

```yaml
global_batch_size: 1024          # per_device_train_batch_size の代わり
gradient_accumulation_steps: 1
```

staticlm は `per_device_train_batch_size = global_batch_size / (データ並列のプロセス数 x gradient_accumulation_steps)` を計算します。GPU 1 枚なら 1,024、2 枚なら 512、4 枚なら 256 です。割り切れない場合と、`per_device_train_batch_size` も指定した場合はエラーです(`per_device_train_batch_size` は既定の 8 のままにしてください)。`examples/config/train/lm_static_distributed.yaml` は、`lm_static.yaml` を `global_batch_size: 64` にしたものです。

データ並列のプロセス数とは、別々の batch を読むプロセスの数で、staticlm は環境変数 `WORLD_SIZE` から読みます。`torchrun`、`accelerate launch`、`deepspeed` の launcher は全プロセスにこの変数を設定し、普通に `staticlm train` を動かせば 1 プロセスです。Trainer を作った後には、Trainer 自身の全体の batch(`get_total_train_batch_size`)が `global_batch_size` と一致するかを確かめます。1 つのプロセスが複数の GPU を見る場合は、Trainer がモデルを `nn.DataParallel` で包むため、この確認でエラーになります。

optimizer の 1 step あたりのトークン数 = `global_batch_size x block_size` で、同梱の設定では GPU の枚数によらず 32,768 です。

## 起動

GPU 1 枚につき 1 プロセスを起動します。

```bash
torchrun --standalone --nproc_per_node=4 --no-python staticlm train examples/config/train/lm_static_distributed.yaml
accelerate launch --num_processes=4 --no_python staticlm train examples/config/train/lm_static_distributed.yaml
```

`--no-python`(accelerate では `--no_python`)を付けると、Python の script ではなく `staticlm train` コマンドをそのまま起動します。

## データの読み込み

まず rank 0 がテキストを `datasets` のキャッシュにトークン化し(`main_process_first`)、同じノードのほかの rank はその後でキャッシュを読むので、どの rank も同じブロックを持ちます([training.md](training.md#データ) を参照)。学習データは map-style の dataset で、accelerate がブロックを seed つきで 1 回シャッフルした列を分割し、各 rank はどの batch でも自分の取り分を読みます。`streaming: true` のときは代わりに 1 本の iterable な列になり、accelerate にはこれを複数のプロセスに配る方法が 2 つあります。`accelerator_config.dispatch_batches` で選びます。

- `true`(iterable dataset での accelerate の既定): rank 0 が全 rank 分のブロックを読み、各 rank にその分を送る。
- `false`: 各 rank が `IterableDatasetShard` を通して列の全体を読み、自分の分だけを残す。

どちらの場合も、各 rank は別々のブロックを受け取り、同じブロックを 2 つの rank が読むことはありません。2 プロセスで動かしてこれを 1 プロセスの run と比べ、loss の履歴が一致することも確かめるテストがあります。`examples/config/train/lm_static_distributed.yaml` は `dispatch_batches: false` にしてあります。staticlm が `datasets` のパイプラインより前に読んでいた終わりのない窓の列(`streaming` と同じ iterable な dataset)で、ReScan デコーダの設定を対にして交互に動かしたどの run でも速かったためです(DDP、1,000 step、それぞれ 4 回)。map-style の dataset では `false` が accelerate の既定です。

| GPU | `true`(rank 0 が読む)の s/step | `false`(各 rank が読む)の s/step |
|---|---|---|
| 2 | 0.0333、0.0342、0.0355、0.0352(平均 0.0346) | 0.0320、0.0322、0.0324、0.0339(平均 0.0326) |
| 4 | 0.0215、0.0240、0.0231、0.0228(平均 0.0228) | 0.0208、0.0216、0.0224、0.0224(平均 0.0218) |

窓の読み込みはどちらの方法でも軽い処理でした(GPU 1 枚で 1 step あたり 0.5 ms、data loader の worker が担当)。`true` が遅い理由の見立て(推論で、profile は取っていません)は、各 step で rank 0 から batch の形(`broadcast_object_list`)と batch 自体が届くのを待つことです。ただし、それ以前に GPU 2 枚で 200 step だけ動かした smoke では逆の順(0.0332 と 0.0346 s/step、log の区間 3 つ)だったので、差は小さいものです。ReScan デコーダで測った 10,000 step の DDP の run([research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md#実測))は、accelerate の既定の `true` で動かしたものです。

## DDP と ZeRO の使い分け

| | 分けるもの | 使う場面 |
|---|---|---|
| DDP | batch。各 GPU がモデル全体と optimizer の状態を持つ | モデルが GPU 1 枚に載るとき。まずはこれ |
| DeepSpeed ZeRO-1 / 2 | batch に加えて、optimizer の状態(1)と勾配(2) | optimizer の状態が載らないとき |

ReScan デコーダでは、測ったどの比較でも、DeepSpeed AutoTP で層を分けるより batch を分けるほうが速く、最も速かったのは DDP に `torch_compile` を組み合わせた構成でした(GPU 4 枚で GPU 1 枚の 3.0 倍。[research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md#実測) を参照)。

## DeepSpeed

extra を入れます(Linux と CUDA が必要です。DeepSpeed は macOS には入りません)。

```bash
pip install 'staticlm[distributed]'
```

設定は `deepspeed` で渡します。`examples/config/train/ds_config/` に `ds_zero1.json` と `ds_zero2.json` の例があります。

```bash
torchrun --standalone --nproc_per_node=2 --no-python staticlm train examples/config/train/lm_static_distributed.yaml \
    --deepspeed examples/config/train/ds_config/ds_zero1.json
```

- **精度**: 例の設定は `"fp16": {"enabled": "auto"}` と `"bf16": {"enabled": "auto"}` なので、DeepSpeed は `fp16` と `bf16` に従います。`bf16: true` のとき、DeepSpeed の `bf16` は静的テーブルを含むモデル全体を bfloat16 にします。DeepSpeed を使わない Trainer の `bf16: true` は、重みとテーブルを float32 のまま、行列積だけを bfloat16 で計算します。DeepSpeed でこの挙動にするには、`bf16: false` にして、上の 2 項目を `"bf16": {"enabled": false}` と `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}` に置き換えます。[research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md#実測) の実測はこの autocast の設定で取ったもので、`"auto"` の設定ではまだ測っていません。
- **optimizer と scheduler は Trainer のもの**: `optimizer` か `scheduler` の節がある設定はエラーです。DeepSpeed が自分のものを作り、`optim` と `lr_scheduler_type` を無視してしまうためです。batch size と勾配の clip は `"auto"` にしてあり、Trainer が値を入れます。
- **DeepSpeed が入っていない**場合、`deepspeed` の指定は extra の名前を示すエラーになります。
- **設定は `deepspeed` で渡します**。accelerate 側で DeepSpeed を選ぶ(`accelerate config`、`accelerate launch --use_deepspeed`)とエラーになります。この場合 Trainer に設定が渡らず、ここに書いた検査がどれも働かないためです。

## torch.compile

`torch_compile: true` は Trainer の機能で、学習の前にモデルを `torch.compile` でコンパイルします。最初の数 step はコンパイルのぶん遅くなります。GPU 1 枚では、ReScan デコーダの既定の設定が 1.73 倍速くなり、最大メモリは半分になりました([research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md#実測))。

## 制約

- DeepSpeed のテスト(`tests/cli/test_deepspeed.py`)は、Linux、CUDA の GPU 2 枚以上、extra が必要で、それ以外の環境では skip されます。GPU のノードで実行してください。

## ライブラリに任せたものと staticlm が持つもの

| 部分 | 担当 |
|---|---|
| プロセスの起動、DDP、勾配の all-reduce | `torchrun` / `accelerate launch`、Trainer |
| トークン化をノードごとに 1 回にする、ブロックを rank に配る | transformers(`main_process_first`)、accelerate(sampler の分割。`streaming` では `DataLoaderDispatcher` か `IterableDatasetShard`) |
| ZeRO、保存時の重みの集約 | `TrainingArguments.deepspeed` 経由の DeepSpeed |
| コンパイル | Trainer の `torch_compile` |
| `global_batch_size` | staticlm: Trainer に全体の batch の設定がないため |
| DeepSpeed の `optimizer` / `scheduler` の節、DeepSpeed の未導入を止める | staticlm: 止めないと黙って無視されるか、遅れて失敗するため |
| 同じ batch を読む Tensor Parallel の rank を 1 回だけ数える throughput の指標 | staticlm: Trainer のトークン数は全 rank を足すため |
