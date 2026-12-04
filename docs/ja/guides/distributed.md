# 複数 GPU での学習

StaticLM は、複数 GPU での学習を Trainer とその integration に任せています。DDP は `torchrun` か `accelerate launch`、DeepSpeed の ZeRO は `TrainingArguments.deepspeed`、コンパイルは `torch_compile` です。Tensor Parallel は transformers の tensor parallel の plan で、`parallelism_config.tp_size` で指定します([Tensor Parallel](#tensor-parallel) を参照)。StaticLM が足すのは、`global_batch_size` のキー、StaticLM のモデルの plan、run を黙って変えてしまう設定を止める検査です。DeepSpeed AutoTP(`tensor_parallel.autotp_size` が 1 以外)は StaticLM が拒否します。研究用のコードはこれを使います([research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md#deepspeed-autotp) を参照)。

## 全体の batch を固定して GPU を増やす

critical batch size を超えると、batch を大きくしても必要な step 数は減らなくなります。batch を大きくせずに学習を速くするには、全プロセス合計の optimizer 1 step あたりのブロックの数を固定し、各 GPU に分担させます。

```yaml
global_batch_size: 1024          # per_device_train_batch_size の代わり
gradient_accumulation_steps: 1
```

StaticLM は `per_device_train_batch_size = global_batch_size / (データ並列のプロセス数 x gradient_accumulation_steps)` を計算します。GPU 1 枚なら 1,024、2 枚なら 512、4 枚なら 256 です。割り切れない場合と、`per_device_train_batch_size` も指定した場合はエラーです(`per_device_train_batch_size` は既定の 8 のままにしてください)。`examples/config/train/lm_static_distributed.yaml` は、`lm_static.yaml` を `global_batch_size: 64` にしたものです。

データ並列のプロセス数とは、別々の batch を読むプロセスの数で、StaticLM は環境変数 `WORLD_SIZE` から読みます。`torchrun`、`accelerate launch`、`deepspeed` の launcher は全プロセスにこの変数を設定し、普通に `staticlm train` を動かせば 1 プロセスです。Trainer を作った後には、Trainer 自身の全体の batch(`get_total_train_batch_size`)が `global_batch_size` と一致するかを確かめます。1 つのプロセスが複数の GPU を見る場合は、Trainer がモデルを `nn.DataParallel` で包むため、この確認でエラーになります。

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

どちらの場合も、各 rank には別々のブロックが渡り、1 つのブロックが 2 つの rank に渡ることはありません。これは、2 プロセスで動かした run を 1 プロセスの run と比べるテストで確かめており、このテストは loss の履歴が一致することも確かめます。map-style の dataset では、accelerate の既定が `false` です。`examples/config/train/lm_static_distributed.yaml` は、`streaming` を使うときも `false` にしてあります。研究用の ReScan デコーダで 2 つの設定を交互に動かした run では、ストリームを読むとき `false` のほうが 1 step あたり 4〜6% 速く、それより前の短い run では順序が逆でした。run と条件は [research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md#ストリームでの-dispatch_batches) にあります。

## DDP と ZeRO の使い分け

| | 分けるもの | 使う場面 |
|---|---|---|
| DDP | batch。各 GPU がモデル全体と optimizer の状態を持つ | モデルが GPU 1 枚に載るとき。まずはこれ |
| DeepSpeed ZeRO-1 / 2 | batch に加えて、optimizer の状態(1)と勾配(2) | optimizer の状態が載らないとき |

このリポジトリには、StaticLM 自身のモデルを複数の GPU で動かした速度の実測はありません。あるのは研究用の ReScan デコーダの run で、このデコーダでは 1 step の時間の大半を出力層が占めます。DDP、ZeRO-1、AutoTP、`torch_compile` を比べた結果は、条件とともに [research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md#実測) にあります。選ぶ前に、自分のモデルで測ってください。

## Tensor Parallel

全体の batch を固定したまま DDP で速くなるのは、GPU ごとの batch の分け前で GPU が埋まっている間だけです。Tensor Parallel は代わりに各層を分けます。グループ内のプロセスは同じ batch を読み、attention と feed-forward の各層の一部ずつを計算します。Trainer の `parallelism_config`(accelerate の `ParallelismConfig`)に、プロセス数と同じ `tp_size` を指定します。

```yaml
parallelism_config:
  tp_size: 2
global_batch_size: 64
```

```bash
torchrun --standalone --nproc_per_node=2 --no-python staticlm train path/to/tensor_parallel.yaml
```

モデルを組み立てたあと、`staticlm.tensor_parallel.shard_model` が `BODY_PLANS` の plan で分けます。

| 部分 | 分け方 |
|---|---|
| attention(`llama`、`lfm2`) | query・key・value の射影は head ごと、出力の射影は入力側で分ける。`lfm2` の head ごとの query・key の norm は分けず、勾配をグループで足す |
| feed-forward | gate と up の射影は列、down の射影は行で分ける |
| `lfm2` の短い畳み込み | 入力の射影の B・C・x の各部分と畳み込みのチャネル。出力の射影は行で分ける |
| `learned` の出力層とその loss | 語彙で分ける。loss は logits を集めずに、分けたまま softmax を求める |
| ほか(入力層、norm、rotary の表、ほかの出力層) | 全プロセスが丸ごと持つ |

結果は、同じ `global_batch_size` の 1 プロセスの run と丸め誤差の範囲で一致します。テストでは、2 種類の本体と、分ける出力層・分けない出力層のそれぞれを、勾配累積・clipping・評価つきで CPU の 2 プロセスと 1 プロセスで学習し、loss、勾配の norm、optimizer の統計、トークン数、保存した重みを比べています。保存したモデルは分かれておらず、1 プロセスで読めます。

制約(満たさないとエラー):

- モデルは `StaticLMForCausalLM` で、Transformer は `llama` か `lfm2`。attention の head 数と key/value の head 数(`lfm2` では hidden size も)が `tp_size` で割り切れること。
- `tp_size` はプロセス数と同じ。1 つのグループが 1 つの batch を読み、データ並列との併用には対応していません。`dp_replicate_size`、`dp_shard_size`、`cp_size`、`sp_size` は 1 のままにします。
- `use_muon`(Muon は重み行列全体を直交化する)、`deepspeed`、`torch_compile`(分けたモデルでは確かめていない)とは併用できません。accelerate 1.12 以降が必要です。
- 途中からの再開はできません。transformers は分けた重みを保存できますが、分けたモデルへ読み戻せません。`save_strategy: 'no'` にするか、重みだけを保存する `save_only_model: true` にします。`resume_from_checkpoint` はエラーです。
- `learned` の出力層では、全プロセスが行を持てるだけの `vocab_size` が必要です。
- 学習専用です。分けたモデルは各プロセスの分の logits を返すので、生成と評価は保存したモデルで行います。

accelerate が `parallelism_config` を受け付けるのは GPU のときだけで、CPU のプロセスでは accelerate のエラーになります。

GPU では 2 プロセスでしか測っていません。条件は、NVIDIA RTX PRO 6000 Blackwell 2 枚の 1 ノードで、幅 384、6 層の `lfm2` 本体です。全体 batch 128(512 トークンのブロック)、bf16、120 step を 2 回測りました。Tensor Parallel は毎秒 0.25M トークンで GPU 1 枚の 0.77 倍、DDP は 0.65M で 2.0 倍でした。この 3 つはどれもコンパイルしていません。`torch_compile` つきの DDP は 1.12M でしたが、コンパイルした GPU 1 枚は測っていないので、この値から DDP のスケーリングはわかりません。このサイズでは DDP のほうが速く、4 プロセスと最大のサイズでの比較は GPU が空くまで待ちます。float32(TF32 なし、全体 batch 64、200 step)では、loss は GPU 1 枚の run に沿いました。`lfm2` 本体は全 step で相対 1.3e-5 以内で、dev loss は 5.68111 対 5.68119 でした。同じ幅と深さの Llama 本体は 30 step まで 3e-7 以内で一致しました。その後、勾配の norm が跳ねた step で最大 2.4e-3 まで離れ、dev loss は 6.21822 対 6.22266 でした。この差は、その step で丸め誤差が増幅されたためと推定していますが、確かめてはいません。同じ設定を GPU 1 枚でもう一度走らせていないためです。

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

- **精度**: 例の設定は `"fp16": {"enabled": "auto"}` と `"bf16": {"enabled": "auto"}` なので、DeepSpeed は `fp16` と `bf16` に従います。`bf16: true` のとき、DeepSpeed の `bf16` は静的テーブルを含むモデル全体を bfloat16 にします。DeepSpeed を使わない Trainer の `bf16: true` は、重みとテーブルを float32 のまま、行列積だけを bfloat16 で計算します。DeepSpeed でこの挙動にするには、`bf16: false` にして、上の 2 項目を `"bf16": {"enabled": false}` と `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}` に置き換えます。`"auto"` の設定では、まだ速度を測っていません。
- **optimizer と scheduler は Trainer のもの**: `optimizer` か `scheduler` の節がある設定はエラーです。DeepSpeed が自分のものを作り、`optim` と `lr_scheduler_type` を無視してしまうためです。batch size と勾配の clip は `"auto"` にしてあり、Trainer が値を入れます。
- **DeepSpeed が入っていない**場合、`deepspeed` の指定は extra の名前を示すエラーになります。
- **設定は `deepspeed` で渡します**。accelerate 側で DeepSpeed を選ぶ(`accelerate config`、`accelerate launch --use_deepspeed`)とエラーになります。この場合 Trainer に設定が渡らず、ここに書いた検査がどれも働かないためです。

## torch.compile

`torch_compile: true` は Trainer の機能で、学習の前にモデルを `torch.compile` でコンパイルします。最初の数 step はコンパイルのぶん遅くなります。その後どれだけ速くなるかはモデルによります。リポジトリにある実測は、研究用の ReScan デコーダを GPU 1 枚、2 枚、4 枚で動かしたもので、[research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md#実測) にあります。

## 制約

- DeepSpeed のテスト(`tests/cli/test_deepspeed.py`)は、Linux、CUDA の GPU 2 枚以上、extra が必要で、それ以外の環境では skip されます。GPU のノードで実行してください。

## ライブラリに任せたものと StaticLM が持つもの

| 部分 | 担当 |
|---|---|
| プロセスの起動、DDP、勾配の all-reduce | `torchrun` / `accelerate launch`、Trainer |
| トークン化をノードごとに 1 回にする、ブロックを rank に配る | transformers(`main_process_first`)、accelerate(sampler の分割。`streaming` では `DataLoaderDispatcher` か `IterableDatasetShard`) |
| ZeRO、保存時の重みの集約 | `TrainingArguments.deepspeed` 経由の DeepSpeed |
| コンパイル | Trainer の `torch_compile` |
| `global_batch_size` | StaticLM: Trainer に全体の batch の設定がないため |
| Tensor Parallel の層とデバイスの mesh | transformers の tensor parallel の plan と style、accelerate の `ParallelismConfig` |
| `llama` と `lfm2` の本体の plan、語彙で分けた loss、グループで 1 回だけ数える評価 | StaticLM(`staticlm.tensor_parallel`、`StaticLMTrainer.evaluation_loop`): transformers の `lfm2` の plan はトークンの表しか分けず、accelerate の `gather_for_metrics` はグループの各プロセスの分を別々に数えるため |
| DeepSpeed の `optimizer` / `scheduler` の節、DeepSpeed の未導入を止める | StaticLM: 止めないと黙って無視されるか、遅れて失敗するため |
| 同じ batch を読む Tensor Parallel の rank を 1 回だけ数える throughput の指標 | StaticLM: Trainer のトークン数は全 rank を足すため |
