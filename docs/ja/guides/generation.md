# CPU での速い生成

`StaticLMGenerator` は、保存した `StaticLMForCausalLM` で、名前で選んだ backend を使って文を生成します。`onnx` の backend は ONNX に書き出したモデルを ONNX Runtime で動かすもので、CPU での decode の 1 step が PyTorch より速く、float32 の checkpoint なら greedy で同じトークン列を返します。

```python
from transformers import AutoTokenizer

from staticlm import StaticLMGenerator

tokenizer = AutoTokenizer.from_pretrained('path/to/model')
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx')
# tokenizer が既定で付ける [SEP] を prompt の末尾に付けない。
ids = tokenizer(['The weather is'], add_special_tokens=False, return_tensors='np')['input_ids']
print(tokenizer.batch_decode(generator.generate(ids, max_new_tokens=64)))
```

`generate` は prompt と新しいトークンを numpy の配列で返します(`StaticLMForCausalLM.generate` は tensor で返します)。

[examples/generate_onnx.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/generate_onnx.py) は、保存したモデルを書き出し、同じ prompt から両方の backend で生成して、それぞれの時間とトークン列が一致するかを表示します。

## backend の選び方

| `backend` | モデルを動かすもの | install | 用途 |
|---|---|---|---|
| `torch`(既定) | PyTorch。`StaticLMForCausalLM.from_pretrained` で読み、キャッシュ付きの forward を呼ぶ | 追加なし | `generate` と同じ greedy の列。PyTorch が使える device ならどこでも |
| `onnx` | ONNX Runtime。`onnx/model.onnx` を読む | `pip install 'staticlm[onnx]'` | CPU での速い生成 |

x86 の CPU(AMD EPYC 7313P、4 物理コア)での decode 1 step の ms です。条件は、学習済みの重み(FineWeb を 1 周、入力は `static_small`、幅 256 の GPT-2 の 4 層)、batch 1、greedy、prompt 16 トークン、新しいトークン 256、prompt の step を除外、7 回の中央値、onnxruntime 1.32.0、torch 2.15.0 です。計測中の node の load average は 5.4〜6.3 で、スレッドを増やした結果はこの影響を受けます。どの変種も `generate` と同じ列を出しました。

| 出力層 | `generate` 1 スレッド | `torch` 1 スレッド | `onnx` 1 スレッド | `onnx` 2 スレッド | `onnx` 4 スレッド |
|---|---|---|---|---|---|
| `learned` | 4.00 | 3.78 | 1.71 | 1.11 | 0.81 |
| `small_only`、学習する列 128 | 2.77 | 2.58 | 0.99 | 0.84 | 0.70 |
| `small_only`、学習する列 64 | 1.96 | 1.83 | 0.66 | 0.55 | 0.68 |
| `static`、potion-base-2M の行を長さ 1 にしたもの | 2.02 | 1.89 | 0.66 | 0.52 | 0.66 |

`onnx` は 1 スレッドで `generate` の 2.3〜3.1 倍、最良のスレッド数では 3.6〜4.9 倍の速さでした。PyTorch はスレッドを増やしても速くなりませんでした。数字に頼る前に、自分のモデルとマシンで測ってください。

どちらの backend もトークンを同じ方法で選びます。backend が次のトークンのスコアを出し、`StaticLMGenerator` が numpy で選びます。`torch` の greedy の列は `StaticLMForCausalLM.generate` と同じです。`onnx` の列が同じになるのは float32 の checkpoint のときです。書き出しは float32 で、`torch` は保存された dtype のまま動くので、bfloat16 の checkpoint では列が変わることがあります。

`do_sample`、`temperature`、`top_k`、`top_p` を渡さなければ、checkpoint の generation config の値を使い、そこにも無ければ transformers の既定を使います。`generate` と同じく、sampling しなければ greedy で、sampling するときの `top_k` は 50 です。sampling では、スコアを `temperature` で割り、上位 `top_k` 個(0 なら全部)と、確率の和が `top_p` 以上になる最少のトークンだけを残して、`numpy.random.default_rng(seed)` で引きます。残す最後のトークンと同点のトークンもすべて残します(transformers は sort で先に来たものを残します)。同じ backend なら同じ seed で同じ列になります。backend の間ではスコアが 1e-6 ほど違うので、確率がほぼ並ぶところで別のトークンを引くことがあり、torch で引く `generate` の列とも一致しません。

行は、checkpoint の `eos_token_id` か、渡した `eos_token_id` で終わります。終わった行は、`generate` と同じく、全部の行が終わるまで pad のトークンで埋めます。

次のものは扱いません。

- pad を含む batch。行の長さはそろえます。`attention_mask` に 0 があると `ValueError` です。
- prompt と新しいトークンが Transformer の `max_position_embeddings` より多くの位置を要るとき。生成の前に `ValueError` です。
- generation config のほかの設定のうち、`generate` の結果を変えるもの。`repetition_penalty`、`no_repeat_ngram_size`、`bad_words_ids`、`sequence_bias`、`min_length`、`min_new_tokens`、`forced_bos_token_id`、`forced_eos_token_id`、`suppress_tokens`、`begin_suppress_tokens`、`exponential_decay_length_penalty`、`remove_invalid_values`、`guidance_scale`、`watermarking_config`、`min_p`、`top_h`、`typical_p`、`epsilon_cutoff`、`eta_cutoff`、beam search などほかの decoding、`num_return_sequences`、`max_time`、`stop_strings` です(一覧は `UNSUPPORTED_GENERATION_SETTINGS`)。`generation_config.json` がこれを設定している checkpoint では、`from_pretrained` が `ValueError` を出します。file から外すか、`StaticLMForCausalLM.generate` を使ってください。
- masked 言語モデル。

## ONNX への書き出し

`export_onnx_model` は保存したモデルを書き出し、そのディレクトリに 2 つのファイルを書きます。

```python
from staticlm import export_onnx_model

export_onnx_model('path/to/model')
```

- `onnx/model.onnx`: モデルの forward。過去の key と value を入力に、現在の key と value を出力に持ちます。batch の大きさ、入力の長さ、過去の長さは動的なので、同じ graph に prompt 全体を 1 回で流し、その後 1 回に 1 トークンずつ流します。float32 で、dynamo の exporter(`torch.onnx.export(..., dynamo=True)`)、opset 20 で書き出します。ONNX Runtime 1.20 以降で動きます。
- `onnx/export_config.json`: opset、torch・onnx・onnxscript・onnxruntime の版、入力と出力の名前、書き出し元の `model.safetensors` の SHA-256。

`export_onnx_model('user/model', push_to_hub=True, create_pr=True)` は Hugging Face Hub のモデルを書き出し、そのリポジトリに `onnx/` を upload します。`create_pr` を付けると pull request になります。

`StaticLMGenerator.from_pretrained(..., backend='onnx')` は、sentence-transformers と同じく、ONNX のファイルをモデルの root、次に `onnx/` の下で探します。無ければメモリ上で書き出して warning を出し、次に読むときに書き出し直さないよう `export_onnx_model` で保存するよう案内します。重みが 2 GiB 以上のモデルは書き出せません(ONNX の external data が要り、書き出しはそれを書きません)。

次の ONNX のファイルは `ValueError` で断ります。メッセージは、書き出し直すか `model_kwargs={'export': True}` を渡すよう案内します。

- 横に `export_config.json` が無いもの、または config の opset が違うもの。
- モデルの `model.safetensors` が書き出し元と違うもの。たとえば同じディレクトリに学習を続けて保存したときです。ローカルのディレクトリではファイルの SHA-256 を比べます。Hub では、Hub がそのファイルに記録している hash を、ダウンロードせずに比べます。Hub に届かないとき(offline や、インターネットに出られない計算ノード)は比べません(cache の 1 つの revision のファイルは 1 つの commit のものです)。
- 入力と出力が `export_onnx_model` の書くものと違うもの。

インターネットに出られない計算機では `HF_HUB_OFFLINE=1` を立ててください。立てないと、huggingface_hub が cache を読む前に Hub への最初の問い合わせを retry し、cache にあるモデルの読み込みが 1 回の計測で約 23 秒待たされました。

extra `onnx` は onnxruntime、onnx、onnxscript を入れます。2026-12-02 の時点で onnxruntime には Python 3.15 の wheel がありません。この backend には Python 3.12〜3.14 を使ってください。

## onnx の backend の設定

`model_kwargs` で渡します。名前は、sentence-transformers にあるものはそれに合わせています。

| key | 既定 | 意味 |
|---|---|---|
| `file_name` | `model.onnx` | ONNX のファイル。root か `onnx/` の下。`onnx/other.onnx` のような path でも書ける |
| `provider` | `CPUExecutionProvider` | ONNX Runtime の execution provider |
| `export` | `False` | ONNX のファイルがあっても PyTorch の重みから書き出す |
| `num_threads` | 4 と、プロセスが使える CPU の数の小さいほう | ONNX Runtime の `intra_op_num_threads`。`0` で ONNX Runtime の既定になる。[スレッド数](#スレッド数) を参照 |

```python
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx', model_kwargs={'num_threads': 2})
```

`torch` の backend では、`model_kwargs` は `StaticLMForCausalLM.from_pretrained` の引数(`dtype` など)です。

## スレッド数

`onnx` の backend は、既定では ONNX Runtime を 4 と、プロセスが使える CPU の数の小さいほうのスレッド数で動かします。使える CPU は、プラットフォームに CPU affinity があればそれ(Linux)、なければマシンの全 CPU です。`num_threads=0` で選べる ONNX Runtime 自身の既定は、マシンの物理コアごとにスレッドを 1 つ立て、それぞれをコアに固定します。Slurm のジョブ、CPU セットを指定したコンテナ、`taskset` の下のように、プロセスが CPU の一部しか使えないとき、この既定は遅く、ONNX Runtime は固定できなかったスレッドごとに `pthread_setaffinity_np failed` を出力します。スレッド数を明示すると、どのスレッドも固定しません。

学習済みの重み(float32)、batch 1、prompt 16 トークン、新しいトークン 256、5 回の中央値、onnxruntime 1.32.0、呼び出し側でのスレッド固定なしで測った decode の 1 step の時間(ms)です。AMD の行は 2 回の計測の範囲です。

| マシン | 出力層 | ONNX Runtime の既定 | 1 スレッド | 4 スレッド | 8 スレッド |
|---|---|---|---|---|---|
| AMD EPYC 7313P、論理 CPU 32 のうち 16 を使用可 | `learned` | 4.53〜7.65 | 1.72〜1.74 | 0.79〜0.90 | 0.78〜0.84 |
| 同上 | `small_only`、学習する列 64 | 1.12〜1.31 | 0.76〜0.77 | 0.56〜0.70 | 0.75〜0.78 |
| Intel Xeon E5-2620 v4、論理 CPU 16 をすべて使用可 | `learned` | 2.08 | 4.42 | 2.21 | 2.07 |
| 同上 | `small_only`、学習する列 64 | 1.57 | 2.01 | 1.28 | 1.24 |
| Apple M1 Max、論理 CPU 10 をすべて使用可 | `learned` | 0.96 | 1.41 | 1.02 | 1.09 |
| 同上 | `small_only`、学習する列 64 | 0.69 | 0.78 | 0.72 | 0.67 |

各計測で最速の設定と比べると、ONNX Runtime の既定は、CPU を制限した環境で 1.6〜9.7 倍、マシン全体を使える環境で 1.0〜1.3 倍の時間がかかりました。4 スレッドはどの環境でも 1.0〜1.2 倍、1 スレッドは最大 2.2 倍です。batch 1 では、スレッドを増やすほど速いとは限りません。decode の 1 step は小さな行列とベクトルの積がいくつかで、スレッドにはそれ自体の負担があります。最速のスレッド数はマシンとモデルで変わります。このページの最初の計測では、学習する列 64 の `small_only` と potion-base-2M を読む `static` は 2 スレッドが最速でした。`num_threads` を 1、2、4、8 と `0` にして、自分の環境で測ってください。

## backend を足す

[extending.md](extending.md#生成の-backend-を足す) を見てください。
