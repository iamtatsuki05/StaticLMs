# CPU での速い生成

`StaticLMGenerator` は、保存した `StaticLMForCausalLM` で、名前で選んだ backend を使って文を生成します。`onnx` の backend は ONNX に書き出したモデルを ONNX Runtime で動かすもので、CPU での decode の 1 step が PyTorch より速く、greedy では同じトークン列を返します。

```python
from transformers import AutoTokenizer

from staticlm import StaticLMGenerator

tokenizer = AutoTokenizer.from_pretrained('path/to/model')
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx')
ids = tokenizer(['The weather is'], return_tensors='np')['input_ids']
print(tokenizer.batch_decode(generator.generate(ids, max_new_tokens=64)))
```

`generate` は prompt と新しいトークンを numpy の配列で返します(`StaticLMForCausalLM.generate` は tensor で返します)。`do_sample=True` を渡さなければ greedy です。

## backend の選び方

| `backend` | モデルを動かすもの | install | 用途 |
|---|---|---|---|
| `torch`(既定) | PyTorch。`StaticLMForCausalLM.from_pretrained` で読み、キャッシュ付きの forward を呼ぶ | 追加なし | `generate` と同じ greedy の列。PyTorch が使える device ならどこでも |
| `onnx` | ONNX Runtime。`onnx/model.onnx` を読む | `pip install 'staticlm[onnx]'` | CPU での速い生成 |

x86 の CPU(AMD EPYC 7313P、batch 1、greedy、乱数の重み)で、基準の構成(入力も出力も `learned`、幅 256 の GPT-2 の 4 層、語彙 29,528)の decode 1 step は、この形で書き出したモデルを ONNX Runtime の 1 スレッドで動かすと 1.6 ms、PyTorch の `generate` では 4.0 ms でした。数字に頼る前に、自分のモデルとスレッド数で測ってください。

どちらの backend もトークンを同じ方法で選びます。backend が次のトークンのスコアを出し、`StaticLMGenerator` が numpy で選びます。`torch` の greedy の列は `StaticLMForCausalLM.generate` と同じです。`do_sample=True` では、スコアを `temperature` で割り、上位 `top_k` 個と、確率の和が `top_p` 以上になる最少のトークンだけを残して、`numpy.random.default_rng(seed)` で引きます。同じ backend なら同じ seed で同じ列になります。backend の間ではスコアが 1e-6 ほど違うので、確率がほぼ並ぶところで別のトークンを引くことがあり、torch で引く `generate` の列とも一致しません。

行は、checkpoint の `eos_token_id` か、渡した `eos_token_id` で終わります。終わった行は、`generate` と同じく、全部の行が終わるまで pad のトークンで埋めます。

次のものは扱いません。

- pad を含む batch。行の長さはそろえます。`attention_mask` に 0 があると `ValueError` です。
- prompt と新しいトークンが Transformer の `max_position_embeddings` より多くの位置を要るとき。生成の前に `ValueError` です。
- beam search、stopping criteria、`repetition_penalty`。generation config のほかの設定は読みません。
- masked 言語モデル。

## ONNX への書き出し

`export_onnx_model` は保存したモデルを書き出し、そのディレクトリに 2 つのファイルを書きます。

```python
from staticlm import export_onnx_model

export_onnx_model('path/to/model')
```

- `onnx/model.onnx`: モデルの forward。過去の key と value を入力に、現在の key と value を出力に持ちます。batch の大きさ、入力の長さ、過去の長さは動的なので、同じ graph に prompt 全体を 1 回で流し、その後 1 回に 1 トークンずつ流します。float32 で、dynamo の exporter(`torch.onnx.export(..., dynamo=True)`)、opset 20 で書き出します。ONNX Runtime 1.20 以降で動きます。
- `onnx/export_config.json`: opset、torch・onnx・onnxscript・onnxruntime の版、入力と出力の名前。

`export_onnx_model('user/model', push_to_hub=True, create_pr=True)` は Hugging Face Hub のモデルを書き出し、そのリポジトリに `onnx/` を upload します。`create_pr` を付けると pull request になります。

`StaticLMGenerator.from_pretrained(..., backend='onnx')` は、sentence-transformers と同じく、ONNX のファイルをモデルの root、次に `onnx/` の下で探します。無ければメモリ上で書き出して warning を出し、次に読むときに書き出し直さないよう `export_onnx_model` で保存するよう案内します。重みが 2 GiB 以上のモデルは書き出せません(ONNX の external data が要り、書き出しはそれを書きません)。

extra `onnx` は onnxruntime、onnx、onnxscript を入れます。2026-12-02 の時点で onnxruntime には Python 3.15 の wheel がありません。この backend には Python 3.12〜3.14 を使ってください。

## onnx の backend の設定

`model_kwargs` で渡します。名前は、sentence-transformers にあるものはそれに合わせています。

| key | 既定 | 意味 |
|---|---|---|
| `file_name` | `model.onnx` | ONNX のファイル。root か `onnx/` の下。`onnx/other.onnx` のような path でも書ける |
| `provider` | `CPUExecutionProvider` | ONNX Runtime の execution provider |
| `export` | `False` | ONNX のファイルがあっても PyTorch の重みから書き出す |
| `num_threads` | ONNX Runtime の既定 | ONNX Runtime の `intra_op_num_threads` |

```python
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx', model_kwargs={'num_threads': 2})
```

`torch` の backend では、`model_kwargs` は `StaticLMForCausalLM.from_pretrained` の引数(`dtype` など)です。

## スレッド数

batch 1 では、スレッドを増やすほど速いとは限りません。decode の 1 step は小さな行列とベクトルの積がいくつかで、スレッドにはそれ自体の負担があります。上の x86 の CPU で、以前に試した 1 トークンの step を固定の形で書き出した graph(`export_onnx_model` が書く graph とは別。こちらのスレッド数ごとの速さは x86 ではまだ測っていません)では、基準の構成は 4 スレッド(1 step 0.75 ms、1 スレッドでは 1.61 ms)、小さな出力層(学習する列 64 の `small_only` など)は 2 スレッド(0.64 ms、1 スレッドでは 0.76 ms)が最速でした。ここから始めて、自分のマシンで測ってください。ONNX Runtime の既定は物理コアをすべて使い、2 や 4 より遅いことがあります。

## backend を足す

[extending.md](extending.md#生成の-backend-を足す) を見てください。
