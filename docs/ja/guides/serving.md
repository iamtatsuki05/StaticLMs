# HTTP での公開

`staticlms serve` は保存済みの因果言語モデルを `StaticLMGenerator` で読み込み、OpenAI 互換の `/v1/completions` API を HTTP で公開するコマンドです(transformers のモデルに対する `transformers serve` に相当します)。実行には FastAPI と Uvicorn を含む `serve` extra が必要です。

```bash
pip install 'staticlms[serve] @ git+https://github.com/iamtatsuki05/StaticLMs.git'
```

学習済みモデルを指定して起動し、completion を 1 件取得する例を示します。ここでは出力層を int8 に量子化した `onnx` backend を使います([CPU での速い生成](generation.md) を参照)。

```bash
staticlms serve outputs/lm_static --backend onnx --quantize output --port 8000
curl localhost:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"prompt": "The history of", "max_tokens": 64}'
```

```json
{
  "id": "cmpl-...",
  "object": "text_completion",
  "created": 1796269260,
  "model": "outputs/lm_static",
  "choices": [{"index": 0, "text": "the world, and the history of ...", "finish_reason": "length", "logprobs": null}],
  "usage": {"prompt_tokens": 3, "completion_tokens": 64, "total_tokens": 67}
}
```

OpenAI の Python クライアントからは `base_url='http://localhost:8000/v1'` と任意の `api_key` を指定して呼び出せます。全引数の一覧は `staticlms serve --help` で確認でき、`staticlms train` と同じく設定ファイルでも渡せます(JSON Schema は `staticlms schema serve` で出力できます)。backend 関係の引数は `staticlms eval --backend` と共通です。

## API

- `POST /v1/completions`: prompt の続きを生成します。リクエストとレスポンスの仕様は FastAPI が `/docs` に表示します。
- `GET /v1/models`: 起動時の `model_name_or_path` を ID としてモデル 1 件を返します。リクエスト側で `model` を指定する場合はこの ID と一致させる必要があり、異なると 404 になります。
- `GET /health`: `{"status": "ok"}` を返します。

chat template を持たないベース言語モデルを対象としているため、chat 用のエンドポイントはありません。数百トークンの生成は 1 秒未満で完了するため、streaming にも対応していません。

リクエストでは OpenAI completions API の以下の field と `top_k` を指定できます。

| field | 既定値 | 意味 |
|---|---|---|
| `prompt` | 必須 | 文字列または文字列のリスト。[CPU での速い生成](generation.md) と同じく特殊トークンなしでトークン化します。トークン ID の配列は受け付けません。 |
| `max_tokens` | 16 | 追加で生成するトークン数の上限。`prompt のトークン数 + max_tokens - 1` がモデルの `max_position_embeddings` 以下である必要があり、超えると各数値を添えて 400 を返します。 |
| `temperature` | なし | `0` で greedy、`0.01`〜`2` で sampling になります。`0` より大きく `0.01` 未満の値は greedy とみなさず 400 を返します。 |
| `top_p`、`top_k` | なし | `StaticLMGenerator.generate` と同じサンプリング条件です。`temperature` を省いて指定すると、checkpoint の temperature(generation config に設定がなければ `1`)で sampling します。 |
| `seed` | なし | sampling の乱数シード。同じリクエストを同じ seed で送ると同じ文字列が返ります。 |
| `n` | 1 | prompt ごとに生成する completion の数。 |

`temperature`、`top_p`、`top_k` をすべて省略した場合は、`generate` と同じく checkpoint の generation config に従います(`do_sample` が有効でなければ greedy です)。既定で `temperature=1` の sampling を行う本家 OpenAI API とはこの点が異なります。

各 choice の `text` には decode した prompt に新しく加わる文字列が入ります(特殊トークンや終了トークンは除かれます)。prompt の decode 結果に `text` を連結すると全体の decode 結果と一致し、WordPiece tokenizer での空白やサブワードの結合もそのまま保たれます。`finish_reason` は終了トークン(`generation_config.eos_token_id`)に到達すると `stop`、`max_tokens` に達すると `length` になります。

各 prompt の先頭には学習時に各テキストの先頭へ置かれた開始トークン(特殊トークン付きで学習した potion モデルでは `[CLS]`)がモデルの `config.json` の記録に従って付与されます。記録がない古いモデルでは起動時に `--add_start_token true` または `false` を指定してください([前処理と後処理を入れた文字列の生成](generation.md#前処理と後処理を入れた文字列の生成) を参照)。`usage` は開始トークンを含む prompt のトークン数を prompt ごとに 1 回数え、生成トークン数は終了トークンを含めて全 choice の合計を数えます。prompt のリストや `n >= 2` を渡した場合、`choices[i * n + j]` が `i` 番目の prompt の `j` 番目の completion です。トークン数が等しい行は 1 つの batch にまとめて `generate` で処理されます。

未対応の field(`stream`、`logprobs`、`stop`、`echo`、`suffix`、`best_of`、`logit_bias`、`presence_penalty`、`frequency_penalty`、`stream_options`、`user`、および OpenAI にない field)が送られた場合、サーバは無視せず field 名を添えて 400 を返します。ただし全 field を常に送信するクライアントとの互換性のため、挙動を変えない既定値(`null`、`false`、`0`、`best_of` の `1`、`logit_bias` の `{}`)であれば受け付けます。エラー応答は OpenAI と同じ `{"error": {"message": ..., "type": ...}}` 形式です。

## 前処理と後処理

`--preprocess` と `--postprocess` を指定すると、Python の `StaticLMTextGenerator` と同じ仕組みで tokenizer の前後に自作の関数を挟めます([CPU での速い生成](generation.md#前処理と後処理を入れた文字列の生成) を参照)。`preprocess(prompt)` はリクエスト内の各 prompt に対してトークン化の前に呼ばれ、`postprocess(prompt, completion)` は各 choice の decode 後に元の prompt とあわせて呼ばれます。まずモジュールに関数を定義します。

```python
# my_processors.py
import re


def as_question(prompt: str) -> str:
    return f'question: {prompt} answer:'


def sentence_case(prompt: str, completion: str) -> str:
    text = re.sub(r'(^|[.!?]\s+)([a-z])', lambda match: match[1] + match[2].upper(), prompt + completion)
    return text[len(prompt) :]
```

コマンドラインまたは設定ファイルで、それぞれ `module:function` の形式で渡します。

```bash
export PYTHONPATH=.
staticlms serve outputs/lm_static --preprocess my_processors:as_question --postprocess my_processors:sentence_case
```

サーバはモデルの読み込みより前、引数を解析する段階でこれらを import します。指定が `module:function` の形式でない場合(モジュール直下の関数名のみ指定でき、クラスの属性は指定できません)、モジュールの検索や import に失敗した場合、または対象が関数でない場合は、引数名を示して起動を中止します。サーバはカレントディレクトリを自動では検索しないため、モジュールの置き場所を `PYTHONPATH` に追加してください。既定の `max_running_requests` でも複数スレッドから同時に呼ばれるため、スレッドセーフに実装する必要があります。

import されたモジュールはサーバと同じプロセス・同じ権限で実行されるため、信頼できるコードだけを指定してください(リクエスト側から関数は指定・変更できません)。`usage.prompt_tokens` が数えるのは前処理後の prompt トークン数と開始トークンです。関数が例外を送出するか `str` 以外を返すと、そのリクエストは 500 になりサーバのログに原因が出力されます。未指定(既定)の場合は前節のとおりトークン化と decode のみを行います。

大文字・小文字を区別しないモデル向けに、大文字を復元する後処理 `staticlms.truecasing:restore_case` が同梱されています(メモリ使用量・処理時間・復元範囲は [大文字を戻す](generation.md#大文字を戻す) を参照)。これを指定すると、引数検証の段階で言語モデルの読み込みや最初のリクエストより前に統計モデル(約 0.9 秒、約 520 MB)が読み込まれます。`truecase` extra が入っていない場合は、`postprocess` と必要なパッケージ名を示すエラーを出して起動を止めます。

```bash
staticlms serve outputs/lm_static --postprocess staticlms.truecasing:restore_case
```

## 同時のリクエスト

読み込んだ 1 つのモデルが全リクエストを処理します。後述の `continuous_batching` を使わない場合、同時に実行するリクエスト数は最大 `max_running_requests` 件(既定 1)で、各リクエストが専用スレッド上で重みを共有しつつ独自のキャッシュを持つ構成です。上限を超えたリクエストは到着順に待機します。実行中と待機中の合計が `max_concurrent_requests` 件(既定 512、名前と既定値は `text-embeddings-inference` と共通)を超えたときの応答は 503 です。1 リクエストあたりの completion 数(`prompt 数 × n`)は最大 `max_client_batch_size` 件(既定 32)で、超えると 400 になります。

`onnx` backend のスレッド数 `num_threads` は既定では「4」と「プロセスが使用可能な CPU 数」の小さい方です。負荷に応じて次の構成を使い分けます。

- 1 リクエストずつ処理する場面: 既定のままにします。1 リクエストが全スレッドを使うため応答遅延が最小になります。
- 複数クライアントを並列処理する場面: `--num_threads 1 --max_running_requests <コア数>` とし、実行中の各リクエストに 1 スレッドずつ割り当てます。単発の応答は遅くなりますが、CPU 全体のスループットが伸びます。
- ONNX で多数の同時リクエストを処理する場面: `--backend onnx --continuous_batching` を使い、実行中の行を 1 つの batch にまとめて進めます(次節を参照)。

まず Intel Xeon Gold 6226R(4 コア、論理 CPU 8)で `StaticLMGenerator` 単体を計測した結果です。幅 256・4 層の学習済み GPT-2(出力層 int8)で greedy に 256 トークンずつ生成したときの、全並列実行を合計した秒間トークン数を示します。

| | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 1 つずつ生成、4 スレッド | 857 | | | | |
| 1 つずつ生成、1 スレッド | 543 | | | | |
| 同時に生成(1 スレッドの session 1 つを共有し、スレッドとキャッシュは個別) | | 938 | 1,533 | 2,232 | 2,314 |

1 スレッドの session 1 つで 8 件を並列実行すると、4 スレッドで 1 件ずつ実行する場合の 2.6 倍の秒間トークン数が出ました。次に Apple M1 Max(性能コア 8、効率コア 2)で HTTP サーバ全体を計測した結果を示します。同じ構成のモデルに `--backend onnx --quantize output` を指定し、1 リクエストあたり greedy で 64 トークン生成、各クライアントから 32 リクエストを連続送信したときの合計スループットです。

| クライアント数 | 既定(4 スレッド、同時実行 1) | `--num_threads 1 --max_running_requests 8` |
|---|---|---|
| 1 | 2.9 リクエスト/秒、188 トークン/秒 | 7.6 リクエスト/秒、485 トークン/秒 |
| 4 | 3.8 リクエスト/秒、245 トークン/秒 | 17.6 リクエスト/秒、1,126 トークン/秒 |
| 16 | 4.2 リクエスト/秒、268 トークン/秒 | 26.5 リクエスト/秒、1,698 トークン/秒 |

この計測中は別処理によりマシンの load average が 150〜270 だったため、4 スレッド設定では競合が起き、クライアント数 1 でも 1 スレッド設定より遅くなりました。アイドル状態の環境では上の Xeon の結果どおり、クライアント 1 件の遅延は既定設定が最小になります。モデルのディレクトリに `onnx/model_qint8_output.onnx` を保存済みの場合、起動コマンドから `/health` が応答するまでの時間は 8.3 秒と 12.7 秒でした。

ONNX Runtime は 1 つの session を複数スレッドから同時に実行でき、各スレッドが独自の key / value キャッシュを持つため、同時実行でも単独実行と同じトークン列が得られます。`torch` backend も同様に共有モジュールの `forward` を inference mode で実行しますが、スレッド数は `--num_threads` ではなく PyTorch 側の設定(`torch.set_num_threads` や `OMP_NUM_THREADS`)に従うため、複数リクエストを同時実行する際は 1 に設定してください。

### Continuous batching

`--backend onnx --continuous_batching` を指定すると、リクエストごとにスレッドを分ける代わりに 1 つのスレッドが実行中の全リクエストの行を 1 つの batch に束ね、1 step ごとに 1 トークンずつ decode します。新規リクエストの prompt は同じスレッド上で decode step の合間に単独で計算されるため、長い prompt が来ると実行中の行の次 step はその分だけ後ろにずれます。その後は batch に合流し、生成が終わった行から順に完了して外れるため、短いリクエストが長いリクエストの完了を待つことはありません。

同時に decode する行数は最大 `max_batch_size` 個(既定 32、`max_client_batch_size` 以上)で、収まらないリクエストは到着順に待機します。実行中の行がないときに届いた最初のリクエストは、後続リクエストと合流するため最大 `max_batch_wait_ms` ミリ秒(既定 0)待機します。このモードでは `max_running_requests` は使わないため 1 のままにしてください。`torch` backend との併用や、`--continuous_batching` なしでの `max_batch_size`・`max_batch_wait_ms` の指定はエラーになります。長いリクエストが完了するとキャッシュバッファも縮小するため、一度長い prompt が来ても以降の step が広がったままにはなりません。

各行は自身の位置と履歴だけを参照するため、float の graph では単独実行とのスコア差は浮動小数点の丸め誤差にとどまり、上位候補が僅差でない限り同じトークンが選ばれます。テストでは prompt 長・`n`・seed 付き sampling 設定が異なる複数リクエストを同時投入し、全行が収まる条件と待機が発生する条件の両方で batch なし engine と全 choice の一致を検証済みです。一方 `--quantize` では ONNX Runtime が batch 全体の活性化値に対して 1 つの scale を計算します。そのため同じ batch に同居した他リクエストによってスコアがわずかに変化し、僅差の場面では選ばれるトークンが変わることがあります。

Apple M1 Max(10 CPU)で HTTP を介さずサーバ内部の engine を直接駆動した計測結果です。モデルは `lfm2` 本体(4 層、幅 256)・入力 `static_small`・語彙 29,528 トークンの `learned` 出力と同じ形状を持つ乱数重みモデルです(1 step の計算時間は形状だけで決まります)。float の graph を使い、prompt 16 トークン・新規生成 32 トークン・greedy・`max_batch_size` 32 で、ポアソン到着の 96 リクエスト(1 行目のみ 1 件ずつ逐次 12 リクエスト)を各 engine 交互に 2 ラウンド計測しました(別処理による load average は 7〜100)。

| 1 秒あたりの到着 | 既定(4 スレッド、同時 1 リクエスト) | `--num_threads 1 --max_running_requests 4` | `--continuous_batching`(4 スレッド) |
|---|---|---|---|
| 1 つずつ | 796 / 1,061 トークン/秒, 40 / 30 ms | 684 / 706, 46 / 45 ms | 978 / 1,050, 32 / 30 ms |
| 8 | 229 / 258, 33 / 32 ms | 229 / 258, 48 / 46 ms | 228 / 257, 35 / 34 ms |
| 32 | 955 / 1,045, 85 / 137 ms | 958 / 1,065, 55 / 54 ms | 961 / 1,065, 37 / 38 ms |
| 128 | 1,036 / 947, 1,030 / 1,161 ms | 1,982 / 1,851, 350 / 408 ms | 3,591 / 3,164, 102 / 155 ms |
| 512 | 1,025 / 1,076, 1,359 / 1,314 ms | 1,900 / 1,996, 704 / 665 ms | 4,522 / 4,603, 322 / 345 ms |

各セルは 2 ラウンド分の「run 全体の秒間新規トークン数」と「リクエスト遅延の中央値」です。到着率 8 と 32 では全 engine が到着に追いつき、32 では continuous batching の遅延中央値が最小でした。到着率 512 の高負荷下では continuous batching が既定の 4.3 倍、リクエストあたり 1 スレッド設定の 2.3 倍のスループットを出し、遅延中央値も 0.24〜0.52 倍に抑えました。`max_batch_wait_ms` が 0 のため単独リクエストでも遅延は増えません。同条件で `--quantize output` を付けた到着率 512 の計測では、continuous batching が 4,738 / 5,847 トークン/秒、既定が 1,257 / 1,583、リクエストあたり 1 スレッドが 2,739 / 3,081 でした。単独リクエストの遅延は 20 ms 対 21 ms でした。

## 運用

サーバ単体には認証も TLS もなく、既定では `127.0.0.1` で待ち受けます。外部マシンに公開する場合は、前段に認証と TLS を担う reverse proxy(nginx、Caddy、クラウドの load balancer など)を置き、`--host` には proxy からしか到達できないアドレスを指定してください。

loopback アドレスで待ち受ける場合、サーバは `Host` ヘッダが `localhost` または `127.0.0.1`・`[::1]` などの loopback アドレス(port は任意)であるリクエストだけを受け付け、ブラウザ経由の DNS rebinding 攻撃を防ぎます。それ以外のアドレスを指定した場合は意図的な公開とみなして `Host` を検査しません。`--host 0.0.0.0` も検査対象外になるため、コンテナの port をホスト側の loopback のみに公開している構成でも同一マシン上の Web ページから DNS rebinding で到達し得ます。その構成では proxy 側で `Host` を検査してください。また `Content-Type` が `application/json` 以外の `POST` には 415 を返します。ブラウザはフォーム形式の body を事前確認なしで別サイトへ送信できますが、JSON の送信にはサーバが応答しない preflight のリクエストが必要になるためです。

正規の JSON リクエストであっても、未認証のクライアントに公開すれば計算負荷やメモリ消費は発生します。リクエスト body が `payload_limit` バイト(既定 2,000,000、名前と既定値は `text-embeddings-inference` と共通)を超えると、JSON 解析の前に `Content-Length` または受信バイト数で打ち切って 413 を返し、1 リクエストがトークン化で消費する時間とメモリを抑えます。ただし既定値の 2 MB でも、モデルの長さ上限で弾かれるまでに数秒と数百 MB を消費し得るため、`payload_limit` は実際の prompt 長に合わせて下げてください。1 リクエストの CPU 負荷は `prompt 数 × n × max_tokens` に比例し、`max_client_batch_size` と `max_position_embeddings` が上限になります。メモリ上の保持リクエスト数は `max_concurrent_requests` で制限され、一度始まったリクエストはクライアント切断後も最後まで実行されます。
