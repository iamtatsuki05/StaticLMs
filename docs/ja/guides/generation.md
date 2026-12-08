# CPU での速い生成

`StaticLMGenerator` は保存済みの `StaticLMForCausalLM` を読み込み、名前で選んだ推論 backend(`'torch'` または `'onnx'`)でトークン列を生成します。`'onnx'` backend は ONNX に書き出したモデルを ONNX Runtime で動かす仕組みです。CPU での decode 1 step が PyTorch より速く、float32 の checkpoint なら greedy 生成で PyTorch と同じトークン列を返します。

```python
import numpy as np
from transformers import AutoTokenizer

from staticlms import StaticLMGenerator
from staticlms.special_tokens import prompt_start_ids

tokenizer = AutoTokenizer.from_pretrained('path/to/model')
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx')
# 学習のテキストと同じ始まり方にする: モデルが記録した開始トークン(特殊トークン付きで学習した potion では [CLS]、
# 特殊トークンなしならなし)、続けて prompt。後ろに付く [SEP] は付けない。
start = prompt_start_ids(generator.config, tokenizer, add_start_token=None)
ids = np.array([[*start, *tokenizer('The weather is', add_special_tokens=False)['input_ids']]])
print(tokenizer.batch_decode(generator.generate(ids, max_new_tokens=64)))
```

`generate` は prompt と新規生成トークンを連結した NumPy 配列を返します(`StaticLMForCausalLM.generate` が返す PyTorch tensor と同じ形状です)。

[examples/generate_onnx.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/generate_onnx.py) では保存済みモデルを ONNX に書き出し、同じ prompt を両方の backend で生成して実行時間とトークン列の一致を確認できます。

## 前処理と後処理を入れた文字列の生成

トークン ID の配列ではなく文字列を入出力したい場面で使うクラスが `StaticLMTextGenerator` です。内部で generator と tokenizer を保持し、指定があれば前後に自作の関数を挟めます。`preprocess(prompt)` は各 prompt に対してトークン化の前に呼ばれ、トークン化に渡す文字列を決める関数です。`postprocess(prompt, completion)` は decode 後の completion ごとに元の prompt とあわせて呼ばれ、最終的な出力文字列を返します。`staticlms serve` も内部で同じクラスを使ってリクエストを処理します([HTTP での公開](serving.md#前処理と後処理) を参照)。

`potion` などのモデルが使う tokenizer は大文字・小文字を区別しない WordPiece のため、入力は小文字に正規化され、モデルの出力も小文字になります。次の例では `preprocess` で prompt を定型テンプレートに入れ、`postprocess` で各文の先頭を大文字に戻しています。

```python
import re

from staticlms import StaticLMTextGenerator


def as_question(prompt: str) -> str:
    """Put the prompt into the template the model reads."""
    return f'question: {prompt} answer:'


def sentence_case(prompt: str, completion: str) -> str:
    """Capitalize the first letter of each sentence of the completion, including one that starts right after the
    prompt."""
    text = re.sub(r'(^|[.!?]\s+)([a-z])', lambda match: match[1] + match[2].upper(), prompt + completion)
    return text[len(prompt) :]


text_generator = StaticLMTextGenerator.from_pretrained(
    'path/to/model', backend='onnx', preprocess=as_question, postprocess=sentence_case
)
print(text_generator(['What is the capital of France?'], max_new_tokens=32))
```

各 prompt は次の順で処理されます。まず `preprocess` を通した文字列を特殊トークンなしで tokenizer にかけます(normalizer により小文字化されます)。その先頭に、学習データの各テキスト先頭に置かれていた開始トークンを付与します。具体的には、`add_special_tokens: true` で学習した `potion` モデルでは `[CLS]`、Llama の tokenizer では BOS、`add_special_tokens: false` で学習したモデルでは開始トークンなしとなり、末尾に終了トークンは付けません。続いてモデルが後続トークンを生成し、終了トークンまでの新規トークンを「decode 済み prompt に続く差分文字列」として `skip_special_tokens=True` で decode します。これにより WordPiece の空白やサブワードの結合が崩れません。最後にその文字列を `postprocess` に通し、prompt ごとに prompt を除いた completion を 1 件ずつ返します。

`preprocess` と `postprocess` を省略した場合の出力はページ冒頭の `AutoTokenizer` と `StaticLMGenerator.generate` の組み合わせを同じ手順で decode した結果と一致します。両関数とも `str` を 1 つ受け取って `str` を 1 つ返す関数です(別の型を返すと関数名を含む `TypeError` が送出されます)。呼び出し時には `generate` と同じ生成引数(`do_sample`、`temperature`、`top_k`、`top_p`、`eos_token_id`、`seed`)を渡せ、トークン長が等しい prompt は HTTP サーバと同様に 1 つの batch にまとめて生成されます。

先頭に置く開始トークンは `staticlms train` がモデルの `config.json` に `text_start_token_id` として記録しており(特殊トークンなしなら `null`)、`StaticLMTextGenerator` と `staticlms serve` はこの値に従います。`add_start_token=True` または `False`(サーバでは `--add_start_token true` または `false`)を渡すと `config.json` の記録を上書きできます。この項目が導入される前に学習したモデル、`python -m staticlms_research.train` で学習したモデル、Python から `StaticLMTrainer` を直接呼んで保存したモデルには `text_start_token_id` が記録されていないため、どちらかを明示するまで受け付けません。`add_special_tokens: true` で学習したモデル(本プロジェクトの FineWeb モデルを含む)には `True`、`false` で学習したモデルには `False` を指定してください。なお、トークン ID を直接渡す `StaticLMGenerator.generate` と `model.generate` は渡された ID 列をそのまま使います。

`preprocess` と `postprocess` を使う際は次の 4 点に注意してください。

- tokenizer 自体の正規化・復元処理は変わりません。モデルはその tokenizer 前提で学習されているため、`preprocess` で大文字を入れても tokenizer が再び小文字に変換します。
- 停止文字列(stop string)としては機能しません。`postprocess` で文字列の後ろを切り落としても生成自体は途中で止まらず、切り落とされる分のトークンも最後まで生成されます。
- モデルの保存ファイルには含まれないため、`StaticLMTextGenerator` を読み込むたびに指定してください。
- `staticlms eval` では使われません。`staticlms eval` はトークン ID のまま交差エントロピーを計算して文字列へ戻さないためです(一度 decode して関数を適用し再トークン化すると、再度小文字化されるうえ採点対象のトークン数も変わってしまいます)。評価で `postprocess` を使うのは、外部モデルが生成文を判定する研究用の生成評価(`python -m staticlms_research.gen_eval score ... --postprocess module:function`、`staticlms.truecasing:restore_case` も指定可)に限られます。詳細は `research/README_JA.md` を参照してください。なお、その判定モデルでは規則ベースの `sentence_case` をかけると人手の参照文のスコアが下がり、`restore_case` は未計測です。後処理ありのスコアと後処理なしのスコアは直接比較できません。

### 大文字を戻す

小文字の出力に大文字を戻す方法は 2 通りあり、メモリ使用量と固有名詞の復元範囲が異なります。上の `sentence_case` に単独の `i` → `I` 置換を足した規則ベースの処理は、追加パッケージ不要で計算負荷もほぼありません。一方 `staticlms.truecasing.restore_case` は [truecase](https://pypi.org/project/truecase/) パッケージの統計的 truecaser を使って人名・地名・略語の大文字も復元します。利用には `pip install 'staticlms[truecase]'` が必要です(truecase 0.0.14 と nltk 3.10.4 で動作確認済み)。**メモリを約 520 MB 消費し、読み込みに約 0.9 秒かかります。** 本ライブラリの多くの言語モデル本体より大きいため注意してください。統計モデルは初回の `restore_case` 呼び出し時(`staticlms serve` では起動時の引数検証時)に読み込まれ、プロセス終了まで保持されます。

```python
from staticlms.truecasing import restore_case

text_generator = StaticLMTextGenerator.from_pretrained('path/to/model', backend='onnx', postprocess=restore_case)
```

FineWeb 検証用ファイル(ファイル 007)の 300 文書(約 12 万語)で復元精度を計測しました。各文書を `potion-base-8M` の tokenizer でトークン化してから decode すると、小文字化・アクセント記号の除去・WordPiece の空白挿入がかかり、モデル出力と同等の文字列になります。単語の大文字・小文字が元の文書と一致した割合と、Apple M1 Max の 1 スレッドにおける 1,000 語あたりの処理時間は次のとおりです。

| 処理 | 全体 | 文頭 (6,665語) | 名前など大文字で始まる語 (11,725語) | 略語 (1,293語) | I (982語) | 小文字のままにすべき語 (99,404語) | 1,000 語あたりの ms |
|---|---|---|---|---|---|---|---|
| なし | 82.9% | 9.2% | 0% | 0% | 0% | 100% | 0 |
| 規則: 文頭と `i` → `I` | 88.0% | 88.3% | 0% | 0% | 100% | 99.98% | 1.5 |
| `restore_case` | 90.9% | 89.6% | 34.0% | 27.1% | 100% | 98.9% | 16.8 |

`restore_case` の処理時間は 1,000 語あたり 16.8 ms です。1 語は約 1.2〜1.4 トークンにあたるため、1 トークン 1 ms で decode するモデルに組み合わせた場合のオーバーヘッドは約 1.2〜1.7% に収まります。変更するのはアルファベットの大文字・小文字のみです。各文の先頭語を大文字にし、completion の先頭語については prompt が空か文末(`.`、`!`、`?`。ただし下掲の一覧の略語と小数点は除く)で終わっているときだけ大文字にします。それ以外では prompt 末尾の語を文脈として参照します。HTTP サーバでは複数スレッドから同時に呼ばれますが、`TrueCaser.get_true_case_from_tokens` は頻度表を参照するだけで書き込みを行わないためスレッドセーフです(並列呼び出しのテストでも検証しています)。

`restore_case` には次の制約があります。

- truecaser の学習コーパスにない未知語は、入力文字列で大文字になっていても小文字で出力されます。前後の文脈から一般名詞とも読める固有名詞も小文字のまま残ります。
- tokenizer が落としたアクセント記号は復元されません(`Zürich` は `zurich` のままになります)。
- 後ろの語にかかる略語(`Mr.`、`Mrs.`、`Ms.`、`Dr.`、`Prof.`、`vs.`、`e.g.`、`i.e.`。`e. g.` のような WordPiece の空白入り表記を含む)と数字に挟まれた小数点(`2. 0`)は文末扱いになりません。`etc.`、`U.S.`、`Jr.`、`Sr.` のピリオドでは直後の語を文頭として大文字にします。小文字のテキストからは文末かどうかを判別できないため、略語が文の途中にある場合(`the U.S. Economy`)も同じ扱いになります。数字の後の単位 `ms`(表記は `Ms.` になることがあります)と、一覧外の略語(`fig.` など)のピリオドも文末として扱い、直後を大文字にします。
- 第 1 引数の prompt には `preprocess` 適用前の文字列が渡ります。
- 英語専用です。他言語の文字列には英語の統計が適用されるか、そのまま返ります。
- decode 後の文字列には改行や見出し記号が残らないため、ピリオドで終わらない見出しや箇条書きの先頭は文頭と判定されません。

統計モデルの由来とライセンスは次のとおりです。モデルファイル `truecase/data/english.dist` は truecase パッケージに同梱されており、`pip` でのインストール時に入るため StaticLMs 側は再配布も実行時ダウンロードも行いません。コードのライセンスはパッケージのメタデータ上は MIT であり、wheel 内の `LICENSE` ファイルには著作権者欄が未記入の Apache License 2.0 テンプレートが入っています(いずれも利用を認めるライセンスです)。一方、パッケージ説明には `"A model trained on NLTK English corpus comes with the package by default"` と記載されており、`Trainer.py` は `nltk.corpus.brown`、`reuters`、`semcor`、`conll2000`、`state_union` から統計モデルを構築しています。NLTK のデータ一覧によると各コーパスには個別の利用条件が定められています。

- Brown: `"May be used for non-commercial purposes."`
- Reuters-21578: `"Reuters Ltd. and Carnegie Group, Inc. have agreed to allow the free distribution of this data *for research purposes only*."`
- SemCor: Princeton の著作権表示を保持する条件で `"for any purpose"`
- State of the Union: `"public domain"`
- CoNLL 2000: ライセンス記載なし

研究用途以外で利用する場合は、事前にこれらの条件を確認してください。

## backend の選び方

| `backend` | 実行ランタイム | インストール | 主な用途 |
|---|---|---|---|
| `torch`(既定) | PyTorch(`StaticLMForCausalLM.from_pretrained` とキャッシュ付き forward) | 追加パッケージ不要 | PyTorch が対応する任意の device で `generate` と同じ greedy トークン列を得る場面 |
| `onnx` | ONNX Runtime(`onnx/model.onnx` を実行) | `pip install 'staticlms[onnx]'` | CPU での高速な生成 |

x86 CPU(AMD EPYC 7313P、4 物理コア)における decode 1 step あたりの実行時間(ms)です。学習済みの重み(FineWeb を 1 周、入力 `static_small`、幅 256・4 層の GPT-2)を使い、batch 1・greedy・prompt 16 トークン・新規生成 256 トークン(prompt 処理 step を除く)の 7 回中央値を onnxruntime 1.32.0・torch 2.15.0 で計測しました。計測中のノードの load average は 5.4〜6.3 だったため、スレッド数を増やした列はその影響を受けています。すべての条件で `generate` と同じトークン列が得られました。

| 出力層 | `generate` 1 スレッド | `torch` 1 スレッド | `onnx` 1 スレッド | `onnx` 2 スレッド | `onnx` 4 スレッド |
|---|---|---|---|---|---|
| `learned` | 4.00 | 3.78 | 1.71 | 1.11 | 0.81 |
| `small_only`、学習する列 128 | 2.77 | 2.58 | 0.99 | 0.84 | 0.70 |
| `small_only`、学習する列 64 | 1.96 | 1.83 | 0.66 | 0.55 | 0.68 |
| `static`、potion-base-2M の行を長さ 1 にしたもの | 2.02 | 1.89 | 0.66 | 0.52 | 0.66 |

`onnx` は `generate` に比べ 1 スレッドで 2.3〜3.1 倍、最速のスレッド数では 3.6〜4.9 倍の速度が出ました。一方 PyTorch はスレッド数を増やしても高速化しませんでした。実際の採用にあたっては手元の環境とモデルで計測してください。なお、この表の `onnx` の実行時間と後述する int8 の一致トークン列数は、毎 step キャッシュ全体をコピーしていた旧形式(形式 1)の graph で計測した値です([ONNX への書き出し](#onnx-への書き出し) を参照)。形式 1 では prompt 全位置の活性化値をまとめて量子化していましたが、現在の形式 2 では最後の位置だけを量子化するため、int8 で prompt に続くトークン列の一致数は表の値とわずかに異なる場合があります。

トークン選択の処理自体は両 backend で共通です。backend が次トークンのスコアを返し、`StaticLMGenerator` が NumPy でトークンを選びます。`torch` backend の greedy 生成は上位 2 トークンのスコア差が浮動小数点の丸め誤差に収まる場面を除き `StaticLMForCausalLM.generate` と一致します(`torch` backend は最後の位置だけに言語モデル出力層をかけるのに対し、`generate` は全位置にかけるためです)。`onnx` backend も float32 の checkpoint であれば一致します。ONNX 書き出しが重みを float32 に変換するのに対し、`torch` backend は保存時の dtype のまま実行するため、bfloat16 の checkpoint では僅差の位置で結果が分かれることがあります。

`do_sample`、`temperature`、`top_k`、`top_p` を省略した場合は checkpoint の generation config に従い、そこにも記載がなければ transformers の既定値(`do_sample=False` なら greedy、sampling 時は `top_k=50`)を使います。sampling ではスコアを `temperature` で割り、上位 `top_k` 個(`0` なら全語彙)かつ累積確率が `top_p` に達する最小個数のトークンに絞って `numpy.random.default_rng(seed)` でサンプリングします。`top_k` と `top_p` の境界で、最後に残したトークンと同スコアのトークンはすべて候補に残します(transformers はソート順で先に来たものだけを残します)。`top_k` で候補数が絞られた行は float64 で確率を計算し、語彙全体が残る行(`top_k=0`・語彙数以上・または `top_k` 番目に同点がある場合)は、全語彙の float64 計算に decode 1 step 並みの時間がかかるため transformers と同じく float32 で計算します。同じ backend で同じ `seed` を渡せば同じトークン列が再現されます。backend 間ではスコアに 1e-6 程度の差があるため確率が拮抗する箇所で別のトークンが選ばれることがあり、PyTorch の乱数を使う `generate` の結果とも一致しません。

各行は checkpoint の `eos_token_id`(または引数で渡した `eos_token_id`)が出た時点で終了し、batch 内の全行が終わるまで `generate` と同じく pad トークンで埋められます。

`StaticLMGenerator` は次の入力や設定には対応していません。

- padding を含む batch(全行の長さをそろえる必要があり、`attention_mask` に `0` が含まれると `ValueError` を送出します)。
- prompt 長 + 生成トークン数 - 1 が Transformer の `max_position_embeddings` を超える呼び出し(生成開始前に `ValueError` を送出します。最後に生成するトークンには forward が要らないため - 1 です)。
- `UNSUPPORTED_GENERATION_SETTINGS` に列挙された generation config の追加オプション(`repetition_penalty`、`no_repeat_ngram_size`、`bad_words_ids`、`sequence_bias`、`min_length`、`min_new_tokens`、`forced_bos_token_id`、`forced_eos_token_id`、`suppress_tokens`、`begin_suppress_tokens`、`exponential_decay_length_penalty`、`remove_invalid_values`、`guidance_scale`、`watermarking_config`、`min_p`、`top_h`、`typical_p`、`epsilon_cutoff`、`eta_cutoff`、beam search 等の別デコード方式、`num_return_sequences`、`max_time`、`stop_strings`)。`generation_config.json` にこれらが設定されていると `from_pretrained` が `ValueError` を送出するため、ファイルから削除するか `StaticLMForCausalLM.generate` を使ってください。
- masked 言語モデル。

## ONNX への書き出し

`export_onnx_model` は保存済みモデルを ONNX へ変換し、モデルのディレクトリ配下に 2 つのファイルを出力します。

```python
from staticlms import export_onnx_model

export_onnx_model('path/to/model')
```

- `onnx/model.onnx`: GPT-2・Llama・LFM2 の Transformer モジュールから書き出した 1 step 分の float32 グラフ(`torch.onnx.export(..., dynamo=True)` による opset 20 出力、ONNX Runtime 1.20 以降で実行可能)。
- `onnx/export_config.json`: グラフ入出力の形式番号(`2`)、opset、torch・onnx・onnxscript・onnxruntime の各バージョン、入出力テンソル名、および書き出し元の `model.safetensors` の SHA-256。

`onnx/model.onnx` は新規トークン列とその位置、各 attention 層の key / value キャッシュ、および 2 つの attention bias を入力に取り、末尾位置の次トークンスコアと新規トークン分の key / value だけを返します。LFM2 の短い畳み込み層がある場合は、直前 `conv_L_cache - 1` 位置で gate を掛けた入力 `B * x`(`past.<layer>.conv`、形状 `(batch, 幅, conv_L_cache - 1)`)も受け取り、新規トークン反映後の同じ長さの状態(`new.<layer>.conv`)を返して次 step へ引き継ぎます。

backend 側は 64 位置単位で拡張するバッファにキャッシュを保持し、毎 step 新しい key と value をその場へ書き込んで次 step の入力に再利用するため、キャッシュ全体のコピーが発生しません。key は転置との積として記述されており、ONNX Runtime の既定最適化レベルでは転置なしの 1 演算に融合されます(`session_options` で `graph_optimization_level` を `ORT_ENABLE_EXTENDED` 未満に下げると毎 step 転置コピーが残ります)。batch サイズ・入力長・バッファ長がいずれも動的軸のため、同じグラフで最初に prompt 全体を一括処理し、続けて 1 トークンずつ decode できます。

次の構成は 1 step グラフとして書き出せないため、`export_onnx_model` が `ValueError` を送出します(`torch` backend を使ってください)。

- GPT-2・Llama・LFM2 以外の Transformer(RWKV-7 の `mixer_body` は次節の形式で対応しています)。
- attention 層を 1 つも持たない LFM2(transformers 側でキャッシュ付き実行ができず、書き出し検証が行えないため)。
- cross-attention 付きの GPT-2。
- 双方向 attention(`is_causal: false`)や局所ウィンドウ attention(`sliding_window`、または LFM2 の `conv` を除き `full_attention` 以外を含む `layer_types`)。
- 入力長に応じて周波数が変化する `rope_type: 'dynamic'` の rotary embedding。

ファイル保存の直前に、62 トークンの prompt と 1 トークンずつ 4 step の入力を ONNX グラフに渡し、PyTorch モデルの `forward` が出すスコアと照合します。最大スコア(1 未満なら 1)の `1e-3` 倍を超える差が出た場合は `ValueError` で中断するため、グラフ側で未対応の Transformer 設定があっても誤ったスコアのまま保存されることはありません。正常に書き出されたモデルの誤差は最大スコアの `2e-6` 倍以下でした(Apple M1 Max で 4 層モデルを書き出した際の所要時間 4.5 秒のうち、この検証は 0.07 秒でした)。

2 つの attention bias は行ごとに参照可能な位置を `0`、マスクする位置を負の無限大で表し、キャッシュバッファ用 `(batch, buffer の長さ)` と新規トークン間用 `(batch, 新規トークン数, 新規トークン数)` に分かれています。これにより batch 内の行ごとに履歴長が異なっていても処理できます。`OnnxBackend.logits(input_ids, position_ids, attention_mask)` に新規トークンの `attention_mask`(実トークン `1`、padding `0`)を渡すと、padding 位置もキャッシュ内のスロットを 1 つ使いますが、後続位置からは参照されません。ただし短い畳み込みを持つ LFM2 は行内の全位置を畳み込むため、padding を含むマスクを渡すと `ValueError` になります(長さが異なる行は 1 行ずつ採点してください)。`StaticLMGenerator` は全行の長さが等しいためマスクを渡しません。

投機的デコードの下書き検証やマスクされたブロックの復元など、1 回の呼び出しで複数位置のスコアを計算したい場合は `export_onnx_model('path/to/model', scores='chosen')` で書き出します。既定のグラフに代わって `onnx/model.onnx` に保存されるグラフで、`new_bias` の後ろに採点対象のインデックス `score_positions` `(batch, K)` を受け取り、`(batch, K, V)` のスコアを返す形式です。LFM2 の短い畳み込みも畳み込み済みの全位置 `(batch, 幅, conv_L_cache - 1 + 新規トークン数)` を返すため、backend は任意の位置までの状態をキャッシュに残せます。実行には `OnnxBackend.score(input_ids, position_ids, positions=..., new_bias=..., commit=...)` を使います。`positions` で採点位置を選び、`new_bias` に `(batch, 新規トークン数, 新規トークン数)` のマスクを渡し(既定は causal で、キャッシュに残す既存トークンへは全位置から参照可能)、`commit` で先頭何個の新規トークンをキャッシュに確定させるかを指定してください。`commit=0` ならキャッシュは不変で、確定トークンが破棄トークンを参照する bias は `ValueError` になります。既定の `scores='last'` グラフ(ノードも重みも `scores` 引数導入前と同一)に対して `score` を呼んだ場合は末尾トークンのみ採点でき、LFM2 では新規トークンの全件確定または全件破棄のみ指定できます(それ以外は `ValueError`)。`logits`、`StaticLMGenerator`、`staticlms serve`(`--continuous_batching` の有無を問わず)、および `export_dynamic_quantized_onnx_model` はどちらのグラフにも対応しています。

旧形式(形式 1)と現在の形式 2 を AMD EPYC 7313P の 4 CPU(交互に 3 ラウンド計測した中央値)で比較しました。前出の学習済み 4 層 GPT-2 では文脈長 448〜510 トークンでの decode step が 13〜24% 短縮され、文脈長 1〜64 トークンでの変化は -8%〜+6% と実行ごとのばらつき内でした。prompt 16 トークンから 256 トークンを生成した際の 1 トークンあたり時間は、出力層 int8 では 1 スレッドで 0.879 → 0.803 ms・4 スレッドで 0.656 → 0.531 ms、float32 では 1.761 → 1.642 ms・1.101 → 0.987 ms です。6 層モデルでも int8 で 1.283 → 1.173 ms・1.043 → 0.870 ms、float32 で 2.104 → 2.065 ms・1.461 → 1.313 ms となり、greedy 生成のトークン列は float32・int8 ともに両形式で一致しました。

`export_onnx_model('user/model', push_to_hub=True, create_pr=True)` を呼ぶと Hugging Face Hub 上のモデルを書き出し、リポジトリへ `onnx/` をアップロードします(`create_pr=True` で Pull Request を作成)。

`StaticLMGenerator.from_pretrained(..., backend='onnx')` は sentence-transformers と同じくモデルのルート直下、次いで `onnx/` 配下の順に `model.onnx` を探す仕組みです。見つからない場合はメモリ上で書き出して warning を出し、次回以降の再書き出しを省くための `export_onnx_model` 呼び出しを案内します。量子化済みファイルなど既定以外の `file_name` が見つからない場合は、float32 モデルで代替せず `FileNotFoundError` を送出します。また重みが 2 GiB 以上のモデルは ONNX の外部データ形式が必要になるため書き出せません。

次のいずれかに該当する ONNX ファイルは、再書き出しまたは `model_kwargs={'export': True}` の指定を案内するメッセージとともに `ValueError` になります。

- 同じ場所に `export_config.json` がない場合、または記録されたグラフ形式や opset が一致しない場合(キャッシュ全体を毎 step 入出力していた形式記録前の古いファイルもここで弾かれます)。
- モデルの `model.safetensors` が書き出し時点のファイルと異なる場合(同じディレクトリに学習を継続して上書き保存した場合など)。ローカルではファイルの SHA-256 を照合し、Hub 上のモデルでは重みをダウンロードせずに Hub 記録のハッシュと照合します。オフライン環境など Hub に接続できない場合は、キャッシュ上の同一 revision が単一 commit に対応するため照合を省略します。
- グラフの入出力名が `export_onnx_model` の出力仕様と異なる場合。

インターネットに接続できないオフライン環境では、環境変数 `HF_HUB_OFFLINE=1` を設定してください。未設定だと `huggingface_hub` がローカルキャッシュを読む前に Hub への接続リトライを繰り返し、キャッシュ済みモデルの読み込みに約 23 秒かかった例があります。

`onnx` extra を入れると `onnxruntime`、`onnx`、`onnxscript` がインストールされます。2026-12-02 時点で `onnxruntime` には Python 3.15 用の wheel が提供されていないため、この backend は Python 3.12〜3.14 で利用してください。

### RWKV-7 の body

本体が RWKV-7(`mixer_body`)のモデルは、伸び続ける key / value キャッシュの代わりに固定サイズの状態テンソルを持ちます。`export_onnx_model` は `model.onnx` の代わりに `onnx/` 配下へ 4 つのグラフと共有重みファイルを出力します。

- `step.onnx`: 現在の状態から 1 トークンを処理し、次トークンのスコアと更新後の状態を返します。
- `body_step.onnx`: `step.onnx` から出力層を除いたグラフで、次トークンのスコアが不要な prompt 途中のトークン処理に使います(Transformer の prompt 処理と同様に最終層の channel mix までは計算します)。
- `chunk_64.onnx` と `chunk_16.onnx`: チャンク形式の漸化式で一度に 64 トークンまたは 16 トークンを処理し、末尾トークン直後のスコアと状態を返します。
- `weights.bin`: 4 つのグラフで共有する重みファイルです。同一内容のテンソルを 4,096 バイト境界に揃えて 1 回だけ書き込むため、合計サイズがグラフ 1 つ分程度に収まり、ONNX Runtime がコピーなしでメモリマップできます。
- `export_config.json`: 形式 `'recurrent-1'`、各パッケージのバージョン、および `model.safetensors` と上記全ファイルの SHA-256 を記録します。

`StaticLMGenerator.from_pretrained(path, backend='onnx')` はこのモデルを `RecurrentOnnxBackend` で実行します。prompt を 64 トークン・16 トークンのチャンク、残りを `body_step.onnx` の 1 トークン処理の順に進め、prompt の末尾トークンと各新規トークンを読むのは `step.onnx` です。書き出し時には全グラフを通る複数の prompt でモデルの `forward` とスコアを比較し、最大スコアの `1e-3` 倍を超える差があればファイルを残さず `ValueError` にします。読み込み時にも全ファイルの SHA-256 を検証する仕組みです。RWKV-7 では `scores='last'` のみ書き出し可能で、`staticlms serve --continuous_batching` には非対応、`quantize` は `'output'` のみ指定できます(`export_dynamic_quantized_onnx_model(path, layers='output')` が `*_qint8_output.onnx` と `weights_qint8_output.bin` を出力します)。

## int8 への量子化

ONNX Runtime の動的量子化(`onnxruntime.quantization.quantize_dynamic`)を使うと、重みを符号付き int8(行列ごとに 1 つの scale)に変換し、活性化値を実行時に量子化して CPU 上の行列積を高速化できます。`export_dynamic_quantized_onnx_model` の `layers` 引数と読み込み時の `quantize` オプションで、量子化する範囲を 2 段階から選びます。

- `'output'`(既定): スコアを直接出す出力層の行列(通常 1 つ、`static_small` では 2 つ)だけを量子化し、`onnx/model_qint8_output.onnx` を出力します。多くのモデルで loss の増加を小さく抑えつつ高速化できるため、まずこちらを試してください。
- `'linear'`: 入力射影・Transformer 各層・出力層を含む全線形層を量子化し、`onnx/model_qint8_linear.onnx` を出力します。ファイルサイズと実行時間は最小になりますが、モデルによって loss の悪化幅が大きく変わるため、事前の精度確認が欠かせません。

どちらのモードでも埋め込み表自体は float32 のまま残します(下の計測条件で埋め込み表だけを量子化しても、`learned` の 1 スレッド実行時間は 1.73 ms 対 1.70 ms でほぼ変わりませんでした)。`export_dynamic_quantized_onnx_model` はモデルのディレクトリに `onnx/model.onnx` がなければ先に書き出してから量子化ファイルを保存します。

```python
from staticlms import StaticLMGenerator, export_dynamic_quantized_onnx_model

export_dynamic_quantized_onnx_model('path/to/model')  # onnx/model_qint8_output.onnx を書く
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx', model_kwargs={'quantize': 'output'})
```

読み込み時に量子化済みファイルが存在しない場合、backend は一時ディレクトリ上で(必要なら `onnx/model.onnx` の書き出しから行って)同じ方式で量子化し、次回以降のために `export_dynamic_quantized_onnx_model` の保存コマンドを warning で案内します。その際、モデルのディレクトリや Hub キャッシュにはファイルを書き込みません。`export=True` を渡すと既存ファイルがあっても書き出しと量子化をやり直します。`quantize` と `model.onnx` 以外の `file_name` を同時指定すると `ValueError` になるため、別手法で量子化した独自 ONNX ファイルを使う場合は `file_name` だけを指定してください。`push_to_hub=True` と `create_pr=True` は `export_onnx_model` と同様に動作し、Hub リポジトリに `onnx/model.onnx` と `onnx/export_config.json` がなければあわせてアップロードします。

量子化モデルは loss の変化がごく小さくても、PyTorch の greedy 生成と同じトークン列にはなりません。x86 CPU 1 台(AMD EPYC 7313P、プロセスを 4 コアに固定、load average 8〜12)・onnxruntime 1.32.0 で、FineWeb を 1 周学習した重み(入力 `static_small`、幅 256・4 層の GPT-2)を計測しました。dev の交差エントロピー変化は 512 トークンのブロック 100 個(採点対象 51,100 トークン)を 20 ブロックずつの batch で評価した際の PyTorch `forward` からの差分です。「200 個中の同じ列」は 200 件の prompt(16 トークン入力、64 トークン生成)のうち `generate` の greedy 生成と完全一致した件数を表します。step は prompt 16 トークン・256 step を交互に 5 回実行した中央値(ms)で、`num_threads` は 1 と 4(使用可能 CPU 数が 4 のため既定値と同一)に設定しました。

| 出力層 | ファイル | MB | dev の交差エントロピーの変化 | 200 個中の同じ列 | step、1 スレッド | step、4 スレッド |
|---|---|---|---|---|---|---|
| `learned` | `model.onnx` | 82.2 | 0.0000 | 200 | 1.73 | 0.88 |
| | `layers='output'` | 59.4 | +0.0043 | 64 | 0.71 | 0.45 |
| | `layers='linear'` | 49.8 | +0.0238 | 26 | 0.46 | 0.40 |
| `small_only`、学習する列 128 | `model.onnx` | 67.2 | 0.0000 | 200 | 1.00 | 0.57 |
| | `layers='output'` | 55.8 | +0.0095 | 49 | 0.61 | 0.43 |
| | `layers='linear'` | 46.0 | +0.0361 | 19 | 0.42 | 0.39 |
| `small_only`、学習する列 64 | `model.onnx` | 59.6 | 0.0000 | 200 | 0.72 | 0.46 |
| | `layers='output'` | 53.8 | +0.0055 | 62 | 0.58 | 0.43 |
| | `layers='linear'` | 44.1 | +0.0261 | 21 | 0.41 | 0.39 |
| `static`、potion-base-2M の行を長さ 1 にしたもの | `model.onnx` | 59.6 | 0.0000 | 200 | 0.71 | 0.46 |
| | `layers='output'` | 53.8 | +0.0005 | 172 | 0.56 | 0.42 |
| | `layers='linear'` | 44.1 | +0.0156 | 80 | 0.40 | 0.39 |

上の表(すべて seed 0)では `'output'` による loss の増加は 0.0005〜0.0095 に収まり、1 スレッドの step は 1.2〜2.4 倍高速になりました。ただし seed や層数を変えて同じ手順で学習した別の 6 モデル(プロセスを単一 L3 グループのコアに固定して計測)を含めると、構成によってさらに差が広がります。

- 出力層 `learned`: 計測した 5 モデルすべて(4 層の seed 0・1・2、6 層、8 層)で `'output'` の loss 増加は 0.004〜0.006 に安定し、1 スレッドの step は 4 層で 1.68〜1.72 → 0.73〜0.75 ms、6 層で 2.13 → 1.26 ms、8 層で 2.58 → 1.78 ms に短縮されました。
- 学習する列が 64 の `small_only`: `'output'` の loss 増加は seed 0 では +0.0055 でしたが、seed 1 と 2 では +0.058 と +0.045 に増えました(step は 0.69〜0.74 → 0.59 ms)。
- `'linear'`: 全モデルで loss が 0.016〜0.16 増加し、step は 0.40〜0.85 ms になりました。6 層モデルでの +0.16 の大半は単一 attention ブロック内の 2 つの行列に起因しており、行列を 1 つずつ単独で量子化して 40 ブロックで採点すると、その 2 行列が +0.041 と +0.071、他の全行列は +0.005 以下、その 2 行列を除く全線形層の同時量子化では +0.017 でした(4 層・8 層モデルにはこうした外れ値の行列はありませんでした)。

したがって量子化ファイルを採用する前には、後掲のコードで手元のモデルの loss 変化を必ず計測してください。モデル依存性の大きい `'linear'` はもちろん、既定の `'output'` でも上の 2 モデルで +0.045・+0.058 の増加が見られたため事前確認を推奨します。

また ONNX Runtime の動的量子化は batch を含む入力テンソル全体の活性化値に対して 1 つの scale を求めるため、何件のテキストをまとめて採点するかによっても loss が変化します。上の表はすべて batch サイズ 20 での値です。単一テキスト生成と同じ 1 ブロックずつ(batch 1)で同じ 10 モデルを計測した結果を下に示します。AMD EPYC 7313P・`num_threads` 4・同じ 100 ブロックで `staticlms eval --backend onnx --quantize ... --per_device_eval_batch_size 1` と `20` を比較しており、float の graph は両 batch サイズとも PyTorch と一致しました。

| モデル | `'output'`、batch 1 | `'output'`、batch 20 | `'linear'`、batch 1 | `'linear'`、batch 20 |
|---|---|---|---|---|
| `learned`、4 層、seed 0 | +0.0028 | +0.0043 | +0.0773 | +0.0238 |
| `learned`、4 層、seed 1 | +0.0050 | +0.0061 | +0.0356 | +0.0391 |
| `learned`、4 層、seed 2 | +0.0042 | +0.0046 | +0.0141 | +0.0164 |
| `learned`、6 層 | +0.0029 | +0.0042 | +0.1657 | +0.1607 |
| `learned`、8 層 | +0.0051 | +0.0058 | +0.0156 | +0.0179 |
| `small_only`、学習する列 128 | +0.0084 | +0.0095 | +0.0333 | +0.0361 |
| `small_only`、学習する列 64、seed 0 | +0.0052 | +0.0055 | +0.0206 | +0.0261 |
| `small_only`、学習する列 64、seed 1 | +0.0548 | +0.0579 | +0.0849 | +0.0929 |
| `small_only`、学習する列 64、seed 2 | +0.0436 | +0.0451 | +0.0611 | +0.0633 |
| `static`、長さ 1 に揃えた potion-base-2M の行 | +0.0006 | +0.0005 | +0.0140 | +0.0156 |

`'output'` では batch 1 と 20 の差は最大 0.0031 で、出力層 `learned` の batch 1 での loss 増加は 0.003〜0.005 でした。`'linear'` では 10 モデル中 9 モデルで差が 0.008 以内でしたが、`learned`・4 層・seed 0 では batch 1 の悪化幅が batch 20 の約 3 倍(+0.0773 対 +0.0238)になったため、実運用と同じ batch サイズで評価してください。なお、`small_only`(学習列 64)の seed 1・2 や 6 層モデルの `'linear'` で見られた大きな悪化は batch 1 でも同様に発生しており、モデル自体の特性によるものです。下のコードは 1 ブロックずつ採点します。

別の CPU 環境でも同様の傾向でした。旧世代の x86(Intel Xeon E5-2620 v4、ノード専有、プロセスを 4 コアに固定)で seed 0 の 2 モデルを試したところ、loss 変化と greedy 一致数は上表と一致しました。1 スレッドの step は 4.40 → 2.07 ms(`learned`)および 2.08 → 1.43 ms(学習列 64)です。Apple M1 Max(Arm)でも同じ重みと指標で計測しました(スレッド固定なし・他プロセスの負荷ありのため実行時間は同一ラン内の比として参照)。`'output'` で loss が +0.0043(`learned`)と +0.0055(`small_only`、学習列 64)増え、1 スレッドの step は 1.44 → 0.89 ms と 0.83 → 0.74 ms に短縮されました。`'linear'` では loss が +0.021 と +0.023 増え、step は 0.65 ms と 0.47 ms でした。なお列ごとに scale を持つ per-channel 量子化は、上記モデルの 1 つで loss が +0.76 悪化したため提供していません。

held-out テキストを使って float32 と各量子化ファイルの交差エントロピーを比較する例です。

```python
import numpy as np

from staticlms import StaticLMGenerator


def cross_entropy(path: str, quantize: str | None, blocks: list[np.ndarray]) -> float:
    """Mean next-token cross-entropy over `blocks`, each a (1, T) int64 array of token ids."""
    backend = StaticLMGenerator.from_pretrained(path, backend='onnx', model_kwargs={'quantize': quantize}).backend
    total, count = 0.0, 0
    for block in blocks:
        backend.reset()
        for t in range(block.shape[1] - 1):
            logits = backend.logits(block[:, t : t + 1], np.array([[t]]))[0].astype(np.float64)
            total += np.logaddexp.reduce(logits) - logits[block[0, t + 1]]
            count += 1
    return total / count


from pathlib import Path

from transformers import AutoTokenizer

from staticlms import export_dynamic_quantized_onnx_model

# 学習に使っていない held-out のテキスト。512 トークンの block が 100 個以上あれば比較が安定します。
tokenizer = AutoTokenizer.from_pretrained('path/to/model')
ids = tokenizer(Path('held_out.txt').read_text(), add_special_tokens=False, return_tensors='np')['input_ids']
blocks = [ids[:, i : i + 512] for i in range(0, ids.shape[1] - 511, 512)]
export_dynamic_quantized_onnx_model('path/to/model', layers='linear')
for quantize in (None, 'output', 'linear'):
    print(quantize, cross_entropy('path/to/model', quantize, blocks))
```

量子化済みファイルも `onnx/model.onnx` と同様に整合性が検査されます。隣接する `export_config.json` を共有するのに加え、量子化ファイル自身のメタデータにも量子化元の重みの SHA-256 とグラフ形式を記録しています。追加学習後に `onnx/model.onnx` だけを再書き出しした場合や、形式 2 で再書き出しした float32 グラフの横に形式 1 の int8 ファイルが残っている場合は `ValueError` になるため、再度 `export_dynamic_quantized_onnx_model` を実行してください。

## onnx の backend の設定

設定は `model_kwargs` で渡します(sentence-transformers に対応する項目があるものは同じキー名に揃えています)。

| key | 既定 | 意味 |
|---|---|---|
| `file_name` | `model.onnx` | 読み込む ONNX ファイル名。モデル直下または `onnx/` 配下を探し、`onnx/other.onnx` のような相対パスも指定可能 |
| `quantize` | `None` | `'output'` または `'linear'`。`onnx/model_qint8_<quantize>.onnx` を実行し、未作成なら一時ディレクトリで量子化する。既定以外の `file_name` とは併用不可([int8 への量子化](#int8-への量子化) を参照) |
| `provider` | `CPUExecutionProvider` | ONNX Runtime の execution provider 名 |
| `provider_options` | `None` | `provider` とあわせて ONNX Runtime に渡すオプション dict |
| `session_options` | `None` | `onnxruntime.SessionOptions` インスタンス。ONNX Runtime の全セッション設定を直接制御する。`num_threads` とは併用できず、既定のスレッド数上限も適用されない |
| `export` | `False` | 既存の ONNX ファイルがあっても PyTorch の重みから再書き出しする。既定以外の `file_name` とは併用不可 |
| `num_threads` | 4 と使用可能 CPU 数の小さい方 | ONNX Runtime の `intra_op_num_threads`。`0` を渡すと ONNX Runtime 自身の既定動作になる([スレッド数](#スレッド数) を参照) |

```python
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx', model_kwargs={'num_threads': 2})
```

`torch` backend の場合は、`model_kwargs` がそのまま `StaticLMForCausalLM.from_pretrained` のキーワード引数(`dtype` など)に渡されます。

## スレッド数

`onnx` backend は既定で、「4」と「プロセスが使用可能な CPU 数(Linux のように CPU affinity が取得できる環境ではその数、それ以外では全論理 CPU 数)」の小さい方を ONNX Runtime のスレッド数に設定します。一方 `num_threads=0` で選ばれる ONNX Runtime 自身の既定は、マシンの物理コア数だけスレッドを起動して各コアへ固定する動作です。Slurm ジョブや CPU セットを絞ったコンテナ、`taskset` 配下のように一部の CPU しか使えない環境では、この既定動作は極端に遅くなり、固定に失敗したスレッドごとに `pthread_setaffinity_np failed` が出力されます。正のスレッド数を指定した場合はスレッド固定を行いません。なお `session_options` を渡した場合は StaticLMs 側でスレッド数を設定しないため、そのままだと ONNX Runtime 自身の既定動作になって上の速度低下を招きます。`session_options` に `intra_op_num_threads` を設定してください。

float32 の学習済み重みを使い、batch 1・prompt 16 トークン・新規生成 256 トークンで計測した decode 1 step の時間(ms)です。onnxruntime 1.32.0・呼び出し側でのスレッド固定なしの 5 回中央値で、AMD の行のみ 2 ランの範囲を示します。

| マシン | 出力層 | ONNX Runtime の既定 | 1 スレッド | 4 スレッド | 8 スレッド |
|---|---|---|---|---|---|
| AMD EPYC 7313P、論理 CPU 32 のうち 16 を使用可 | `learned` | 4.53〜7.65 | 1.72〜1.74 | 0.79〜0.90 | 0.78〜0.84 |
| 同上 | `small_only`、学習する列 64 | 1.12〜1.31 | 0.76〜0.77 | 0.56〜0.70 | 0.75〜0.78 |
| Intel Xeon E5-2620 v4、論理 CPU 16 をすべて使用可 | `learned` | 2.08 | 4.42 | 2.21 | 2.07 |
| 同上 | `small_only`、学習する列 64 | 1.57 | 2.01 | 1.28 | 1.24 |
| Apple M1 Max、論理 CPU 10 をすべて使用可 | `learned` | 0.96 | 1.41 | 1.02 | 1.09 |
| 同上 | `small_only`、学習する列 64 | 0.69 | 0.78 | 0.72 | 0.67 |

各行の最速設定と比べると、ONNX Runtime 自身の既定は CPU 制限下の環境で 1.6〜9.7 倍、全 CPU を使える環境でも 1.0〜1.3 倍の時間がかかりました。4 スレッドは全環境で最速の 1.0〜1.2 倍に収まり、1 スレッドは最大 2.2 倍でした。batch 1 の decode 1 step は小さな行列ベクトル積の集まりのため、スレッド間の同期オーバーヘッドが並列化の利点を上回ることがあります(本ページ最初の表でも、学習列 64 の `small_only` と potion-base-2M の `static` では 2 スレッドが最速でした)。手元の環境で `num_threads` を `1`、`2`、`4`、`8`、`0` と変えて計測してください。

## コマンドラインで backend を測る

`staticlms eval --backend` を使うと、実際の生成と同じキャッシュ付き 1 トークン逐次処理で held-out ブロックの交差エントロピーと decode 1 step の時間を計測できます。

```bash
staticlms eval --model_name_or_path outputs/causal_lm --output_file eval.json --validation_file dev.parquet \
    --backend onnx --num_threads 4 --quantize output --per_device_eval_batch_size 1 --max_eval_samples 100
```

内部では `StaticLMGenerator.from_pretrained(..., backend=...)` でモデルを読み込み、CPU 上でキャッシュを更新しながら各ブロックの正解トークンを 1 トークンずつ入力します(teacher forcing)。入力とキャッシュはホスト側の NumPy 配列に置かれるため、結果の `device` は `cpu` になります(`CPUExecutionProvider` 以外の `--provider` を指定した場合は毎 step デバイス間の往復転送が入り、`decode_step_ms` にもその転送時間が含まれます)。

`onnx` backend の設定は同名のコマンドライン引数(`--num_threads`、`--quantize`、`--file_name`、`--provider`、`--export`)で指定でき、オブジェクトを渡す `session_options` と `provider_options` は Python API 専用です。`torch` backend には専用フラグがなく、PyTorch のスレッド数(`torch.set_num_threads`)はプロセス全体に影響するため環境変数 `OMP_NUM_THREADS` で指定してください。backend 専用フラグを `--backend` なしや別 backend と併用するとエラーになります(`--export false` のように既定値のまま渡した場合を除く)。また `--packing` と `--evaluator_name_or_path` は計測対象が変わるため `--backend` と併用できず、`--bf16` は CPU 実行時と同様に無視されます。

出力 JSON には `backend`、指定した設定 `backend_settings`、計測条件である `backend_batch_size` と実効スレッド数 `backend_num_threads`(`torch` では `torch.get_num_threads()`、`onnx` ではセッションの `intra_op_num_threads`、ONNX Runtime 既定なら `0`)とともに、次の 2 指標が記録されます。

- `ce`: 各ブロックの次トークン交差エントロピーの平均(先頭トークンを除く)で、`--backend` なしと同じ定義です。`--backend torch` かつ float32 モデルであれば、一括 `forward` の `ce` と丸め誤差の範囲で一致します。
- `decode_step_ms`: 空キャッシュの初回 step を除いた、文脈長 2〜`block_size - 1` トークンの各 step における backend 呼び出し 1 回あたりの平均実時間(ms)です。ブロック長 512 なら文脈長 511 トークンまで teacher forcing で進むため、prompt 16 トークン＋新規 256 トークンで測った前掲各表の step 時間とは直接比較できません。batch ごとに 1 つの値を集計するため平均と信頼区間は batch 単位で計算され、端数の最終 batch は(batch が 1 つしかない場合を除き)除外されます。`--per_device_eval_batch_size 1` を指定すると 1 テキスト生成時の時間になります。

int8 量子化による loss の増加量は同じブロックに対する `--quantize output` 実行時の `ce` と `--backend onnx` 単独実行時の `ce` の差から確認できます。動的量子化は batch 全体の活性化値に 1 つの scale を使うため、この差は batch サイズに依存します。前出の `learned` 4 層モデルを Apple M1 Max 上で 512 トークン × 100 ブロック(前掲計測と同じ `--add_special_tokens false`)で評価すると、`--backend onnx` は一括 `forward` と同じ `4.2028` でした。`--quantize output` は `--per_device_eval_batch_size 1` で `4.2056`(+0.0028)、batch 20 で `4.2070`(+0.0043、前掲の Apple M1 Max 計測値を再現)です。テキストを 1 件ずつ生成する条件に対応するのは batch 1 です。また `decode_step_ms` はマシンの負荷に左右されるため、比較対象を連続して実行し比率で比較してください。

## backend を足す

[extending.md](extending.md#生成の-backend-を足す) を参照してください。
