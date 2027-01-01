# 構成

StaticLMs のパッケージには 2 種類のモデルがあります。言語モデル(`StaticLMForCausalLM`)は Hugging Face の Transformer(config で別の指定がなければ GPT-2)に学習可能な入力埋め込みまたは固定した static な入力埋め込みを組み合わせ、連続するトークン列のブロックで各トークンを先行トークンから予測する因果言語モデルです。masked language model(`StaticLMForMaskedLM`)は同じ入力埋め込みを双方向の Transformer(BERT や ModernBERT)と組み合わせてマスク位置のトークンを予測し、学習後の本体は文埋め込みモデルとして利用できます。

研究用の 2 つのモデル(ReScan デコーダと二段の言語モデル)はパッケージには含めず、リポジトリの `research/` ディレクトリに分離しています。詳細は [research/README_JA.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README_JA.md#モデル) を参照してください。このページではデータの形とモデル構造を扱い、学習手順については [training.md](../guides/training.md) で説明します。

## データの形

| 名前 | 形 | 意味 |
|---|---|---|
| static 埋め込みの表 `E` | `(V, D)` | トークンごとに 1 行を持ち、行ノルムの中央値が 1 になるようスケーリングされた行列。行 `t` は model2vec モデルがトークン `t` に与えるベクトルで、`model.safetensors` の `embeddings[mapping[t]] * weights[t]` から計算する(語彙量子化用の `mapping` と `weights` は file に含まれる場合のみ使い、それ以外の tensor を持つ file はエラーにする)。この表を参照する方式では、非学習 buffer `static_table`(`num_parameters()` の対象外)として保持し、重みと一緒に保存する([registry](#registry) を参照)。dtype はモデル本体に揃い、構築時は float32、`from_pretrained` に `dtype` を渡した場合はその型になる。DeepSpeed の bf16 / fp16 では学習パラメータのみが型変換されて表は float32 のまま残るため、各モジュールは取り出した行を計算時の dtype に変換する。この構成で保存した checkpoint には float32 の表と bfloat16 のパラメータが並ぶが、通常の checkpoint と同様に読み込める |
| `input_ids` | `(B, T)` long | トークン id のブロック |
| `labels` | `(B, T)` long | 通常は `input_ids` と同じ。`-100` の位置は loss 計算から除外される |
| `logits` | `(B, T, V)` | 因果言語モデルでは `logits[:, t]` がトークン `t + 1` を予測する(masked language model ではトークン `t`) |

学習のバッチは `{"input_ids": (B, T), "labels": (B, T)}` です。埋め込み表の参照はモデル内部で完結するため、データパイプライン側で表を意識する必要はありません。

## 言語モデル

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/overview-dark.svg">
    <img alt="トークン「cat」を凍結した静的な表(static_table)の 1 行から引き、入力埋め込みとして学習可能な Transformer(text_model)に渡す流れの図です。出力層(lm_head)は表の各行との内積で語彙全体のスコアを求め、次のトークン「sat」を選びます(input_embedding と output_embedding がともに static の場合)。" src="../../_static/brand/diagrams/overview-light.svg" width="830">
  </picture>
</p>

`StaticLMForCausalLM` は、連続するトークン列のブロック(同梱の設定では 512 トークン)の `{"input_ids": (B, T), "labels": (B, T)}` を入力にとる通常の因果言語モデルで、文ベクトルは使いません。バックボーンの Transformer は config の `text_config` から構築される transformers モデルで、`inputs_embeds` を介して入力を渡します。

```
inputs_embeds = input_embedding(input_ids, E)            # (B, T, H)
hidden        = AutoModel.from_config(text_config)(inputs_embeds=inputs_embeds, attention_mask=...).last_hidden_state
logits        = lm_head(hidden, E)                       # 出力層は output_embedding を参照
loss          = cross_entropy(logits[:, :-1], labels[:, 1:])   # ラベルは transformers の ForCausalLMLoss がずらす
```

transformers の因果言語モデルと同様、`logits[:, t]` がトークン `t + 1` を予測するため、ブロック先頭のトークンは文脈として参照されるのみで予測対象にはならず、追加の BOS 位置も設けません。`forward` は `input_ids`、`attention_mask`、`cache`、`use_cache`、`labels` と Transformer 向けの追加キーワード引数を受け取り、`CausalLMOutputWithPast` を返します。packing した行では `attention_mask` と `position_ids` の代わりに `document_ids` を渡します([training.md](../guides/training.md#packing) を参照)。

`text_config` には `inputs_embeds` に対応した任意の transformers config を指定できます。省略時の既定は `GPT2Config` の既定値に従う GPT-2(幅 768・12 head の Pre-LayerNorm 12 層、幅 3,072 の `gelu_new` MLP、最大 1,024 位置の学習可能な位置埋め込み、dropout 0.1)から、GPT-2 自体のトークン埋め込み表および BOS・EOS の id 50,256 を除いた構成です(`configuration_static_lm.py` の `DEFAULT_TEXT_CONFIG`)。同梱の言語モデル設定(`examples/config/model/lm_*.json`)では、より小さな 1 層の構成(幅 256・4 head、幅 1,024 の厳密な GELU MLP、512 位置、dropout なし)を採用しています。`text_config` を dict で記述する際は `model_type` が必須であり、ライブラリ側の既定 dropout が意図せず有効になるのを防ぐため、既定値が 0 でないすべての dropout 項目(`*dropout*`、`*_pdrop`)を明示しなければエラーになります(GPT-2 や BERT は既定値が 0.1 のため、無効化する場合は `0.0` を指定します)。また、`StaticLMModel` は入力埋め込み層で置き換わる Transformer 自体のトークン埋め込み表を `set_input_embeddings(None)` で除去し、`add_pooling_layer` を受け取るモデル(BERT、RoBERTa)では未使用の勾配なしパラメータが DDP でエラーになるのを防ぐため pooling 層を作らずに構築します。

attention が因果的か双方向かは `model_type` によって決まり(`gpt2` や `llama` は因果的、`bert` は双方向)、StaticLMs 側に切り替え用の設定はありません。`is_decoder: true` を指定しない `bert` のような双方向 Transformer は [`StaticLMForMaskedLM`](#masked-language-model) で使います。`StaticLMForCausalLM` に双方向 Transformer を渡すと、各位置から予測対象のトークン自体を参照してしまうため因果言語モデルとして機能しません(実測では、ランダムなトークン列でも 300 step 後に loss が 0.02 まで下がりました。ランダム予測の理論値は ln 50 = 3.9 です)。Transformer 内の attention モジュールが `is_causal = False` を宣言している場合、`StaticLMForCausalLM` は警告を log に出力しますがエラーにはしません。transformers には因果的か双方向かを一意に判別できる config 項目がなく(`is_decoder` は因果的な GPT-NeoX で `False` になり、双方向の ModernBERT には存在しません)、`is_causal` 属性を持たない実装もありうるためです。

transformers のモデルに加え、staticlms は独自のバックボーンとして RWKV-7(arXiv 2503.14456)の層を重ねた `mixer_body`(`staticlms.models.mixer_body`)を備えています。各層は RMSNorm に続く time mix と、`ffn: "rwkv"` の場合は RMSNorm に続く channel mix で構成され、固定サイズの状態を保持するため decode 1 step の計算量が系列位置によらず一定です。`{"model_type": "mixer_body", "mixers": ["rwkv7", "rwkv7"], "ffn": "rwkv", "hidden_size": 128, "intermediate_size": 360, "head_dim": 64, "lora_rank": 32, "max_position_embeddings": 2048}` のような `text_config` で構築でき、`import staticlms` で登録されるため保存済みモデルは staticlms 単体で読み込めます。CUDA 環境で `rwkv7_kernel: "fla"` を指定すると flash-linear-attention の kernel(extra `fla`)でブロック全体の漸化式を計算し、CUDA 以外では等価な PyTorch 実装で計算するため、`fla` で学習したモデルもそのまま CPU で評価可能です。

`mixer_body` は padding を扱わず、key・value の cache の代わりに各層の time mix 直前の入力・行列状態および channel mix 直前の入力をまとめた `MixerCache` を引き継ぎます。`torch` backend の `StaticLMGenerator` と `StaticLMTextGenerator` はこの `MixerCache` を構築し、prompt を一度処理したあとは状態から 1 token ずつ生成を進めます(研究用 trainer で学習したモデルのように config に `text_start_token_id` がない場合、`StaticLMTextGenerator` では `add_start_token=True` または `False` の明示が必要です)。一方 `model.generate` は `MixerCache` に対応しておらず、`use_cache` を有効にすると `StaticLMGenerator` を案内するエラーになり、`model.generate(..., use_cache=False)` では 1 token ごとに系列全体を再計算します。`onnx` backend では `export_onnx_model` が 1 つの重みファイルを共有する 4 つの graph(出力層あり・なしの 1 token 用 graph と、64 token・16 token のチャンク用 graph)を `onnx/` 以下に書き出します。`StaticLMGenerator` はこれを `RecurrentOnnxBackend` で実行し、prompt を 64 token、16 token の順で大きいチャンクから処理しつつ状態を numpy 配列で引き継ぎます(`model_kwargs={'quantize': 'output'}` で int8 出力層の graph を使用)。リポジトリの研究用 package を import すると追加の mixer(`conv`、`mlstm`、`delta`、`hymba`)が登録されますが、未 import の状態ではそれらを指定した config はエラーになります。

モデルクラスは transformers の慣例にならった 2 段構成です。出力層を持たない `StaticLMModel` は static 埋め込み表・`input_embedding`・`text_model` を保持し、形状 `(B, T, H)` の `last_hidden_state` を含む `BaseModelOutputWithPast` を返します。`StaticLMForCausalLM` はその本体を `model` 属性として保持したうえで `lm_head` を組み合わせるため、本体のパラメータ名は `model.*` となり、因果言語モデルの checkpoint から `StaticLMModel.from_pretrained` で本体だけを読み込めます。`StaticLMForMaskedLM` や独自の head も同じ構成で `StaticLMModel` の上に実装可能です([extending.md](../guides/extending.md))。

`StaticLMForCausalLM` は transformers の `GenerationMixin` を継承しており、`model.generate(input_ids, max_new_tokens=..., do_sample=..., temperature=...)` で Transformer の key・value キャッシュを再利用しながら続きを生成できます(キャッシュの有無で出力トークンは変わりません)。prompt と生成トークンの合計長は Transformer の最大位置数(GPT-2 では `n_positions`)以内に収める必要があります。`do_sample=True` の際、transformers の既定では上位 50 トークンのみからサンプルしますが、`top_k=0` を渡すと指定温度の softmax 全体からのサンプリングになります(`staticlms eval` は `top_k=0` を使用)。生成は生成設定の `eos_token_id` で停止し、`staticlms train` は `add_special_tokens: true`(既定)のとき `[SEP]` を設定し、`false` のときは未設定のままにします。未設定の場合(および `eos_token_id=None` を渡す `staticlms eval`)は常に `max_new_tokens` 個まで生成します。なお、既定のトークン化では新文書の開始を表す `[SEP]` が末尾に付くため、prompt の作成時は `add_special_tokens=False` を指定してください。

`input_embedding` は、各位置のトークン id を Transformer への入力ベクトルへ変換する方式を指定します。

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/embeddings-dark.svg">
    <img alt="input_embedding と output_embedding の各方式における凍結部分(灰色)と学習対象(濃色)の比較図です。入力側では、learned がトークンごとの行を学習し、static が凍結した表 E に学習可能な射影 P を掛け、static_small が E の横に小さな学習可能な表 S を並べます。出力側では、learned が V x H の行列 W を学習し、small_only が学習可能な写像 Q と幅の狭い表 S で低ランク出力を構成し、static が Q で写したベクトルと凍結した表 E の内積をとり、static_small が E に幅の狭い学習可能な表 S を組み合わせます。" src="../../_static/brand/diagrams/embeddings-light.svg" width="830">
  </picture>
</p>

| 名前 | トークン `x` を読む位置の入力 | 学習するもの |
|---|---|---|
| `learned` | `W_e[x]`。トークンごとに学習する行(ベースライン) | 表全体 |
| `learned_proj` | `P W_e[x]`。学習する表を入力側だけで射影 | `W_e`、`P` |
| `static_direct` | `E[x]`。幅が `H` の固定表をそのまま参照 | なし |
| `static` | `P E[x]` | `P` だけ |
| `static_unit` | `P (E[x] / norm(E[x]))`。各行の長さを 1 に正規化 | `P` だけ |
| `static_small` | `P [E[x]; S[x]]`。static な行と幅 64 の学習可能な行を連結 | `P`、`S` |
| `small_only` | `P S[x]`。幅 64 の学習可能な行のみ(対照条件) | `P`、`S` |
| `static_init` | `P E'[x]`。`E'` はモデル構築時に `E` から複製した学習可能な表 | `P`、`E'` |

`static` と `learned_proj` は既定で射影をランダムに初期化します。入出力の幅が等しければ、`input_proj_init: identity` で重みを単位行列、バイアスをゼロに初期化できます。射影はその後も学習します。同じシードで `static` を `static_direct` に変えても、本体と出力層の初期値は変わりません。

ここで `P` は `model.input_embedding.proj`(bias あり)、`S` は `model.input_embedding.small` です。固定方式では凍結された `static_table` を参照するため、学習中も行の値は変化しません。例外にあたるのが、`model.input_embedding.rows_table` に複製した表を学習する `static_init` です。学習開始時点(step 0)では `static` と同一の出力になるため、両者を比較することで「表を初期値として使う効果」と「固定し続ける制約の影響」を切り分けられます。なお `rows_table` には `learned` と同様に weight decay が適用されるため、`weight_decay > 0` の設定では学習に伴ってノルムが減衰します。

`output_embedding` は出力層 `lm_head` の構成を指定します。`learned` と `tied` 以外の方式では最終隠れ状態 `h` を学習可能な線形写像 `Q` で行の幅へ写し、対応する埋め込み表の各行との内積から logits を算出します。

| 名前 | 最終状態 `h` からの logits | 学習するもの |
|---|---|---|
| `learned` | `W h + b`。学習可能な `V x H` 行列 | `W`、`b` |
| `static` | `E (Q h) + b`。固定した static な行との内積 | `Q`(`H` から `D` へ、bias あり)、`b` |
| `static_small` | `[E / sqrt(2); S] (Q h) + b`。固定行の横に幅 `output_small_size` の学習可能な表 `S` を連結 | `Q`(`H` から `D + s` へ)、`S`、`b` |
| `static_init` | `E' (Q h) + b`。`E'` はモデル構築時に `E` から複製した学習可能な表 | `Q`、`E'`、`b` |
| `small_only` | `S (Q h) + b`。幅 `output_small_size` の学習可能な表のみ(ランク `r = output_small_size` の出力層) | `Q`(`H` から `r` へ)、`S`、`b` |
| `tied` | `W h + b`。`learned` または `learned_proj` の `V x H` 行列 `W` を入出力で共有 | `b`(`W` は入力側で計上) |

`Q` は `lm_head.proj`、`S` は `lm_head.small`、`E'` は `lm_head.rows_table`、`b` はトークンごとの `lm_head.bias` です。logits のスケールは `Q` が担うため、独立した温度パラメータはありません。行ベクトルは保存されたノルムのまま計算に使われます(後述の `output_static_unit` で長さ 1 に正規化する場合を除く)。`static_small` は `Q h` を分割して `E (Q_E h) + S (Q_S h)` として計算するため、`V x (D + s)` の結合行列をメモリ上に展開しません。`small_only` は入力側の対照条件を出力側に置いたもので、次元 `r` と行の固定有無を切り分けて比較できます(`r = D` では `static` と同じ計算量で行を学習し、`static_init` はその初期値を `E` にした方式に対応します。`r = H` では低ランクではなく 2 行列の積で表した通常の出力層になります)。

`tied` は `learned` または `learned_proj` の射影前の表を出力側でも使います。`lm_head` が持つパラメータはバイアス `b` だけです。同じ入力方式で出力を `learned` にした場合に比べ、学習パラメータが `V x H` 個減ります。

`output_small_size` は `static_small` と `small_only` では正の値が必須で、それ以外の方式では `0` にします。bias `b` と `Q` の bias は `static` に揃えて全方式で保持します(`Q` の bias はトークンごとの定数オフセットに相当し `b` に吸収可能ですが、要素数は `D + s` 個にとどまります)。

**初期化。** Transformer 最終層の出力は LayerNorm(GPT-2 の `ln_f`、masked language model の `transform`)を経ているため、各成分のスケールはおよそ 1、ノルム `|h|` はおよそ `sqrt(H)` になります。`W` と `Q` を標準偏差 0.02 の正規分布で初期化すると、`learned` の初期 logits の標準偏差は `0.02 sqrt(H)`(`H = 256` で 0.32)です。static な行はノルムの中央値が 1 であるため、`static` と `static_init` の初期スケールも同じ値です。`S` は行ノルムの期待値が 1 になるよう標準偏差 `1 / sqrt(s)` の正規分布から初期化するため、`small_only` も同じスケールに揃います。`static_small` では 2 つの部分が半分ずつノルムを担うよう、`forward` で射影後の `D` 次元側に `1 / sqrt(2)` を掛け(固定表自体は書き換えず、トークンあたり `D` 回の乗算で済みます)、`S` を標準偏差 `1 / sqrt(2 s)` で初期化して結合行の期待ノルムを 1 に保ちます。初期化直後の実測値(GPT-2 4 層・幅 256、`V` = 29,528、potion-base-8M の行、ランダムトークン 8 x 128)では、logits の標準偏差は `learned` が 0.320、`static` と `static_init` が 0.315、`small_only` が `r` = 64 / 128 / 256 で 0.323 / 0.324 / 0.320、`s` = 64 の `static_small` が 0.321(幅 64 の出力表では 0.326)でした。BERT 4 層の `StaticLMForMaskedLM` でも 0.313〜0.321 に収まりました。全方式で `learned` との差は 3% 以内で、初期 loss は全方式で 10.32〜10.37(理論値 ln V = 10.29)です。

もし `S` を `nn.Embedding` と同じ標準偏差 0.02 で初期化すると `small_only` の初期スケールが 1/3〜1/6 に縮んでしまうため、`S` は素のパラメータとして定義し、`StaticLMHeadModel._init_weights` で専用の標準偏差を与えています。同じ `_init_weights` が `b` をゼロ初期化するため、保存済みの本体だけを head つきモデルへ読み込んだ場合も出力層は新規構築時と同じ初期値になります。`static_init` の `E'` は表を渡してモデルを構築する際に複製されるため、`rows_table` を欠いた checkpoint は複製元の表がなく `from_pretrained` でエラーになります([Hugging Face との関係](#hugging-face-との関係) を参照)。なお、モデル構築時に `_init_weights` がスキップされる DeepSpeed ZeRO-3(`zero.Init`)での新規初期化は未検証です(同梱の設定に ZeRO-3 はありません)。

**出力用の別の表。** static な行を使う出力層(`static`、`static_small`、`static_init`)では、config で `output_embedding_size` を指定することで入力側とは別の幅の表を使えます。`static` と `static_small` は 2 つ目の buffer `output_static_table` `(V, output_embedding_size)` として保持・保存し(`_init_weights` で上書きされません)、`static_init` は構築時に `rows_table` へ複製するため追加 buffer を持ちません。未指定時は入力側の `model.static_table` を共有し、state dict のキーも増えません。`staticlms train` は `output_static_model_name_or_path` から出力用の表を読み込み([configuration.md](../guides/configuration.md) を参照)、入出力の表で行数と全トークンの id 対応が一致することを検証し、不一致があれば該当トークンを示して停止します。potion 系モデル(potion-base-8M・4M・2M、幅 256・128・64)は共通の tokenizer を持つため、`output_static_model_name_or_path: minishlab/potion-base-2M` とすれば入力に幅 256、出力に幅 64 の行を組み合わせて計算量を抑えられます。なお `static_table_random_seed` が置き換えるのは入力表のみで、`tokenizer_name_or_path` で語彙を切り詰めた入力表には別の出力表を組み合わせられません。

**長さ 1 に揃えた行。** `output_static_unit: true` を指定すると、`static` と `static_small` は固定行を入力の `static_unit` と同じく長さ 1 に正規化してから内積をとります(`static` は `logits[v] = (Q h) . E[v] / max(|E[v]|, 1e-12) + b[v]`、`static_small` は `[E / sqrt(2); S]` の `E` を正規化行で置換)。正規化するのは表の行のみで、`Q h` の正規化や追加の倍率学習は行いません。生成トークンごとに `V x D` の表を走査する計算が増えるのを避けるため、head モデルは構築時・読み込み時・`load_state_dict` 実行時に一度だけ正規化した行を非保存 buffer `output_unit_table` にキャッシュします(checkpoint のキーは変わらないため設定の有無を問わず相互に読み込めますが、表を直接書き換えた場合や本体 `model.model` 単体への重み読み込みでは `output_unit_table` は更新されません)。`output_cost()` は変わらず、入力表を共有する場合は正規化コピーの分だけメモリが `V x D` 要素増えます。行を学習する `learned`、`static_init`、`small_only` では指定できずエラーになります。

精度が改善する理由としては次の仕組みが推定されます(直接測定したものではありません)。内積の logit は行ノルムに比例しますが、potion の表では頻出語ほど行ノルムが小さく(頻度上位 100 語の中央値が 0.16〜0.22、語彙全体では 1.0)、正規化しないままでは最頻出トークンの予測 logit が抑えられてしまいます。実測(GPT-2 4 層・幅 256、`input_embedding: static_small`、`output_embedding: static`、入出力で同一の potion 表、以前の `staticlm-prepare` で 512 トークン block に切った FineWeb 1 ファイル 1 epoch = 128 block × 10,752 step、AdamW 学習率 3e-3、cosine decay 版 WSD。現在の同梱 config は linear decay)では、指定なしの 1 run と比べて dev の cross-entropy が potion-base-8M(`D` = 256、4 run)で 5.114 から 4.624〜4.629、potion-base-4M(幅 128、1 run)で 5.465 から 4.857、potion-base-2M(幅 64、2 run)で 5.805 から 5.128 および 5.142 へ低下し、発散した run はありませんでした。4M・2M と 8M のうち 2 run では `b` を unigram 対数頻度で初期化しましたが、8M では差は見られませんでした(あり 4.629・4.624、なし 4.628・4.624)。`Q h` も正規化して学習倍率を掛けるコサイン logits は 8M で同等、2M でやや劣る結果でした。`output_embedding: static_small` での `output_static_unit: true` 学習は未実施です。設定例は `examples/config/model/lm_output_static_unit.json` にあります。

**出力層の計算量。** `model.output_cost()` は `lm_head` の学習パラメータ数、参照する固定表の要素数(別表がなければ入力と共有)、および 1 トークンあたりの積和演算回数(行幅 `w` なら `H x w + w x V`、`learned` なら `H x V`、bias は除外)を返し、`staticlms train` でも学習パラメータ数と並べて log に出力されます。`H` = 256、`V` = 29,528、`s` = 64 の場合の値は以下のとおりです。

| `output_embedding` | 表の幅 `D` | `s` または `r` | 学習する | 固定 | トークンあたりの積和 | `learned` との比 |
|---|---|---|---|---|---|---|
| `learned` | - | - | 7,588,696 | 0 | 7,559,168 | 1.00 |
| `static` | 256 | - | 95,320 | 7,559,168 | 7,624,704 | 1.01 |
| `static_init` | 256 | - | 7,654,488 | 0 | 7,624,704 | 1.01 |
| `static_small` | 256 | 64 | 2,001,560 | 7,559,168 | 9,530,880 | 1.26 |
| `static` | 128 | - | 62,424 | 3,779,584 | 3,812,352 | 0.50 |
| `static_init` | 128 | - | 3,842,008 | 0 | 3,812,352 | 0.50 |
| `static_small` | 128 | 64 | 1,968,664 | 3,779,584 | 5,718,528 | 0.76 |
| `static` | 64 | - | 45,976 | 1,889,792 | 1,906,176 | 0.25 |
| `static_init` | 64 | - | 1,935,768 | 0 | 1,906,176 | 0.25 |
| `static_small` | 64 | 64 | 1,952,216 | 1,889,792 | 3,812,352 | 0.50 |
| `small_only` | - | 256 | 7,654,488 | 0 | 7,624,704 | 1.01 |
| `small_only` | - | 128 | 3,842,008 | 0 | 3,812,352 | 0.50 |
| `small_only` | - | 64 | 1,935,768 | 0 | 1,906,176 | 0.25 |

幅 128・64 の行は出力用の別表(potion-base-4M / 2M)を指定した場合、または入出力の両方にその幅の static モデルを使った場合に対応します。`static_init` は複製した学習パラメータを持ち、固定表を保持するのは入力側が固定表を読む構成に限られます。

同梱設定の 1 層 Transformer(幅 256)と 29,528 x 256 の表を組み合わせたモデル全体の実測パラメータ数は次のとおりです(`static_table` は buffer のため `num_parameters()` には含まれません)。

| `input_embedding` | `output_embedding` | `num_parameters()` | 固定の表 |
|---|---|---|---|
| `learned` | `learned` | 16,069,208 | 0 |
| `static` | `learned` | 8,575,832 | 7,559,168 |
| `static_init` | `learned` | 16,135,000 | 0 |
| `learned` | `static` | 8,575,832 | 7,559,168 |
| `static` | `static` | 1,082,456 | 7,559,168 |
| `static_init` | `static` | 8,641,624 | 7,559,168 |

`static_init` では学習対象の複製表を保存し、もう一方の層が固定表を参照する組(`static_init` と `static`)でのみ固定表も併せて保存されます。

## masked language model

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/objectives-dark.svg">
    <img alt="共通の静的な入力埋め込みを用いる 2 種類のモデルです。StaticLMForCausalLM は下三角の因果的 attention を持つ Transformer(既定は GPT-2)で「the cat sat on」を読み、各位置の次のトークン「cat sat on mat」を予測します。StaticLMForMaskedLM は「the [MASK] sat on」を双方向に読んでマスク位置のトークン「cat」を予測し、学習後の本体は文埋め込みモデルとして利用できます。" src="../../_static/brand/diagrams/objectives-light.svg" width="830">
  </picture>
</p>

`StaticLMForMaskedLM` は言語モデルと同じ埋め込み部品に `text_config` の双方向 Transformer(`bert`、`modernbert` など)を組み合わせたエンコーダです。学習時は各ブロック内の一部のトークンをマスクし、マスク位置ごとに元のトークンの予測 loss を計算します([training.md](../guides/training.md#masked-language-model))。

```
hidden = StaticLMModel(input_ids, attention_mask).last_hidden_state   # (B, T, H)。どの位置もほかのすべての位置を読む
logits = lm_head(LayerNorm(GELU(dense(hidden))), E)                  # (B, T, V)。output_embedding を参照
loss   = cross_entropy(logits[labels != -100], labels[labels != -100])   # transformers の ForMaskedLMLoss
```

`logits[:, t]` はラベルをずらさず位置 `t` 自身のトークンを予測します。`forward` は `input_ids`、`attention_mask`、`position_ids`、`labels` と `StaticLMModel` 向けの追加引数を受け取り、`MaskedLMOutput` を返します(`StaticLMModel` は tokenizer が返す `token_type_ids` を受け取って無視し、packing 行用の `document_ids` にも対応します)。`input_embedding` と `output_embedding` の選択肢や出力層の属性名 `lm_head` は因果言語モデルと共通のため、`use_muon` を有効にした場合も学習可能な語彙行列は両モデルとももう一方の optimizer が担当します。

`lm_head` の直前にある dense 層・GELU・LayerNorm(`transform`)は、BERT の `BertPredictionHeadTransform`、RoBERTa の `RobertaLMHead`、ModernBERT の `ModernBertPredictionHead` にならった構成です。この変換層を挟むことで、文埋め込みとして pooling する hidden states を語彙スコア計算の直接の入力と切り離せます。ただし transformers 側の各 head とは異なり、活性化関数と LayerNorm は `text_config` によらず常に厳密な GELU と PyTorch 既定の `eps=1e-5` を使います。学習後の checkpoint を `AutoModel.from_pretrained` で読み込むと出力層を除いた `StaticLMModel` が得られ、そのまま sentence-transformers で文埋め込みモデルとして扱えます([training.md](../guides/training.md#文埋め込みモデルとして使う))。

入力埋め込み層は `[MASK]` も通常のトークンと同様に扱います。`learned`、`static_small`、`small_only`、`static_init` では `[MASK]` に学習可能なパラメータ(専用の行、固定行に連結する幅 64 の行、または複製行)が割り当てられる一方、`static` と `static_unit` では固定ベクトル `P E[mask]` が入力されるため、マスク位置の表現を調整する学習パラメータは射影 `P` のみになります。`minishlab/potion-base-8M` では `[MASK]` の行ノルムが 0.14 と短く(中央値は 1)、一般トークンからは離れている(最大コサイン類似度 0.38)ものの、`[SEP]` の行とほぼ一致しています(コサイン類似度 0.999、距離 0.019)。そのため `static` の初期状態では同一位置に入力された `[MASK]` と `[SEP]` が BERT 層に入る時点でのコサイン類似度が 0.9999 に達します(`static_small` では 0.987)。これが影響しうるのは `add_special_tokens: true`(既定。同梱の WikiText-103 設定では `false`)によってブロック内に `[SEP]` が含まれ、マスク位置が文書境界と区別しにくくなる場合です。もっとも短い検証実験(`wikitext-2` の `[SEP]` を 1% 含む窓、幅 128 の BERT 1 層、600 step、seed 1 つでの学習初期の実測値)では、potion の `[MASK]` 行での loss が 7.27、長さ 1 のランダムベクトルに差し替えた場合が 7.24、`[MASK]` に置換された位置に限ればどちらも 7.32 と明確な差は出ませんでした。`[SEP]` 区切りの文書でエンコーダを学習する際にこの重なり自体を避けたい場合は、マスク行も学習される `static_small` または `static_init` を選んでください。

## registry

各埋め込み方式は `staticlms.models.static_lm.modeling_static_lm` 内の 2 つの dict に登録されており、モデル本体のコードが方式名で条件分岐することはありません。

- `INPUT_EMBEDDINGS: dict[str, InputSpec]`。値は `InputSpec(table, build)`
- `OUTPUT_EMBEDDINGS: dict[str, OutputSpec]`。値は `OutputSpec(table, small, build, tied=False)`

`build` は次元数からモジュールを生成する関数で、`table` は static 埋め込み表の扱い方を `TableUse` で宣言します。

| `TableUse` | 方式の動作 | モデル側の保持 | 該当する方式 |
|---|---|---|---|
| `READ` | `forward` で表の行を参照する | 表を凍結して保持・保存する | 入力の `static`、`static_small`、`static_unit`。出力の `static`、`static_small` |
| `INIT` | 複製した `rows_table` を学習する | 構築時に表を複製し、元の表は保持しない | `static_init` |
| `NONE` | static な行を参照しない | 表を保持しない | `learned`、`small_only`、出力の `tied` |

buffer の有無や config の検証はすべてこの宣言から決まります。本体は入力が `READ` の場合(または別の出力表がなく出力が `READ` の場合)に `static_table` を保持し、head は別の出力表が `READ` の場合に `output_static_table` を保持する仕組みです。各モジュールの `forward` には `READ` なら表テンソル、それ以外なら `None` が渡されます。config の検証でも、`output_small_size` を要する出力方式(`small`)、`output_static_unit` を使える方式(`READ`)、別の出力表を持てる方式(`READ` または `INIT`)をすべて registry から判定し、未登録の方式名は config 生成時にエラーにします。学習時のモデル種別(`static_lm`)を指定するのは、モデル config JSON(`config_name`)または引数の `model_type` です。独自の方式を追加する手順は [extending.md](../guides/extending.md) を参照してください。

## Hugging Face との関係

- `StaticLMConfig`(`model_type = "static_lm"`)は `PreTrainedConfig` のサブクラスです。保持する項目は `text_config`(transformers のマルチモーダルモデルと同様の下位 config で、`get_text_config()` が返し、`generate` もこれを介して Transformer 設定を参照)、`vocab_size`、`embedding_size`、`input_embedding`、`output_embedding`、`output_small_size`、`output_embedding_size`(別の出力表の幅、なければ `null`)、`output_static_unit`、および `from_model2vec`(`staticlms train` を含む)が記録する表の由来情報です。由来情報には Hub の repository 名 `static_model_id`(ローカルディレクトリの場合はビルド環境の path が残らないよう `null`)、解決された commit ハッシュ `static_model_revision`、`model.safetensors` の SHA-256 ダイジェスト `static_model_sha256`(Hub 上の digest と一致しローカルの表も特定可能)、ランダム表対照実験の seed `static_table_random_seed`、`tokenizer_name_or_path` で先頭 `vocab_size` 行に切り詰めた場合の元の行数 `static_table_rows`(切り詰めなしは `null`)、および別の出力表に対する同じ 3 つの `output_static_model_*` が含まれます。以前のバージョンの key(`static_model_name_or_path`、`output_static_model_name_or_path`)を持つ config や、`num_hidden_layers` などの Transformer 項目を `text_config` ではなく最上位に置いた config はエラーになります。
- `import staticlms` を実行すると `StaticLMConfig` と `MixerBodyConfig` が `AutoConfig` に、`StaticLMModel` と `MixerBody` が `AutoModel` に、`StaticLMForCausalLM` が `AutoModelForCausalLM` に、`StaticLMForMaskedLM` が `AutoModelForMaskedLM` に、`StaticLMForSequenceClassification` が `AutoModelForSequenceClassification` に登録されます。そのため因果言語モデル・masked language model のどちらの checkpoint も `AutoModel.from_pretrained` で出力層なしの `StaticLMModel` として読み込め、sentence-transformers の期待する構成と一致します。`staticlms eval` は対象モデルを `AutoModelForCausalLM` 経由で読み込みます。
- 各方式が参照する static 埋め込み表は、名前が `static_table` で終わる persistent buffer(`static_table`、および別の出力表を使う head の `output_static_table`)として保持され、表を参照しない構成(`learned` と `learned` など)では `None` になります。buffer は重みと一緒に保存される一方、学習パラメータではないため optimizer の更新対象や `num_parameters()` の集計から外れ、DDP や DeepSpeed でもモデルのラップ時や各 step で broadcast されません(`_ddp_params_and_buffers_to_ignore`)。その代わり分散学習の開始時に `StaticLMTrainer.train` が全 process の表の一致を 1 回検証し、node 間で cache 内の static モデルの revision が異なるなど不一致があれば `ValueError` で停止します。`save_pretrained` は表も含めて `config.json` と `model.safetensors` に書き出すため、`from_pretrained` 実行時に表を再ダウンロードすることなく同じ logits を復元できます。必要な表 buffer を欠く checkpoint や、`static_init` なのに `rows_table` を欠く checkpoint(`static` の checkpoint を `input_embedding='static_init'` で読み込む場合など)はエラーになります。学習済みの `static` モデルを初期値として `static_init` の学習を始める場合は、表を渡して `static_init` モデルを構築したあと `strict=False` で重みを読み込み、不要な `static_table` を無視しつつ複製済みの `rows_table` を残します。

  ```python
  config = StaticLMConfig.from_dict(static.config.to_dict() | {'input_embedding': 'static_init'})
  model = StaticLMForCausalLM(config, static.static_table)
  model.load_state_dict(static.state_dict(), strict=False)
  ```

  model2vec モデルから新規に `static_init` モデルを作る場合は、`StaticLMForCausalLM.from_model2vec(name, input_embedding='static_init')` を呼びます。
- `staticlms train` は static モデルの tokenizer もモデルと同じディレクトリに保存します。Python から自作したモデルを保存する際は `tokenizer.save_pretrained(path)` も実行してください。`AutoTokenizer.from_pretrained(path)` で特殊トークンの id(`minishlab/potion-base-8M` では `[PAD]` が 0、`[CLS]` が 2、`[SEP]` が 3、`[MASK]` が 4)ごと復元できます。
- バックボーンの Transformer はそれぞれの既定の初期化(GPT-2 では標準偏差 0.02 の正規分布、各層の出力射影は層数に応じて縮小)をそのまま使い、StaticLMs が追加する層の行列と表は標準偏差 0.02 の正規分布、bias はゼロで初期化されます。例外は出力層 `static_small`・`small_only` の学習表 `S` で、標準偏差 `1 / sqrt(s)` の正規分布から初期化されます([言語モデル](#言語モデル) を参照)。
- `attn_implementation`(既定の `sdpa`、`eager`、`flash-attn` パッケージを使う `flash_attention_2`)は内部の Transformer にそのまま渡されます([attention の kernel](../guides/training.md#attention-の-kernel) を参照)。flex attention と Hub の kernel はエラーになり、activation checkpointing は transformers 側の実装を利用します。

## パッケージの構成

```
src/staticlms/
  models/
    static_lm/  configuration_static_lm.py、modeling_static_lm.py(TableUse、registry とそのモジュール、
                StaticLMPreTrainedModel、StaticLMModel、StaticLMForCausalLM、StaticLMForMaskedLM、
                StaticLMForSequenceClassification)
    mixer_body/ modeling_mixer_body.py(MixerBodyConfig、MixerBody、MixerStep、MixerCache)
  static_table.py
  data.py       datasets.load_dataset、トークン化、group_texts によるブロック分割、トークンブロックのディレクトリ
  data_collator.py、parquet.py、sources.py、special_tokens.py、tensor_parallel.py、truecasing.py
  trainer.py、training_args.py、optimization.py、evaluation.py
  model_card.py、model_card_template.md   save_pretrained が出力する Hub モデルカード
  generator.py  StaticLMGenerator、StaticLMTextGenerator、GENERATION_BACKENDS
  backend/      onnx.py、recurrent_onnx.py、quantize.py(ONNX 書き出し、動的量子化、各 backend)
  cli/          __init__.py(staticlms コマンドと schema)、arguments.py、tokenize.py、train.py、
                evaluate.py、serve.py
```
