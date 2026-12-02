# 構成

staticlm には、主となるモデルが 1 つと、研究用のモデルが 2 つあります。言語モデル(`StaticLMForCausalLM`)は Hugging Face の Transformer(config で別のものを指定しなければ GPT-2)に、学習する入力埋め込みか固定した static な入力埋め込みを渡し、テキストの長いブロックの各トークンをそれより前のトークンから予測します。masked language model(`StaticLMForMaskedLM`)は、同じ入力の埋め込みを双方向の Transformer(BERT、ModernBERT)に渡し、マスクしたトークンを予測します。学習した本体は文埋め込みモデルになります。研究用のモデルは `staticlm.experimental` にあります。ReScan デコーダ(`ReScanDecoder`)は、文ベクトル(文中のトークンの static 埋め込み、つまり model2vec の埋め込みの和)から文を生成します。二段の言語モデル(`SpanLM`)は、続く数トークンの区間ごとにまずベクトルを予測し、そこから区間のトークンを出します。このページではデータの形とモデルを説明します。学習の方法は [training.md](training.md) を見てください。

## データの形

| 名前 | 形 | 意味 |
|---|---|---|
| static 埋め込みの表 `E` | `(V, D)` | トークンごとに 1 行。行ノルムの中央値が 1 になるように割ってある。モデルの固定したパラメータ `static_table`(`requires_grad=False`。学習しない)として持ち、重みと一緒に保存する。dtype はモデルのほかの部分と同じで、作ったときは float32、`from_pretrained` に `dtype` を渡せばその dtype |
| `input_ids` | `(B, T)` long | 復元したい文(正解) |
| `labels` | `(B, T)` long | ふつうは `input_ids` と同じ。`-100` は loss で無視する |
| 文ベクトル `z` | `(B, D)` float32 | 既定では `E[input_ids].sum(1)`。`sentence_embedding` で外から渡すこともできる |
| `logits` | `(B, T, V)` | `logits[:, t]` がトークン `t` を予測する(研究用のモデル。言語モデルではトークン `t + 1`) |

学習のバッチは `{"input_ids": (B, T), "labels": (B, T)}` です。`z` はモデルの中で作るので、データの側は表のことを知らなくてよくなっています。

## forward

```
shifted   = [BOS, x_0, ..., x_{T-2}]                     # BOS は id V。埋め込みの行を 1 つ足してある
hidden_t  = token_embedding(shifted_t)
          + conditioning(z, E[x])_t                      # (B, T, H)。x_{<t} だけを使う
          + offset_embedding_t                           # 位置ごとに学習するベクトル
logits    = lm_head(backbone(hidden))
loss      = cross_entropy(logits.float(), labels)
```

位置 `t` が見るのは `z` と `t` より前のトークンだけです。`tests/staticlm/experimental/rescan/test_modeling_rescan.py` で、すべての backbone と条件づけについてこれを確かめています。

`generate(sentence_embedding, num_tokens)` は greedy に生成します。1 トークンごとに forward を 1 回まるごと回しますが、ここで使う文の長さ(32 トークン)なら軽い処理です。transformers の `GenerationMixin.generate` は使いません。`forward` は位置 `t` でトークン `t` を採点し、BOS を暗黙に置きます。一方 `GenerationMixin` は最後の位置から次のトークンを読み、prompt を必要とし、速さは KV cache から得ます。このモデルには KV cache がありません。

## 条件づけ

条件づけのモジュールは、`z` をデコーダにどう渡すかを決めます。`z` と正解の static 埋め込み `E[x]` を受け取り、位置ごとに 1 本のベクトルを返します。

| 名前 | 位置 `t` のベクトル | 役割 |
|---|---|---|
| `raw` | `W_c z` | どの位置にも同じベクトル。基準 |
| `show_rows` | `W_c z + W_r E[x_{t-1}]` | どの行を出したかは見えるが、引き算はデコーダが自分でする。対照 |
| `residual` | `W_c (z - sum_{i<t} E[x_i])` | `z` のうち、出したトークンでまだ説明されていない部分。提案手法 |

`W_c` は `conditioning.sentence_proj`、`W_r` は `conditioning.row_proj` で、どちらも bias なしです。`show_rows` の位置 0 の行はゼロです。

## 研究用のモデルの backbone

| 名前 | モジュール | 補足 |
|---|---|---|
| `transformer` | `TransformerBackbone` | Pre-LayerNorm のブロック(4 head、4 倍の GELU MLP)、学習する位置埋め込み、最後の LayerNorm。`num_hidden_layers: 0` のときは最後の LayerNorm だけで、位置埋め込みも持たない |
| `gru`、`lstm` | `RecurrentBackbone` | 一方向、`num_hidden_layers >= 1`、最後に LayerNorm。cuDNN に bf16 の RNN kernel がないため、bf16 の autocast の中でも float32 で計算する |

### ブロックを staticlm の中に書く理由

Transformer のブロック(`CausalSelfAttention`、`TransformerLayer`)は、`nn.TransformerEncoderLayer` や transformers のモデルを使わず、staticlm の中に約 40 行で書いています。パラメータが試作のものと 1 対 1 に対応する(`att.qkv` が `attn.qkv`、`n1` が `norm1` など。[reproduce.md](reproduce.md) を参照)ので、`check_prelim_parity.py` が試作の重みを読み込み、logits を 1e-5 以内で一致させられます。`nn.TransformerEncoderLayer` は射影の分け方と名前が違い、eval mode では fused kernel に切り替わるため、state dict のキーと数値の両方が変わります。attention の計算そのものは PyTorch の `F.scaled_dot_product_attention` を、RNN の backbone は `nn.GRU` / `nn.LSTM` を使っています。言語モデルには保存した試作の基準値がないので、代わりに transformers のモデルを使います(次の節)。

## 言語モデル

`StaticLMForCausalLM` は通常の因果言語モデルで、予備実験の直接型にあたります。長いブロック(同梱の設定では 512 トークン)の `{"input_ids": (B, T), "labels": (B, T)}` を読み、文ベクトルはありません。Transformer は config の `text_config` から作る transformers のモデルで、`inputs_embeds` から入力を渡します。

```{image} /_static/brand/diagrams/overview-light.svg
:alt: トークン「cat」を、凍結した静的な表(static_table)の 1 行として引きます。その行が入力の埋め込みになり、学習する Transformer(text_model)を通ったあと、出力層(lm_head)が表の各行との内積で語彙全体を採点し、次のトークン「sat」を選びます。input_embedding と output_embedding を static にした場合の図です。
:class: only-light
```

```{image} /_static/brand/diagrams/overview-dark.svg
:alt: トークン「cat」を、凍結した静的な表(static_table)の 1 行として引きます。その行が入力の埋め込みになり、学習する Transformer(text_model)を通ったあと、出力層(lm_head)が表の各行との内積で語彙全体を採点し、次のトークン「sat」を選びます。input_embedding と output_embedding を static にした場合の図です。
:class: only-dark
```

```
inputs_embeds = input_embedding(input_ids, E)            # (B, T, H)
hidden        = AutoModel.from_config(text_config)(inputs_embeds=inputs_embeds, attention_mask=...).last_hidden_state
logits        = lm_head(hidden, E)                       # 出力層は output_embedding を参照
loss          = cross_entropy(logits[:, :-1], labels[:, 1:])   # ラベルは transformers の ForCausalLMLoss がずらす
```

transformers の因果言語モデルと同じく `logits[:, t]` はトークン `t + 1` を予測するので、ブロックの最初のトークンは読むだけで採点しません。BOS の位置はありません。`forward` は `input_ids`、`attention_mask`、`cache`、`use_cache`、`labels` と、Transformer に渡すそのほかのキーワード引数を受け取り、`CausalLMOutputWithPast` を返します。packing した行では、`attention_mask` と `position_ids` の代わりに `document_ids` を渡します([training.md](training.md#packing) を参照)。

`text_config` には、`inputs_embeds` を受け取るモデルなら transformers のどの config でも書けます。既定は予備実験のモデルと同じ形の GPT-2 で、幅 256、4 head の Pre-LayerNorm の層 1 つ、幅 1,024 の厳密な GELU の MLP、512 位置の学習する位置埋め込み、dropout なしです(`configuration_static_lm.py` の `DEFAULT_TEXT_CONFIG`)。`text_config` を dict で書くときは `model_type` が必要です。また、その種類での既定値が 0 でない dropout の項目(`*dropout*`、`*_pdrop`)はすべて書く必要があり、書かないとエラーになります。ライブラリの dropout で知らないうちに学習しないためです。GPT-2 と BERT の既定値は 0.1 なので、それぞれの率を書きます(dropout なしなら 0.0)。attention が因果かどうかはモデルの種類で決まります。`gpt2` や `llama` は因果、`bert` は双方向で、staticlm には切り替えの項目はありません。双方向の Transformer(たとえば `is_decoder: true` を付けない `bert`)は [`StaticLMForMaskedLM`](#masked-language-model) で使います。`StaticLMForCausalLM` で使うと、各位置が採点されるトークンをその位置から見られるので、loss はほぼ 0 まで下がり(ランダムなトークン列で 300 step 後に 0.02。偶然の水準は ln 50 = 3.9。実測)、言語モデルになりません。`StaticLMForCausalLM` は、Transformer の attention のモジュールが `is_causal = False` を宣言していると警告を log に出しますが、モデルは拒否しません。transformers には因果か双方向かを区別する config の項目がなく(`is_decoder` は因果の GPT-NeoX では `False` で、双方向の ModernBERT には存在しない)、`is_causal` を定義しない Transformer もありうるからです。入力埋め込みが置き換えるので、`StaticLMModel` は Transformer 自身のトークンの表を外します(`set_input_embeddings(None)`)。また、クラスが `add_pooling_layer` を受け取る Transformer(BERT、RoBERTa)は pooling の層なしで作ります。pooler の出力はどこからも読まれないので、勾配の来ない学習するパラメータになり、DDP がそれを拒否するからです。

モデルは 2 つのクラスに分かれていて、名前は transformers にならっています。`StaticLMModel` は出力層のないモデルで、static 埋め込みの表、`input_embedding`、Transformer の `text_model` を持ち、`last_hidden_state` が `(B, T, H)` の `BaseModelOutputWithPast` を返します。`StaticLMForCausalLM` はこれを `model` として持ち、`lm_head` を足します。そのため、前者のパラメータは後者では `model.*` という名前になり、言語モデルの checkpoint の本体を `StaticLMModel.from_pretrained` で読めます。`StaticLMForMaskedLM` も同じ形で `StaticLMModel` の上に作っていて、別の head も同じように作れます([extending.md](extending.md))。

`StaticLMForCausalLM` は transformers の `GenerationMixin` を継承しているので、`model.generate(input_ids, max_new_tokens=..., do_sample=..., temperature=...)` でプロンプトの続きを生成できます。ステップの間では Transformer の key と value のキャッシュを使い、キャッシュの有無で出るトークンは変わりません。プロンプトと新しいトークンの合計は Transformer の位置の数(GPT-2 では `n_positions`)に収まる必要があります。`do_sample=True` のとき、`top_k=0` を渡さなければ transformers は確率の高い 50 トークンだけからサンプルします。`staticlm-eval` は `top_k=0` を渡すので、試作の `flow.py` と同じく、各トークンをその温度の softmax 全体からサンプルします。生成の設定には終わりのトークンがないので、`generate` はいつも `max_new_tokens` 個のトークンを足します。プロンプトは `add_special_tokens=False` で作ってください。既定のままだと tokenizer が末尾に `[SEP]` を付け、学習データではそれが新しい文書の始まりを表します。

`input_embedding` は、ある位置で読んだトークンを何に変えるかを決めます。実験 C の軸はこれです。

```{image} /_static/brand/diagrams/embeddings-light.svg
:alt: input_embedding と output_embedding の各方式で、凍結する部分(灰色)と学習する部分(濃色)を示した図です。入力では、learned はトークンごとの行を学習し、static は凍結した表 E を学習する射影 P で読み、static_small は E の隣に小さな学習する表 S を置きます。出力では、learned は V x H の行列 W を学習し、small_only は学習する写像 Q と幅の狭い学習する表 S による低ランクの出力、static は Q を通して凍結した表 E と照合し、static_small は E に小さな学習する補正 S を加えます。
:class: only-light
```

```{image} /_static/brand/diagrams/embeddings-dark.svg
:alt: input_embedding と output_embedding の各方式で、凍結する部分(灰色)と学習する部分(濃色)を示した図です。入力では、learned はトークンごとの行を学習し、static は凍結した表 E を学習する射影 P で読み、static_small は E の隣に小さな学習する表 S を置きます。出力では、learned は V x H の行列 W を学習し、small_only は学習する写像 Q と幅の狭い学習する表 S による低ランクの出力、static は Q を通して凍結した表 E と照合し、static_small は E に小さな学習する補正 S を加えます。
:class: only-dark
```

| 名前 | トークン `x` を読む位置の入力 | 学習するもの |
|---|---|---|
| `learned` | `W_e[x]`。トークンごとに学習する行(基準) | 表全体 |
| `static` | `P E[x]` | `P` だけ |
| `static_unit` | `P (E[x] / norm(E[x]))`。行の長さを 1 にそろえる | `P` だけ |
| `static_small` | `P [E[x]; S[x]]`。static な行と、幅 64 の学習する行を並べる | `P`、`S` |
| `small_only` | `P S[x]`。幅 64 の学習する行だけ(対照) | `P`、`S` |
| `static_init` | `P E'[x]`。`E'` はモデルを作るときに取る `E` の写し | `P`、`E'` |

`P` は `model.input_embedding.proj`(bias あり)、`S` は `model.input_embedding.small` です。static な行はモデルの固定したパラメータ `static_table` から読むので、学習で変わりません。例外は `static_init` で、自分の写し `model.input_embedding.rows_table` を読み、これを学習します。最初の step では `static` とまったく同じ計算になるので、2 つを比べると、表を初期値として使う効果と、固定することの影響を分けて見られます。写しには `learned` の表と同じく weight decay が掛かるので、`weight_decay > 0` のときは少しずつゼロに向かって縮みます。

`output_embedding` は出力層を決めます。`learned` 以外の名前では、最後の状態を学習する写像 `Q` で行の幅に移し、同じ名前の `input_embedding` が読む行との内積を logits にします。

| 名前 | 最後の状態 `h` からの logits | 学習するもの |
|---|---|---|
| `learned` | `W h + b`。学習する `V x H` の行列 | `W`、`b` |
| `static` | `E (Q h) + b`。固定した static な行との内積 | `Q`(`H` から `D` へ、bias あり)、`b` |
| `static_small` | `[E / sqrt(2); S] (Q h) + b`。固定した行の横に、幅 `output_small_size` の学習する表 `S` を並べる | `Q`(`H` から `D + s` へ)、`S`、`b` |
| `static_init` | `E' (Q h) + b`。`E'` はモデルを作るときに `E` から作る写し | `Q`、`E'`、`b` |
| `small_only` | `S (Q h) + b`。幅 `output_small_size` の学習する表だけ。ランク `r = output_small_size` の学習する出力層 | `Q`(`H` から `r` へ)、`S`、`b` |

`Q` は `lm_head.proj`、`S` は `lm_head.small`、`E'` は `lm_head.rows_table`、`b` は `lm_head.bias`(トークンごとに 1 つ)です。logits の大きさも `Q` が決めるので、温度のパラメータは別に持ちません。行は保存されているまま、長さもそのまま使います(`output_static_unit` で長さを 1 に揃える場合を除きます。後述)。`static_small` は `Q h` を 2 つに分けて `E (Q_E h) + S (Q_S h)` と計算するので、`V x (D + s)` の表を作りません。`small_only` は入力の `small_only` を出力側に置いたもので、行を固定するかどうかと次元 `r` を切り離して比べられます。`r = D` の `small_only` は `static` と同じ計算量で行を学習し、`static_init` は static な行を初期値にして学習します。`r = H` の `small_only` はもう低ランクではなく、学習する出力層を 2 つの行列の積に分けたものです。

`output_small_size` は `static_small` と `small_only` では必須で、ほかの名前では 0 にします。bias `b` と `Q` の bias は、`static` と同じくどの名前でも持ちます。`Q` の bias はトークンごとの定数を足すだけで `b` でも表せますが、`D + s` 個しか増えません。

初期化。Transformer の出力は LayerNorm(GPT-2 の `ln_f`、masked language model の `transform`)を通るので、各成分の大きさは 1 程度、`|h|` は `sqrt(H)` 程度です。`W` と `Q` は正規分布(標準偏差 0.02)から取るので、`learned` の logits の標準偏差は最初 `0.02 sqrt(H)`、`H = 256` で 0.32 です。static な行は長さの中央値が 1 なので、`static` と `static_init` も同じ大きさから始まります。`S` は正規分布(標準偏差 `1 / sqrt(s)`)から取り、行の長さの期待値を static な行と同じ 1 にします。そのため `small_only` も同じ大きさから始まります。`static_small` では、行の 2 つの部分がそれぞれ長さの半分を受け持ちます。`forward` が static な部分を `1 / sqrt(2)` 倍し(射影した `D` 個の値に掛けるので、固定した表はそのままで、トークンあたり `D` 回の乗算で済みます)、`S` は標準偏差 `1 / sqrt(2 s)` で取ります。これで行全体の長さの期待値が static な行と同じ 1 になります。初期化した直後の測定値(GPT-2 4 層、幅 256、`V` = 29,528、potion-base-8M の行、ランダムなトークン 8 x 128)では、logits の標準偏差は `learned` が 0.320、`static` と `static_init` が 0.315、`small_only` が `r` = 64 / 128 / 256 で 0.323 / 0.324 / 0.320、`s` = 64 の `static_small` が 0.321(幅 64 の出力用の表では 0.326)でした。BERT 4 層の `StaticLMForMaskedLM` では 0.313 から 0.321 です。どの名前も `learned` との差は 3% 以内です。初期の loss はどの名前でも 10.32 から 10.37 で、ln V = 10.29 に近い値です。`S` を `nn.Embedding` と同じ正規分布(標準偏差 0.02)から取ると `small_only` は 3 から 6 分の 1 の大きさで始まるので、`S` は素のパラメータにして、`StaticLMHeadModel._init_weights` が専用の大きさで取ります。同じ `_init_weights` が `E'` に static な行を写し、`b` をゼロにするので、保存した body を head のモデルに読み込むときのように checkpoint にない出力層も、新しく作ったモデルと同じ初期値から始まります。入力の `static_init` の学習する行も、同じように `StaticLMModel._init_weights` が static な行を写します。DeepSpeed ZeRO-3 は確かめていません。transformers は ZeRO-3 でモデルを作るとき(`zero.Init`)に `_init_weights` を呼ばないので、そこで一から作ったモデルはこの初期値になりません。同梱の設定に ZeRO-3 を使うものはありません。

**出力用の別の表。** static な行を読む出力層(`static`、`static_small`、`static_init`)は、入力とは別の表と照合できます。config で `output_embedding_size` を指定すると、head のモデルは 2 つ目の固定したパラメータ `output_static_table` `(V, output_embedding_size)` を持ちます。これは `static_table` と同じく保存・読み込みされ、読み込んだ後に固定し直され、`_init_weights` が値を取り直すこともありません。指定しなければ出力は入力の `model.static_table` を読み、state dict のキーも増えません。`staticlm-train` は `output_static_model_name_or_path` からこの表を読みます([configuration.md](configuration.md) を参照)。2 つの static なモデルは語彙が同じでなければなりません。表の行数が等しく、2 つの tokenizer がどのトークンにも同じ id を与えることを確かめ、違えば異なるトークンを示して `staticlm-train` が止まります。potion のモデル(potion-base-8M、4M、2M。幅は 256、128、64)は tokenizer が同じなので、`output_static_model_name_or_path: minishlab/potion-base-2M` とすると、入力は potion-base-8M の幅 256 の行のまま、出力は幅 64 の行を使います。`static_table_random_seed` で置き換わるのは入力の表だけです。

**長さ 1 に揃えた行。** `output_static_unit: true` にすると、`static` と `static_small` は固定の行を長さ 1 に揃えてから照合します。入力の `static_unit` が読むのと同じ行です。`static` は `logits[v] = (Q h) . E[v] / max(|E[v]|, 1e-12) + b[v]` を計算し、`static_small` は `[E / sqrt(2); S]` の `E` をこの行に置き換えます。揃えるのは行だけで、`Q h` は揃えず、`Q` のほかに倍率も学習しません。head のモデルは出力の表(別の表があればそちら)を、モデルを作るときと読み込むときに一度だけ揃えて、buffer `output_unit_table` に持ちます。`output_table` が返すのはこの buffer です。forward のたびに揃えても logits は同じですが、生成する 1 トークンごとに `V x D` の表をもう一度なめることになります。buffer は保存しないので、checkpoint のキーはこの指定の有無で変わらず、どちらの checkpoint もどちらの設定で読めます。head のモデルの `load_state_dict` も読み込んだ行を揃えます。ただし、表をその場で書き換えた場合や、本体の `model.model` にだけ重みを読み込んだ場合は、揃えた行は元のまま残ります。`output_cost()` は変わりません。出力が入力の表を共有するときは、揃えた写しの分だけメモリが `V x D` 個増えます。行を学習する `learned`、`static_init`、`small_only` と組み合わせると、config と、組み立て時の head のモデルが例外にします。効く理由の見立ては次のとおりです。logit は行の長さに比例しますが、potion の表では頻出語の行が短く(頻度上位 100 語の行の長さの中央値が 0.16〜0.22、表全体では 1.0)、固定の行のままでは、言語モデルが最もよく予測するトークンの logit が抑えられます。これは推定で、直接は測っていません。測定の条件は、GPT-2 の 4 層・幅 256、`input_embedding: static_small`、`output_embedding: static`、入力と出力で同じ potion の表、FineWeb の 1 ファイルを 512 トークンの block に切って 1 epoch(128 block を 10,752 step。トークン化は以前の `staticlm-prepare`)、AdamW の学習率 3e-3、WSD の schedule の decay は cosine です(同梱の config はいまは linear に decay します)。dev の cross-entropy は、potion-base-8M(`D` = 256、4 本)で 5.114 から 4.624〜4.629、potion-base-4M(128、1 本)で 5.465 から 4.857、potion-base-2M(64、2 本)で 5.805 から 5.128 と 5.142 になりました。比べた相手は、この指定なしの 1 本ずつです。発散した run はありません。4M と 2M の run と 8M の 2 本は、`b` を unigram の頻度の対数から始めていますが、8M では差が出ていません(あり 4.629 と 4.624、なし 4.628 と 4.624)。コサイン logits(`Q h` も長さ 1 に揃え、学習する倍率を掛ける)は 8M で同等、2M でやや悪い結果でした。`static_small` にこの指定をした学習はまだしていません。例は `config/model/lm_output_static_unit.json` です。

出力層の計算量。`model.output_cost()` は、`lm_head` の学習するパラメータ数、照合する static な行の固定した値の数(別の表がなければ入力と共有)、位置ごとの積和の回数を返します。行の幅が `w` の出力層では `H x w + w x V`、`learned` では `H x V` で、bias は数えません。`staticlm-train` は学習するパラメータ数と並べてこれを log に出します。`H` = 256、`V` = 29,528、`s` = 64 では次のとおりです。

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

幅 128 や 64 の表は、出力用の別の表(potion-base-4M や 2M)か、入出力の両方にその幅の static なモデルを使ったものです。`static_init` の表は学習する写しで、元にした固定の表も一緒に保存されます。

既定の Transformer(幅 256、1 層)と 29,528 x 256 の表での、学習するパラメータ数と全体のパラメータ数です(組み立てたモデルで数えた値。全体には固定の表 7,559,168 個を含みます)。

| `input_embedding` | `output_embedding` | 学習する | 全体 |
|---|---|---|---|
| `learned` | `learned` | 16,069,208 | 23,628,376 |
| `static` | `learned` | 8,575,832 | 16,135,000 |
| `static_init` | `learned` | 16,135,000 | 23,694,168 |
| `learned` | `static` | 8,575,832 | 16,135,000 |
| `static` | `static` | 1,082,456 | 8,641,624 |
| `static_init` | `static` | 8,641,624 | 16,200,792 |

GPT-2 の層のパラメータは試作のブロックと同じです。Transformer を transformers のものにする前より、どの値も 256 少なくなっています。BOS の行とベクトルがなくなったためです(`static_small` と `small_only` は、小さな表の幅 64 の BOS の行もなくなります)。

`static_init` のモデルは、固定の表と学習する写しの 2 つを保存します。

## masked language model

`StaticLMForMaskedLM` は、言語モデルと同じ部品で作るエンコーダで、`text_config` に双方向の Transformer(`bert`、`modernbert` など)を書いて使います。学習では、各ブロックのトークンの一部をマスクし、選んだ位置ごとに元のトークンで採点します([training.md](training.md#masked-language-model))。

```{image} /_static/brand/diagrams/objectives-light.svg
:alt: 同じ静的な入力の埋め込みの上に作る 2 つのモデルです。StaticLMForCausalLM は「the cat sat on」を読んで各位置の次のトークン「cat sat on mat」を予測し、attention は因果的(下三角)で、Transformer は既定で GPT-2 です。StaticLMForMaskedLM は「the [MASK] sat on」を両方向に読んで、隠したトークン「cat」を予測します。学習した本体は文の埋め込みのモデルとして使えます。
:class: only-light
```

```{image} /_static/brand/diagrams/objectives-dark.svg
:alt: 同じ静的な入力の埋め込みの上に作る 2 つのモデルです。StaticLMForCausalLM は「the cat sat on」を読んで各位置の次のトークン「cat sat on mat」を予測し、attention は因果的(下三角)で、Transformer は既定で GPT-2 です。StaticLMForMaskedLM は「the [MASK] sat on」を両方向に読んで、隠したトークン「cat」を予測します。学習した本体は文の埋め込みのモデルとして使えます。
:class: only-dark
```

```
hidden = StaticLMModel(input_ids, attention_mask).last_hidden_state   # (B, T, H)。どの位置もほかのすべての位置を読む
logits = lm_head(LayerNorm(GELU(dense(hidden))), E)                  # (B, T, V)。output_embedding を参照
loss   = cross_entropy(logits[labels != -100], labels[labels != -100])   # transformers の ForMaskedLMLoss
```

`logits[:, t]` はトークン `t` 自身を予測し、ラベルはずらしません。`forward` は `input_ids`、`attention_mask`、`position_ids`、`labels` と、`StaticLMModel` に渡すそのほかのキーワード引数(tokenizer の `token_type_ids` は受け取るが読まない。packing した行の `document_ids` も受け取る)を受け取り、`MaskedLMOutput` を返します。`input_embedding` と `output_embedding` は言語モデルと同じ選択肢で、出力層もここで `lm_head` という名前です。そのため `use_muon` は、どちらのモデルでも学習する語彙の行列をもう一方の optimizer に任せます。

`lm_head` の前の dense 層、GELU、LayerNorm(`transform`)は、transformers の masked language model の head にならったものです。BERT の `BertPredictionHeadTransform`、RoBERTa の `RobertaLMHead`、ModernBERT の `ModernBertPredictionHead` は、どれもこの位置にこれらを置いています。これがあるので、文埋め込みモデルが pooling する hidden states そのものを語彙の採点の入力にしなくて済みます。これらの head と違い、活性化関数と LayerNorm は Transformer の config に従いません。どの `text_config` でも厳密な GELU と PyTorch の `eps=1e-5` です。

学習した本体が文埋め込みモデルです。masked language model の checkpoint を `AutoModel.from_pretrained` で読むと `StaticLMModel` になり、sentence-transformers はこれを読みます([training.md](training.md#文埋め込みモデルとして使う))。

入力の埋め込みは `[MASK]` をほかのトークンと同じに扱います。`learned`、`static_small`、`small_only`、`static_init` では、`[MASK]` は学習する行を持ちます(自分の行、固定の行の隣にある学習する幅 64 の行、または static な行の学習するコピー)。`static` と `static_unit` は固定の static な行を読むので、マスクした位置は `P E[mask]` として Transformer に入り、それをどう読むかは `P` だけが学びます。`minishlab/potion-base-8M` では、この行は短く(ノルム 0.14。中央値は 1)、どの普通のトークンとも離れています(コサインは最大 0.38)が、`[SEP]` の行とはほぼ同じです(コサイン 0.999、距離 0.019)。`static` の初期状態では、BERT の層が同じ位置で受け取る `[MASK]` と `[SEP]` のベクトルのコサインは 0.9999 です(`static_small` では 0.987)。これが問題になるのはブロックに `[SEP]` があるときだけで、ブロックに `[SEP]` が入るのは `add_special_tokens: true`(既定。同梱の WikiText-103 の設定では `false`)のときです。そのときマスクした位置は文書の境目とほとんど区別できません。短い学習では両者の差は出ませんでした。`[SEP]` を含む wikitext-2 の窓(トークンの 1%)で、幅 128 の BERT の層 1 つを 600 step 学習すると、マスクしたトークンの loss は potion の行で 7.27、代わりに長さ 1 のランダムな行を入れると 7.24、`[MASK]` を見せた位置ではどちらも 7.32 でした(seed 1 つ、学習の初期)。この段落の値はすべて実測です。`[SEP]` で区切った文書でエンコーダを学習するなら、マスクの行を学習する `static_small` か `static_init` を使えば、この問題を避けられます。

## 二段の言語モデル

`SpanLM` は予備実験の実験 A(`sd.py --mode span` と `--mode planner`)です。ブロックを `K = span_length` トークン(同梱の設定では 8)ずつの区間に切ります。計画器が区間ごとのベクトルをそれより前の区間から予測し、実現器がそのベクトルを受け取って区間のトークンを出します。

| 名前 | 形 | 意味 |
|---|---|---|
| 内容ベクトル `c_s` | `(B, S, D)` | `sum_k E[x_{s,k}]`。区間の static な行の和 |
| 順序ベクトル `o_s` | `(B, S, D)` | `sum_k gamma^k E[x_{s,k}] / norm(E[x_{s,k}])`。順序も運ぶ |
| 区間ベクトル `z_s` | `(B, S, D)` または `(B, S, 2D)` | `c_s`(`target: content`)または `[c_s; o_s]`(`target: content_order`) |

計画器(`SpanPlanner`)は区間ごとに要約(内容ベクトル、順序ベクトル、重みを逆にした順序ベクトル、トークンの小さな学習する埋め込みの和と末尾 4 トークンの分)を作り、学習する BOS ベクトルの後ろに 1 区間ずらして並べ、区間の上で `TransformerBackbone` を回し、`plan_head` で区間ベクトルの予測にします。区間 `s` が見るのは区間 `0 .. s-1` だけです。

実現器はブロック全体の上の因果 Transformer で、各位置の入力に、その位置の区間の区間ベクトルをデコーダと同じ方法で射影して足します。`content_conditioning` はデコーダの `raw` か `residual` のモジュールを区間の中で使うもので、順序の部分には別の射影があり(`residual` では位置ごとに学習する `exp(log_scale[k])` を掛ける。初期値は `gamma^-k`)、`offset_embedding` が区間の中の位置を表します。

`plan` は、実現器がどの区間ベクトルを受け取り、計画器がどう学習するかを決めます。

| `plan` | 実現器が読むもの | loss |
|---|---|---|
| `joint` | 予測 | CE + `plan_loss_weight` x 回帰。どちらも計画器に届く |
| `detach` | 予測(勾配を止める) | 同じ。ただし計画器に届くのは回帰だけ |
| `free` | 予測(自由な潜在) | CE |
| `oracle` | 正解の区間ベクトル(計画器なし)。学習中は `plan_noise` を足す | CE |
| `flow` | 正解の区間ベクトル。学習中は `plan_noise` を足す | CE + `plan_loss_weight` x flow のヘッドの flow matching の loss |

回帰の loss は、ベクトルの半分ずつで二乗誤差を足し、区間で平均したものです。`planner_only: true` は実現器を持たず、計画器を回帰だけで学習します(`sd.py --mode planner`)。`plan: flow`(実験 B。試作の `flow.py`)では、`FlowHead` が区間ベクトルを予測する代わりにサンプルできるよう学習します。ベクトルは `flow.code_mean` と `flow.code_std` で標準化します。この 2 つは学習の前に `fit_to_data` が学習データのブロック 256 個(`seed` で引く)から決め、重みと一緒に保存します。ガウスノイズから標準化したベクトルへの道 `z_t = (1 - t) noise + t z` を考え、残差つきの MLP(幅 1,024 のブロック 4 つ)が `z_t`、計画器の文脈、`t` の正弦波の特徴から速度 `z - noise` を予測します。`generate(prompt, num_spans, flow_steps)` は次の区間ベクトルを Euler 法でサンプルし、区間を greedy に復号します。`decode_spans` は与えたベクトルを復号します。`flow_unconditional: true` はヘッドに文脈を与えません(計画器なし)。その loss の基準です。

`plan: oracle` と `flow` では、各位置が自分の区間の区間ベクトル(区間の後ろのトークンを含む)を見ます。これは正解を与える実験の意図どおりで、因果性を保つのは予測した計画の場合だけです。`flow` での生成が読むのは、サンプルしたベクトルとそれより前のトークンだけです。

## registry

どの選択も dict から名前で引くので、ほかのコードはこの名前で分岐しません。

- `staticlm.models.input_embeddings.INPUT_EMBEDDINGS: dict[InputEmbedding, factory]`
- `staticlm.models.output_embeddings.OUTPUT_EMBEDDINGS: dict[OutputEmbedding, factory]`
- `staticlm.experimental.rescan.conditioning.CONDITIONINGS: dict[Conditioning, type[nn.Module]]`
- `staticlm.experimental.backbones.BACKBONES: dict[Backbone, factory]`

`InputEmbedding`、`OutputEmbedding`、`Conditioning`、`Backbone` は `StrEnum` です。config はその文字列を持ち、知らない名前は config を作った時点で拒否します。学習では、モデルの config の JSON(`config_name`)の `model_type`、JSON を渡さないときは引数の `model_type` でモデル(`rescan`、`static_lm`、`span_lm`)を選び、モデルごとに config の項目が決まっています。追加の手順は [extending.md](extending.md) にあります。

## Hugging Face との関係

- `StaticLMConfig`(`model_type = "static_lm"`)、`ReScanConfig`(`"rescan"`)、`SpanLMConfig`(`"span_lm"`)は `PreTrainedConfig` です。`StaticLMConfig` が持つのは、`text_config`(transformers のマルチモーダルのモデルと同じ形の下位の設定。`get_text_config()` がこれを返し、`generate` はこれを通して Transformer の設定を読みます)、`vocab_size` と `embedding_size`(static 埋め込みの表)、`input_embedding`、`output_embedding`、`output_small_size`、`output_embedding_size`(出力用の別の表の幅。なければ `null`)、`output_static_unit`(固定の出力の行を長さ 1 に揃える)、表の出所の記録である `static_model_name_or_path`、`static_model_revision`、`output_static_model_name_or_path`、`output_static_model_revision`(`staticlm-train` が書き込む)です。`num_hidden_layers` のような Transformer の項目は `text_config` に書きます。上の階層に書くと config を拒否します。
- `import staticlm` で設定が `AutoConfig` に登録されます。`StaticLMModel` は `AutoModel` に、`StaticLMForCausalLM` は `AutoModelForCausalLM` に、`StaticLMForMaskedLM` は `AutoModelForMaskedLM` に登録されるので、どちらの checkpoint を `AutoModel.from_pretrained` で読んでも、sentence-transformers が想定するとおり出力層のないモデルになります。`ReScanDecoder` と `SpanLM` は `AutoModel` と `AutoModelForCausalLM` の両方に登録されます。`staticlm-eval` はどのモデルも `AutoModelForCausalLM` で読みます。
- どのモデルも static 埋め込みの表を固定したパラメータ `static_table` として持ちます(`models/modeling_utils.py` の `StaticTablePreTrainedModel`)。出力用の別の表を持つ言語モデルの head は `output_static_table` も持ちます。名前が `static_table` で終わるパラメータが、こうした表です。`save_pretrained` は表も含めて `config.json` と `model.safetensors` を書くので、読み込むときに表をダウンロードし直すことはありません。`from_pretrained` で同じ logits に戻り、表は固定されたままです。transformers の読み込みは読んだパラメータをすべて学習するものとして作り直すので、`from_pretrained` がそれぞれの表の `requires_grad=False` を設定し直します。表を buffer ではなくパラメータにしているのは、DeepSpeed AutoTP の統合した保存(0.20.x)がパラメータしか集めないからです。
- `staticlm-train` は static なモデルの tokenizer をモデルと同じディレクトリに保存します。自分でモデルを作ったときは `tokenizer.save_pretrained(path)` で保存してください。`AutoTokenizer.from_pretrained(path)` で特殊トークンの id ごと読み直せます。`minishlab/potion-base-8M` では `[PAD]` が 0、`[CLS]` が 2、`[SEP]` が 3、`[MASK]` が 4 です。
- 言語モデルの Transformer は自分の初期化を使います(GPT-2 では正規分布、標準偏差 0.02。各層の出力の射影は深さに応じて小さくする)。staticlm が足す層は transformers の既定で、行列と表は正規分布(標準偏差 0.02)、bias はゼロです。例外は出力層 `static_small` と `small_only` の学習する表 `S` で、標準偏差 `1 / sqrt(s)` の正規分布から取ります([言語モデル](#言語モデル) を参照)。研究用のモデルは、基準にした実験と同じ PyTorch の既定(`reset_parameters`)のままです。
- `attn_implementation`(既定の `sdpa` か `eager`)は Transformer まで届きます。flash attention と flex attention は、対応する Transformer で確かめるまで拒否します。activation checkpointing は transformers のものを使います。

## パッケージの構成

```
src/staticlm/
  models/       input_embeddings.py、output_embeddings.py、static_table.py、modeling_utils.py(共通の部品)
    static_lm/  configuration_static_lm.py、modeling_static_lm.py(StaticLMPreTrainedModel、StaticLMModel、
                StaticLMForCausalLM、StaticLMForMaskedLM)
  experimental/ 研究用のモデル。`import staticlm` で登録されるが、`staticlm` からは export しない
    base.py     その基底クラス(初期化、activation checkpointing の確認)
    backbones.py 自前の Transformer と RNN のブロック
    rescan/     configuration_rescan.py、modeling_rescan.py、conditioning.py
    span_lm/    configuration_span_lm.py、modeling_span_lm.py
    evaluation.py それらの staticlm-eval の指標
  data/         language_modeling.py(datasets.load_dataset、トークン化、group_texts でブロックにまとめる)、packing.py
  train/        arguments.py、distributed.py、optimizers.py、schedulers.py、trainer.py、run.py
  eval/         arguments.py、metrics.py、run.py
```
