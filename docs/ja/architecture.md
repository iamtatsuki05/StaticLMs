# 構成

staticlm には、主となるモデルが 1 つと、研究用のモデルが 2 つあります。言語モデル(`StaticLMForCausalLM`)は、長い窓の各トークンをそれより前のトークンから予測します。入力の埋め込みは、学習するものと固定した static なものから選べます。研究用のモデルは `staticlm.experimental` にあります。ReScan デコーダ(`ReScanDecoder`)は、文ベクトル(文中のトークンの static 埋め込み、つまり model2vec の埋め込みの和)から文を生成します。二段の言語モデル(`SpanLM`)は、続く数トークンの区間ごとにまずベクトルを予測し、そこから区間のトークンを出します。このページではデータの形とモデルを説明します。学習の方法は [training.md](training.md) を見てください。

## データの形

| 名前 | 形 | 意味 |
|---|---|---|
| static 埋め込みの表 `E` | `(V, D)` float32 | トークンごとに 1 行。行ノルムの中央値が 1 になるように割ってある。モデルの固定したパラメータ `static_table`(`requires_grad=False`。学習しない)として持ち、重みと一緒に保存する |
| `input_ids` | `(B, T)` long | 復元したい文(正解) |
| `labels` | `(B, T)` long | ふつうは `input_ids` と同じ。`-100` は loss で無視する |
| 文ベクトル `z` | `(B, D)` float32 | 既定では `E[input_ids].sum(1)`。`sentence_embedding` で外から渡すこともできる |
| `logits` | `(B, T, V)` | `logits[:, t]` がトークン `t` を予測する |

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

## backbone

| 名前 | モジュール | 補足 |
|---|---|---|
| `transformer` | `TransformerBackbone` | Pre-LayerNorm のブロック(4 head、4 倍の GELU MLP)、学習する位置埋め込み、最後の LayerNorm。`num_hidden_layers: 0` のときは最後の LayerNorm だけで、位置埋め込みも持たない |
| `gru`、`lstm` | `RecurrentBackbone` | 一方向、`num_hidden_layers >= 1`、最後に LayerNorm。cuDNN に bf16 の RNN kernel がないため、bf16 の autocast の中でも float32 で計算する |

### ブロックを staticlm の中に書く理由

Transformer のブロック(`CausalSelfAttention`、`TransformerLayer`)は、`nn.TransformerEncoderLayer` や transformers のモデルを使わず、staticlm の中に約 40 行で書いています。パラメータが試作のものと 1 対 1 に対応する(`att.qkv` が `attn.qkv`、`n1` が `norm1` など。[reproduce.md](reproduce.md) を参照)ので、`check_prelim_parity.py` が試作の重みを読み込み、logits を 1e-5 以内で一致させられます。`nn.TransformerEncoderLayer` は射影の分け方と名前が違い、eval mode では fused kernel に切り替わるため、state dict のキーと数値の両方が変わります。attention の計算そのものは PyTorch の `F.scaled_dot_product_attention` を、RNN の backbone は `nn.GRU` / `nn.LSTM` を使っています。

## 言語モデル

`StaticLMForCausalLM` は通常の因果言語モデルで、予備実験の直接型にあたります。読むバッチはデコーダと同じ `{"input_ids": (B, T), "labels": (B, T)}` ですが、窓は長く(同梱の設定では 512 トークン)、文ベクトルはありません。

```
shifted   = [BOS, x_0, ..., x_{T-2}]                     # BOS は id V
hidden    = input_embedding(shifted, E)                  # (B, T, H)
logits    = lm_head(backbone(hidden))                    # backbone は上の TransformerBackbone。出力層は output_embedding を参照
loss      = cross_entropy(logits.float(), labels)
```

`logits[:, t]` がトークン `t` をそれより前のトークンから予測する点はデコーダと同じなので、窓のファイルとデータセットはそのまま共有します。backbone はデコーダの `TransformerBackbone` です。`num_hidden_layers: 0` のときは直前のトークンしか見ません。`forward` は transformers の `CausalLMOutput`(`loss`、`logits`)を返します。

モデルは 2 つのクラスに分かれていて、名前は transformers にならっています。`StaticLMModel` は出力層のないモデルで、static 埋め込みの表、`input_embedding`、`backbone` を持ち、渡されたトークンを hidden states `(B, T, H)` にします。`StaticLMForCausalLM` はこれを `static_lm` として持ち、トークンをずらして `lm_head` を足します。そのため、前者のパラメータは後者では `static_lm.*` という名前になります。別の head も同じ形で `StaticLMModel` の上に作れます([extending.md](extending.md))。

`StaticLMForCausalLM` は transformers の `GenerationMixin` を継承しているので、`model.generate(input_ids, max_new_tokens=..., do_sample=..., temperature=...)` でプロンプトの続きを生成できます。`generate` は最後の位置から次のトークンを読みますが、このモデルでは位置 `t` がトークン `t` を予測します。そこで、各ステップでそれまでのトークンの後ろに仮の位置を 1 つ足しています。KV キャッシュはなく、ステップごとに全体を forward します。プロンプトと新しいトークンの合計は `max_position_embeddings` に収まる必要があります。`do_sample=True` のとき、`top_k=0` を渡さなければ transformers は確率の高い 50 トークンだけからサンプルします。`staticlm-eval` は `top_k=0` を渡すので、試作の `flow.py` と同じく、各トークンをその温度の softmax 全体からサンプルします。

`input_embedding` は、ある位置で読んだトークンを何に変えるかを決めます。実験 C の軸はこれです。

| 名前 | トークン `x` を読む位置の入力 | 学習するもの |
|---|---|---|
| `learned` | `W_e[x]`。トークンごとに学習する行(基準) | 表全体 |
| `static` | `P E[x]` | `P` だけ |
| `static_unit` | `P (E[x] / norm(E[x]))`。行の長さを 1 にそろえる | `P` だけ |
| `static_small` | `P [E[x]; S[x]]`。static な行と、幅 64 の学習する行を並べる | `P`、`S` |
| `small_only` | `P S[x]`。幅 64 の学習する行だけ(対照) | `P`、`S` |
| `static_init` | `P E'[x]`。`E'` はモデルを作るときに取る `E` の写し | `P`、`E'` |

`P` は `static_lm.input_embedding.proj`(bias あり)、`S` は `static_lm.input_embedding.small` です。`learned` 以外では、BOS の static な行はゼロで、位置 0 に学習するベクトル `static_lm.input_embedding.bos` を足します。static な行はモデルの固定したパラメータ `static_table` から読むので、学習で変わりません。例外は `static_init` で、自分の写し `static_lm.input_embedding.rows_table` を読み、これを学習します。最初の step では `static` とまったく同じ計算になるので、2 つを比べると、表を初期値として使う効果と、固定することの影響を分けて見られます。写しには `learned` の表と同じく weight decay が掛かるので、`weight_decay > 0` のときは少しずつゼロに向かって縮みます。

`output_embedding` は出力層を決めます。

| 名前 | 最後の状態 `h` からの logits | 学習するもの |
|---|---|---|
| `learned` | `W h + b`。学習する `V x H` の行列 | `W`、`b` |
| `static` | `E (Q h) + b`。固定した static な行との内積 | `Q`(`H` から `D` へ、bias あり)、`b` |

`Q` は `lm_head.proj`、`b` は `lm_head.bias`(トークンごとに 1 つ)です。logits の大きさも `Q` が決めるので、温度のパラメータは別に持ちません。行は保存されているまま、長さもそのまま使います。

`hidden_size: 256`、1 層、29,528 x 256 の表での、学習するパラメータ数と全体のパラメータ数です(組み立てたモデルで数えた値。全体には固定の表 7,559,168 個を含みます)。

| `input_embedding` | `output_embedding` | 学習する | 全体 |
|---|---|---|---|
| `learned` | `learned` | 16,069,464 | 23,628,632 |
| `static` | `learned` | 8,576,088 | 16,135,256 |
| `static_init` | `learned` | 16,135,256 | 23,694,424 |
| `learned` | `static` | 8,576,088 | 16,135,256 |
| `static` | `static` | 1,082,712 | 8,641,880 |
| `static_init` | `static` | 8,641,880 | 16,201,048 |

`static_init` のモデルは、固定の表と学習する写しの 2 つを保存します。

## 二段の言語モデル

`SpanLM` は予備実験の実験 A(`sd.py --mode span` と `--mode planner`)です。窓を `K = span_length` トークン(同梱の設定では 8)ずつの区間に切ります。計画器が区間ごとのベクトルをそれより前の区間から予測し、実現器がそのベクトルを受け取って区間のトークンを出します。

| 名前 | 形 | 意味 |
|---|---|---|
| 内容ベクトル `c_s` | `(B, S, D)` | `sum_k E[x_{s,k}]`。区間の static な行の和 |
| 順序ベクトル `o_s` | `(B, S, D)` | `sum_k gamma^k E[x_{s,k}] / norm(E[x_{s,k}])`。順序も運ぶ |
| 区間ベクトル `z_s` | `(B, S, D)` または `(B, S, 2D)` | `c_s`(`target: content`)または `[c_s; o_s]`(`target: content_order`) |

計画器(`SpanPlanner`)は区間ごとに要約(内容ベクトル、順序ベクトル、重みを逆にした順序ベクトル、トークンの小さな学習する埋め込みの和と末尾 4 トークンの分)を作り、学習する BOS ベクトルの後ろに 1 区間ずらして並べ、区間の上で `TransformerBackbone` を回し、`plan_head` で区間ベクトルの予測にします。区間 `s` が見るのは区間 `0 .. s-1` だけです。

実現器は `StaticLMForCausalLM` と同じく窓全体の上の因果 Transformer で、各位置の入力に、その位置の区間の区間ベクトルをデコーダと同じ方法で射影して足します。`content_conditioning` はデコーダの `raw` か `residual` のモジュールを区間の中で使うもので、順序の部分には別の射影があり(`residual` では位置ごとに学習する `exp(log_scale[k])` を掛ける。初期値は `gamma^-k`)、`offset_embedding` が区間の中の位置を表します。

`plan` は、実現器がどの区間ベクトルを受け取り、計画器がどう学習するかを決めます。

| `plan` | 実現器が読むもの | loss |
|---|---|---|
| `joint` | 予測 | CE + `plan_loss_weight` x 回帰。どちらも計画器に届く |
| `detach` | 予測(勾配を止める) | 同じ。ただし計画器に届くのは回帰だけ |
| `free` | 予測(自由な潜在) | CE |
| `oracle` | 正解の区間ベクトル(計画器なし)。学習中は `plan_noise` を足す | CE |
| `flow` | 正解の区間ベクトル。学習中は `plan_noise` を足す | CE + `plan_loss_weight` x flow のヘッドの flow matching の loss |

回帰の loss は、ベクトルの半分ずつで二乗誤差を足し、区間で平均したものです。`planner_only: true` は実現器を持たず、計画器を回帰だけで学習します(`sd.py --mode planner`)。`plan: flow`(実験 B。試作の `flow.py`)では、`FlowHead` が区間ベクトルを予測する代わりにサンプルできるよう学習します。ベクトルは `flow.code_mean` と `flow.code_std` で標準化します。この 2 つは学習の前に `fit_to_data` が学習データの窓 256 個から決め、重みと一緒に保存します。ガウスノイズから標準化したベクトルへの道 `z_t = (1 - t) noise + t z` を考え、残差つきの MLP(幅 1,024 のブロック 4 つ)が `z_t`、計画器の文脈、`t` の正弦波の特徴から速度 `z - noise` を予測します。`generate(prompt, num_spans, flow_steps)` は次の区間ベクトルを Euler 法でサンプルし、区間を greedy に復号します。`decode_spans` は与えたベクトルを復号します。`flow_unconditional: true` はヘッドに文脈を与えません(計画器なし)。その loss の基準です。

`plan: oracle` と `flow` では、各位置が自分の区間の区間ベクトル(区間の後ろのトークンを含む)を見ます。これは正解を与える実験の意図どおりで、因果性を保つのは予測した計画の場合だけです。`flow` での生成が読むのは、サンプルしたベクトルとそれより前のトークンだけです。

## registry

どの選択も dict から名前で引くので、ほかのコードはこの名前で分岐しません。

- `staticlm.experimental.rescan.conditioning.CONDITIONINGS: dict[Conditioning, type[nn.Module]]`
- `staticlm.models.backbones.BACKBONES: dict[Backbone, factory]`
- `staticlm.models.input_embeddings.INPUT_EMBEDDINGS: dict[InputEmbedding, factory]`

`Conditioning`、`Backbone`、`InputEmbedding` は `StrEnum` です。config はその文字列を持ち、知らない名前は config を作った時点で拒否します。学習の設定では `model.architecture` でモデル(`rescan`、`static_lm`、`span_lm`)を選び、モデルごとに項目が決まっています。追加の手順は [extending.md](extending.md) にあります。

## Hugging Face との関係

- `ReScanConfig`(`model_type = "rescan"`)、`StaticLMConfig`(`"static_lm"`)、`SpanLMConfig`(`"span_lm"`)は `PretrainedConfig` です。
- `StaticLMModel`、`StaticLMForCausalLM`、`ReScanDecoder`、`SpanLM` は `PreTrainedModel` で、共通の基底 `StaticLMPreTrainedModel` が固定した static 埋め込みの表と重みの初期化を受け持ちます。`save_pretrained` は `config.json` と `model.safetensors`(表も含む)を書き、`from_pretrained` で同じ logits に戻り、表は固定されたままです。transformers の読み込みは読んだパラメータをすべて学習するものとして作り直すので、`StaticLMPreTrainedModel.from_pretrained` が表の `requires_grad=False` を設定し直します。表を buffer ではなくパラメータにしているのは、DeepSpeed AutoTP の統合した保存(0.20.x)がパラメータしか集めないからです。
- `import staticlm` で、どの設定も `AutoConfig` に、どのモデルも `AutoModel` に登録されるので、import のあとは `AutoModel.from_pretrained(path)` で正しいクラスとして読めます。`StaticLMForCausalLM` は `AutoModelForCausalLM` にも登録されます。`static_lm` に対して `AutoModel` が返すのは `StaticLMForCausalLM` で、出力層のない `StaticLMModel` ではありません。`staticlm-eval` がどのモデルも `AutoModel` で読み、logits を使うためです。
- 設定の項目のうち transformers に名前があるものは、その名前を使います。`vocab_size`、`hidden_size`、`num_hidden_layers`、`num_attention_heads`、`max_position_embeddings` と、static 埋め込みの表の幅を表す `embedding_size` です(`hidden_size` と違う埋め込みの幅に ALBERT が使う名前)。
- 重みの初期化は PyTorch の既定(`reset_parameters`)です。transformers の既定(正規分布、標準偏差 0.02)は使いません。基準にした実験は PyTorch の既定で学習しており、transformers の既定にするとどの埋め込みも初期値が 50 分の 1 になります。

## パッケージの構成

```
src/staticlm/
  models/       backbones.py、input_embeddings.py、output_embeddings.py、static_table.py(共通の部品)
    static_lm/  configuration_static_lm.py、modeling_static_lm.py(StaticLMPreTrainedModel、StaticLMModel、
                StaticLMForCausalLM)
  experimental/ 研究用のモデル。`import staticlm` で登録されるが、`staticlm` からは export しない
    rescan/     configuration_rescan.py、modeling_rescan.py、conditioning.py
    span_lm/    configuration_span_lm.py、modeling_span_lm.py
  data/         prepare.py(トークン化して table.npy と .bin を書く)、window_dataset.py
  train/        arguments.py、schedulers.py、trainer.py、records.py、tracking.py、run.py
  eval/         metrics.py、run.py
  common/utils/ 設定の読み込みとコマンドラインからの上書き
```
