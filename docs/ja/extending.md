# 拡張

拡張する場所はどれも registry になっています。クラスか関数を 1 つ書いて dict に 1 行足せば、その名前を設定で使えるようになり、ほかのファイルに分岐を足す必要はありません。

## 条件づけを足す

1. `src/staticlm/model/conditioning.py` の `Conditioning` に名前を足す(例: `GATED = 'gated'`)。
2. `__init__(self, static_dim, hidden_size)` と `forward(self, sentence_embedding, target_rows) -> (B, T, H)` を持つ `nn.Module` を書く。位置 `t` で使ってよいのは `target_rows[:, :t]` だけ。
3. `CONDITIONINGS` に登録する。
4. テストを足す。`test_logits_do_not_depend_on_later_tokens` は `Conditioning` で parametrize しているので、新しい名前も自動で対象になる。これに加えて、そのモジュールが出すべきベクトルを確かめるテストを書く。

enum に名前があれば、`ReScanConfig` と `ReScanArguments` はその名前を受け付けます。

## backbone を足す

1. `src/staticlm/model/backbones.py` の `Backbone` に名前を足す。
2. コンストラクタが `(hidden_size, num_layers, num_heads, max_positions)` を受け取り、`forward` が `(B, T, H)` を因果的に `(B, T, H)` へ写す `nn.Module` を書く。
3. `BACKBONES` に登録する。1 つのクラスで複数の名前をまかなうときは、`RecurrentBackbone` が `gru` と `lstm` でしているように `functools.partial` を使う。
4. `nn.Linear`、`nn.Embedding`、`nn.LayerNorm`、`nn.GRU`、`nn.LSTM` 以外のモジュールを使う場合は、`from_pretrained` が足りない重みを初期化できるよう `StaticTableModel._init_weights`(`src/staticlm/model/base.py`)を広げる。
5. `activation_checkpointing` に対応させるには、`TransformerLayer` と同じく、繰り返す各層を `transformers.modeling_layers.GradientCheckpointingLayer` の派生にし、hidden states を位置引数で渡す。そのような層を持たない backbone では `activation_checkpointing` がエラーになる。

## 言語モデルの入力の埋め込みを足す

1. `src/staticlm/model/input_embeddings.py` の `InputEmbedding` に名前を足す。
2. `__init__(self, vocab_size, static_dim, hidden_size)` と `forward(self, input_ids, static_table) -> (B, T, H)` を持つ `nn.Module` を書く。`input_ids` は各位置で読むトークンで、位置 0 には BOS の id `vocab_size` が入るので、その id も扱えるようにする。
3. `INPUT_EMBEDDINGS` に登録する。モデルのテストは `InputEmbedding` で parametrize しているので、新しい名前も自動で対象になる。

## 学習率の scheduler を足す

transformers にある scheduler は `lr_scheduler_type` でそのまま選べます。新しいものを足すとき:

1. `src/staticlm/train/schedulers.py` に `get_<name>_schedule(optimizer, num_warmup_steps, num_training_steps) -> LambdaLR` を書く。
2. `CUSTOM_SCHEDULERS` に登録する。
3. `custom_lr_scheduler: <name>` で選ぶ。独自の scheduler は `lr_scheduler_kwargs` を受け取らないので、設定を変えたものは別の名前で登録する。

## 入れていないもの

予備実験では、このパッケージより多くの構成を試しました。次のものは意図して入れていません。必要になったら上の registry から足してください。

- デコーダで順序つきの和を 2 本目の目標にする構成(`sd.py` の `target co`): もう 1 本のベクトルを受け取る条件づけとして足せる。`SpanLM` には入っている(`target: content_order`)。`plan: oracle` で `max_positions` を `span_length` と同じにすると、試作の `--target co` の文ベクトルの実験になる。
- seq2seq のデコーダや、平均・L2 正規化など別の形式の文ベクトル: 条件づけ、または `z` の作り方を変える前処理として足せる。
- 学習中にデコーダの文ベクトルへノイズを加えること: `forward` はすでに `noise_std` を受け取るので、学習の設定からそれを渡せばよい。`SpanLM` では正解の区間ベクトルに対して使える(`plan_noise`)。
