# 拡張

拡張する場所はどれも registry になっています。クラスか関数を 1 つ書いて dict に 1 行足せば、その名前を設定で使えるようになり、ほかのファイルに分岐を足す必要はありません。

## 条件づけを足す

1. `src/staticlm/experimental/rescan/conditioning.py` の `Conditioning` に名前を足す(例: `GATED = 'gated'`)。
2. `__init__(self, embedding_size, hidden_size)` と `forward(self, sentence_embedding, target_rows) -> (B, T, H)` を持つ `nn.Module` を書く。位置 `t` で使ってよいのは `target_rows[:, :t]` だけ。
3. `CONDITIONINGS` に登録する。
4. テストを足す。`test_logits_do_not_depend_on_later_tokens` は `Conditioning` で parametrize しているので、新しい名前も自動で対象になる。これに加えて、そのモジュールが出すべきベクトルを確かめるテストを書く。

enum に名前があれば、`ReScanConfig` と `ReScanArguments` はその名前を受け付けます。

## backbone を足す

1. `src/staticlm/models/backbones.py` の `Backbone` に名前を足す。
2. コンストラクタが `(hidden_size, num_hidden_layers, num_attention_heads, max_position_embeddings)` を受け取り、`forward` が `(B, T, H)` を因果的に `(B, T, H)` へ写す `nn.Module` を書く。
3. `BACKBONES` に登録する。1 つのクラスで複数の名前をまかなうときは、`RecurrentBackbone` が `gru` と `lstm` でしているように `functools.partial` を使う。
4. `nn.Linear`、`nn.Embedding`、`nn.LayerNorm`、`nn.GRU`、`nn.LSTM` 以外のモジュールを使う場合は、`from_pretrained` が足りない重みを初期化できるよう `StaticLMPreTrainedModel._init_weights`(`src/staticlm/models/static_lm/modeling_static_lm.py`)を広げる。
5. `activation_checkpointing` に対応させるには、`TransformerLayer` と同じく、繰り返す各層を `transformers.modeling_layers.GradientCheckpointingLayer` の派生にし、hidden states を位置引数で渡す。そのような層を持たない backbone では `activation_checkpointing` がエラーになる。

## 言語モデルの入力の埋め込みを足す

1. `src/staticlm/models/input_embeddings.py` の `InputEmbedding` に名前を足す。
2. `__init__(self, vocab_size, embedding_size, hidden_size)` と `forward(self, input_ids, static_table) -> (B, T, H)` を持つ `nn.Module` を書く。`input_ids` は各位置で読むトークンで、位置 0 には BOS の id `vocab_size` が入るので、その id も扱えるようにする。
3. `INPUT_EMBEDDINGS` に登録する。モデルのテストは `InputEmbedding` で parametrize しているので、新しい名前も自動で対象になる。

## 言語モデルに head を足す

`StaticLMModel` は出力層のないモデルで、static 埋め込みの表、入力の埋め込み、因果的な Transformer を持ちます。別のタスクのモデルは、`StaticLMForCausalLM` と同じ形でこれを使います。

1. `src/staticlm/models/static_lm/modeling_static_lm.py` に、`StaticLMPreTrainedModel` の派生クラスを書く。名前は transformers と同じくタスクから付ける(`StaticLMFor...`)。
2. `__init__` で `self.static_lm = StaticLMModel(config, static_table)` と head を作り、最後に `self.post_init()` を呼ぶ。属性名は `static_lm` のままにする。これが `base_model_prefix` で、`from_pretrained` が別の head のチェックポイントから本体を読めるようになる。
3. `forward` では `self.static_lm(input_ids).last_hidden_state` `(B, T, H)` を使う。static 埋め込みの表は `self.static_lm.static_table` にある。
4. `src/staticlm/__init__.py` で、対応する `AutoModelFor...` に登録する。

`TransformerBackbone` の attention は因果的です。masked language model のように後ろのトークンも見るモデルには、そのマスクのない backbone も必要です。

## 学習率の scheduler を足す

transformers にある scheduler は `lr_scheduler_type` でそのまま選べます。新しいものを足すとき:

1. `src/staticlm/train/schedulers.py` に `get_<name>_schedule(optimizer, num_warmup_steps, num_training_steps) -> LambdaLR` を書く。
2. `CUSTOM_SCHEDULERS` に登録する。
3. `custom_lr_scheduler: <name>` で選ぶ。独自の scheduler は `lr_scheduler_kwargs` を受け取らないので、設定を変えたものは別の名前で登録する。

## 入れていないもの

予備実験では、このパッケージより多くの構成を試しました。次のものは意図して入れていません。必要になったら上の registry から足してください。

- デコーダで順序つきの和を 2 本目の目標にする構成(`sd.py` の `target co`): もう 1 本のベクトルを受け取る条件づけとして足せる。`SpanLM` には入っている(`target: content_order`)。`plan: oracle` で `max_position_embeddings` を `span_length` と同じにすると、試作の `--target co` の文ベクトルの実験になる。
- seq2seq のデコーダや、平均・L2 正規化など別の形式の文ベクトル: 条件づけ、または `z` の作り方を変える前処理として足せる。
- 学習中にデコーダの文ベクトルへノイズを加えること: `forward` はすでに `noise_std` を受け取るので、学習の設定からそれを渡せばよい。`SpanLM` では正解の区間ベクトルに対して使える(`plan_noise`)。
