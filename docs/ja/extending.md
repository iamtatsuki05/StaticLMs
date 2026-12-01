# 拡張

拡張する場所はどれも registry になっています。クラスか関数を 1 つ書いて dict に 1 行足せば、その名前を設定で使えるようになり、ほかのファイルに分岐を足す必要はありません。

## 条件づけを足す

1. `src/staticlm/experimental/rescan/conditioning.py` の `Conditioning` に名前を足す(例: `GATED = 'gated'`)。
2. `__init__(self, embedding_size, hidden_size)` と `forward(self, sentence_embedding, target_rows) -> (B, T, H)` を持つ `nn.Module` を書く。位置 `t` で使ってよいのは `target_rows[:, :t]` だけ。
3. `CONDITIONINGS` に登録する。
4. テストを足す。`test_logits_do_not_depend_on_later_tokens` は `Conditioning` で parametrize しているので、新しい名前も自動で対象になる。これに加えて、そのモジュールが出すべきベクトルを確かめるテストを書く。

enum に名前があれば、`ReScanConfig` はその名前を受け付けます。

## 研究用のモデルに backbone を足す

1. `src/staticlm/experimental/backbones.py` の `Backbone` に名前を足す。
2. `(hidden_size, num_hidden_layers, num_attention_heads, max_position_embeddings)` を受け取り、`forward` で `(B, T, H)` を因果的に `(B, T, H)` へ写す `nn.Module` を書く。
3. `BACKBONES` に足す。1 つのクラスで複数の名前を受け持つときは、`RecurrentBackbone` が `gru` と `lstm` でしているように `functools.partial` を使う。
4. `nn.Linear`、`nn.Embedding`、`nn.LayerNorm`、`nn.GRU`、`nn.LSTM` 以外のモジュールを使う場合は、`from_pretrained` が足りない重みを初期化できるよう `ExperimentalPreTrainedModel._init_weights`(`src/staticlm/experimental/base.py`)を広げる。
5. `activation_checkpointing` に対応させるには、繰り返す層を `transformers.modeling_layers.GradientCheckpointingLayer` にし、`TransformerLayer` と同じく hidden states を位置引数で渡す。そのような層のない backbone は `activation_checkpointing` を拒否する。

## 言語モデルで別の Transformer を使う

言語モデルの Transformer は `text_config` に書いたものなので、新しいものに staticlm のコードは要りません。その config を、`model_type` と、既定値が 0 でない dropout の率もすべて含めて `text_config` に書きます。モデルは `inputs_embeds` を受け取る必要があり、キャッシュを使う `generate` には `cache` と `use_cache` も必要です。attention が因果かどうかはモデルの種類で決まります。双方向のモデル(たとえば `is_decoder: true` を付けない `bert`)は `StaticLMForMaskedLM` で使います。`StaticLMForCausalLM` で使うと、各位置が採点されるトークンをその位置から見られます。loss はほぼ 0 まで下がって言語モデルにはならず、attention のモジュールが `is_causal = False` を宣言していれば、モデルが警告を出します。クラスが `add_pooling_layer` を受け取る Transformer は pooler なしで作ります。transformers にないモデルは、config を読む前に transformers の方法(`AutoConfig.register` と `AutoModel.register`)で登録します。

## 言語モデルに入力の埋め込みを足す

1. `src/staticlm/models/input_embeddings.py` の `InputEmbedding` に名前を足す。
2. `__init__(self, vocab_size, embedding_size, hidden_size)` と `forward(self, input_ids, static_table) -> (B, T, H)` を持つ `nn.Module` を書く。出力が Transformer の `inputs_embeds` になる。
3. `INPUT_EMBEDDINGS` に足す。モデルのテストは `InputEmbedding` についてパラメータ化してあるので、自動で対象になる。

新しい名前のモデルを保存したものを読むプロセスでも、同じ登録が必要です。`to_static_model` は、トークン 1 つだけを入れたときのモジュールの出力を、そのトークンの行として書き出します([training.md](training.md#トークンの行を-model2vec-に書き出す))。

## 言語モデルに出力層を足す

1. `src/staticlm/models/output_embeddings.py` の `OutputEmbedding` に名前を足す。static な行を読むなら `TABLE_OUTPUTS` に(出力用の別の表を使えるようになる)、`output_small_size` を使うなら `SMALL_OUTPUTS` にも足す。
2. `__init__(self, vocab_size, embedding_size, hidden_size, small_size)`、`forward(self, hidden, static_table) -> (B, T, V)`、`cost() -> OutputCost` を持つ `nn.Module` を書く。`static_table` は出力の表で、config が別の表を指定していればそれ、なければ入力の表。`embedding_size` はその幅。transformers の `_init_weights` が知らないパラメータ(`ProjectedOutput` の学習する表や行の写しなど)は `StaticLMHeadModel._init_weights` で初期化する。出力の表は `self.output_table` で読める。射影する出力層の変形は、多くの場合 `ProjectedOutput` の `functools.partial` で書ける。
3. `OUTPUT_EMBEDDINGS` に足す。足すまでテスト `test_registries_cover_every_name` が失敗する。

## 言語モデルに head を足す

`StaticLMModel` は出力層のないモデルで、static 埋め込みの表、入力の埋め込み、Transformer を持ちます。別のタスクのモデルは、`StaticLMForCausalLM` や `StaticLMForMaskedLM` と同じ形でこれを使います。

1. `src/staticlm/models/static_lm/modeling_static_lm.py` に、`StaticLMPreTrainedModel` の派生クラスを書く。名前は transformers と同じくタスクから付ける(`StaticLMFor...`)。
2. `__init__` で `self.model = StaticLMModel(config, static_table)` と head を作り、`self.post_init()` を呼ぶ。属性名は `model` のままにする。これが `base_model_prefix` で、別の head の checkpoint から `from_pretrained` で本体を読めるのはこのため。
3. `forward` で `self.model(input_ids, attention_mask=attention_mask, **kwargs).last_hidden_state`(`(B, T, H)`)を読み(`**kwargs` はそのまま渡す。tokenizer の `token_type_ids` は `StaticLMModel` が受け取る)、loss は transformers の `self.loss_function` で計算する。static 埋め込みの表は `self.model.static_table`。`StaticLMHeadModel` を継いだ head は、`post_init` の前に呼ぶ `_add_lm_head(config, output_static_table, hidden_size)` で、`lm_head`、`output_table`、出力用の別の表を得る。loss が Trainer の `num_items_in_batch` を使わないなら、`accepts_loss_kwargs = False` のままにする。
4. `src/staticlm/__init__.py` で、対応する `AutoModelFor...` にクラスを登録する。

masked language model のように後ろのトークンも見るタスクには、`bert` のような双方向の `text_config` が要ります。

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
