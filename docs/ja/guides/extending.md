# 拡張

拡張する場所はどれも registry になっています。クラスか関数を 1 つ書いて dict に 1 行足せば、その名前を設定で使えるようになり、ほかのファイルに分岐を足す必要はありません。

## 言語モデルで別の Transformer を使う

言語モデルの Transformer は `text_config` に書いたものなので、新しいものに staticlm のコードは要りません。その config を、`model_type` と、既定値が 0 でない dropout の率もすべて含めて `text_config` に書きます。モデルは `inputs_embeds` を受け取る必要があり、キャッシュを使う `generate` には `cache` と `use_cache` も必要です。attention が因果かどうかはモデルの種類で決まります。双方向のモデル(たとえば `is_decoder: true` を付けない `bert`)は `StaticLMForMaskedLM` で使います。`StaticLMForCausalLM` で使うと、各位置が採点されるトークンをその位置から見られます。loss はほぼ 0 まで下がって言語モデルにはならず、attention のモジュールが `is_causal = False` を宣言していれば、モデルが警告を出します。クラスが `add_pooling_layer` を受け取る Transformer は pooler なしで作ります。transformers にないモデルは、config を読む前に transformers の方法(`AutoConfig.register` と `AutoModel.register`)で登録します。

`max_position_embeddings` を持たない config の Transformer(Bloom、Mamba、xLSTM、MPT)には位置の上限がなく、forward は長さを検査しません。`staticlm train` と `staticlm eval` では `block_size` の指定が必要で、上限との比較は行われません。小さなモデルを CPU で確認した結果、`staticlm train`(数ステップ)と `staticlm eval` は `bloom`、`mamba`、`xlstm`、`mpt` で動き、`generate` は `bloom` と `mpt` で動きます。`mamba` と `xlstm` は再帰状態を独自のキャッシュに持ち、`generate` はそれを作らないため、`generate` は `ValueError` で拒否します。`xlstm` には、`mode: train`、`return_last_states: true`、`block_size` を割り切る `chunk_size` も必要で、学習と評価では `use_cache` を指定しません(`staticlm train` と `staticlm eval` はそのように呼びます)。

## 言語モデルに入力の埋め込みを足す

1. `__init__(self, vocab_size, embedding_size, hidden_size)` と `forward(self, input_ids, static_table) -> (B, T, H)` を持つ `nn.Module` を書く。出力が Transformer の `inputs_embeds` になる。`static_table` は、方式が表を読むときは `(V, D)` の static 埋め込みの表、それ以外は `None`。
2. static 埋め込みの表の使い方(`TableUse`。[architecture.md](../conceptual/architecture.md#registry) を参照)を添えて、名前で登録する。

   ```python
   from staticlm import INPUT_EMBEDDINGS, InputSpec, TableUse

   INPUT_EMBEDDINGS['mine'] = InputSpec(TableUse.READ, MyInput)
   ```

   `TableUse.READ` なら、モデルは表を持って保存し、`forward` に渡す。`TableUse.INIT` なら、モジュールは学習するパラメータ `rows_table`(形は `(V, D)`)を持ち、モデルを作るときにモデルが表から写す。表は持たない。`TableUse.NONE` なら、モデルは入力のための表を持たない。これでその名前を設定で使えるようになる。staticlm 自体に足す方式は、`src/staticlm/models/static_lm/modeling_static_lm.py` の `INPUT_EMBEDDINGS` の定義に書く。モデルのテストは registry についてパラメータ化してあるので、自動で対象になる。

新しい名前のモデルを保存したものを読むプロセスでも、同じ登録が必要です。`to_static_model` は、トークン 1 つだけを入れたときのモジュールの出力を、そのトークンの行として書き出します([training.md](training.md#トークンの行を-model2vec-に書き出す))。

## 言語モデルに出力層を足す

1. `__init__(self, vocab_size, embedding_size, hidden_size, small_size)` と `forward(self, hidden, static_table) -> (B, T, V)` を持つ `nn.Module` を書く。`TableUse.READ` のとき `static_table` は出力の表で、config が別の表を指定していればそれ、なければ入力の表。`embedding_size` はその幅。それ以外のときは `None`。`cost() -> OutputCost` は任意で、`output_cost()` がこれを返す。ないと `output_cost()` は `NotImplementedError` を出し、`staticlm train` は学習の前に、その値か、`cost()` がないことをログに書く。transformers の `_init_weights` が知らないパラメータ(`ProjectedOutput` の学習する表など)は `StaticLMHeadModel._init_weights` で初期化する。射影する出力層の変形は、多くの場合 `ProjectedOutput` の `functools.partial` で書ける。
2. 出力の表の使い方と、`output_small_size` を取るかどうかを添えて、名前で登録する。

   ```python
   from staticlm import OUTPUT_EMBEDDINGS, OutputSpec, TableUse

   OUTPUT_EMBEDDINGS['scaled'] = OutputSpec(TableUse.READ, small=False, build=ScaledOutput)
   ```

   これで config は `output_embedding='scaled'` を受け付け、`output_small_size`、`output_static_unit`(`READ` だけ)、出力用の別の表(`READ` か `INIT`)を使えるかを登録から決める。head のモデルは、入力と同じように表を持ち、保存し、渡す。staticlm 自体に足す方式は、`src/staticlm/models/static_lm/modeling_static_lm.py` の `OUTPUT_EMBEDDINGS` の定義に書く。

## 言語モデルに head を足す

`StaticLMModel` は出力層のないモデルで、static 埋め込みの表、入力の埋め込み、Transformer を持ちます。別のタスクのモデルは、`StaticLMForCausalLM` や `StaticLMForMaskedLM` と同じ形でこれを使います。

1. `src/staticlm/models/static_lm/modeling_static_lm.py` に、`StaticLMPreTrainedModel` の派生クラスを書く。名前は transformers と同じくタスクから付ける(`StaticLMFor...`)。
2. `__init__` で `self.model = StaticLMModel(config, static_table)` と head を作り、`self.post_init()` を呼ぶ。属性名は `model` のままにする。これが `base_model_prefix` で、別の head の checkpoint から `from_pretrained` で本体を読めるのはこのため。
3. `forward` で `self.model(input_ids, attention_mask=attention_mask, **kwargs).last_hidden_state`(`(B, T, H)`)を読み(`**kwargs` はそのまま渡す。tokenizer の `token_type_ids` は `StaticLMModel` が受け取る)、loss は transformers の `self.loss_function` で計算する。入力が static 埋め込みの表を読むとき、表は `self.model.static_table`。`StaticLMHeadModel` を継いだ head は、`self.model` を作った後、`post_init` の前に呼ぶ `_add_lm_head(config, static_table, output_static_table, hidden_size)` で、`lm_head`、`output_table`、出力用の別の表を得る。loss が Trainer の `num_items_in_batch` を使わないなら、`accepts_loss_kwargs = False` のままにする。
4. `src/staticlm/__init__.py` で、対応する `AutoModelFor...` にクラスを登録する。

masked language model のように後ろのトークンも見るタスクには、`bert` のような双方向の `text_config` が要ります。

## 生成の backend を足す

`StaticLMGenerator` は、registry `GENERATION_BACKENDS` の backend でモデルを動かします([generation.md](generation.md))。backend は次の 3 つのメソッドを持つクラスです。

- `from_pretrained(model_name_or_path, *, revision=None, token=None, **model_kwargs)`: ローカルのディレクトリか Hub のリポジトリから読む classmethod。`model_kwargs` は利用者が `StaticLMGenerator.from_pretrained` に渡したもの。受け取る名前は引数に書き、綴りの誤りが `TypeError` になるようにする。
- `logits(input_ids, position_ids) -> (B, V)`: `input_ids` `(B, T)` の最後のトークンの次のトークンの float32 のスコア。位置は `position_ids` `(B, T)`。どちらも int64。backend はそれまでに見たトークンの key と value を持つ。最初の呼び出しには prompt 全体が、その後は 1 行に 1 トークンずつ渡る。
- `reset()`: 新しい batch の前に、見たトークンを忘れる。

名前を付けて登録します。

```python
from staticlm import GENERATION_BACKENDS

GENERATION_BACKENDS['openvino'] = OpenVINOBackend
```

これで `StaticLMGenerator.from_pretrained(path, backend='openvino')` がその backend を読み、同梱の backend と同じようにスコアからトークンを選びます。backend 自身のパッケージは `from_pretrained` の中で import し、`import staticlm` で読まれないようにします。

## 研究用のモデル

条件づけ、backbone、学習率の scheduler は、リポジトリの `research/` ディレクトリにある研究用のモデルの拡張点です([research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md#拡張) を参照)。
