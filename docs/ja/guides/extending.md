# 拡張

StaticLMs で拡張できる箇所はすべて辞書型の registry(`INPUT_EMBEDDINGS`、`OUTPUT_EMBEDDINGS`、`GENERATION_BACKENDS`)になっています。クラスや関数を 1 つ書いて dict に 1 行登録するだけで設定ファイルから名前で指定でき、ほかのファイルに条件分岐を増やす必要はありません。

## 言語モデルで別の Transformer を使う

`StaticLMModel` は `text_config` に書かれた設定どおりに Transformer を構築するため、別の transformers モデルへ切り替える際に StaticLMs 側のコード変更は不要です。`text_config` には `model_type` と、既定値が 0 でないすべての dropout 率を記述します。モデル本体は `inputs_embeds` を受け取れる必要があり、キャッシュを使う `generate` には `cache` と `use_cache` も必要です。`add_pooling_layer` 引数を受け取るクラスの Transformer は pooler なしで初期化されます。`transformers` に同梱されていない自作モデルを使う場合は、設定を読む前に `AutoConfig.register` と `AutoModel.register` で登録してください。

attention が因果マスクを持つかどうかはモデルの種類で決まります。`is_decoder: true` を付けない `bert` のような双方向モデルの用途は `StaticLMForMaskedLM` です。双方向モデルを `StaticLMForCausalLM` に入れると、各位置から予測対象のトークン自体を参照できるため、言語モデルにならないまま loss が 0 近くまで下がります。attention モジュールが `is_causal = False` を持つ場合は警告が出ます。

設定に `max_position_embeddings` がないモデル(Bloom、Mamba、xLSTM、MPT)には系列長の上限がなく、`forward` でも長さを検査しません。そのため `staticlms train` と `staticlms eval` では `block_size` を明示する必要があり、上限チェックは行われません。極小設定の CPU 動作検証では `bloom`、`mamba`、`xlstm`、`mpt` で `staticlms train`(数ステップ)と `staticlms eval` が動作し、`bloom`、`mamba`、`mpt` では `generate` も動作します。`xlstm` は状態を独自のキャッシュ構造に保持しており、`generate` はそのキャッシュを生成しないため `ValueError` になります。また `xlstm` では `mode: train`、`return_last_states: true`、および `block_size` を割り切る `chunk_size` が必要で、学習と評価では `use_cache` を無効にします(`staticlms train` と `staticlms eval` は自動でそう設定します)。

## 言語モデルに入力の埋め込みを足す

トークン ID から Transformer の入力 `inputs_embeds` を作る計算を自作するときは、入力の埋め込みを追加します。

1. `__init__(self, vocab_size, embedding_size, hidden_size)` と `forward(self, input_ids, static_table) -> (B, T, H)` を持つ `nn.Module` を実装します。`forward` の返り値が Transformer の `inputs_embeds` になります。`static_table` には、表を参照する方式では `(V, D)` の static 埋め込みの表が渡り、それ以外の方式では `None` が渡ります。
2. static 埋め込みの表の扱い(`TableUse`、詳細は [architecture.md](../conceptual/architecture.md#registry) を参照)を添えて、`INPUT_EMBEDDINGS` に名前を登録します。

   ```python
   from staticlms import INPUT_EMBEDDINGS, InputSpec, TableUse

   INPUT_EMBEDDINGS['mine'] = InputSpec(TableUse.READ, MyInput)
   ```

   `TableUse.READ` ではモデルが static 埋め込みの表を保持・保存して `forward` に渡します。`TableUse.INIT` ではモジュール側が学習対象のパラメータ `rows_table`(形状 `(V, D)`)を持ち、モデル構築時に static 埋め込みの表で初期化した後は固定の表を保持しません。`TableUse.NONE` では入力用の表を持ちません。登録すると設定ファイルで `input_embedding='mine'` を指定できるようになります。StaticLMs 本体に組み込む場合は `src/staticlms/models/static_lm/modeling_static_lm.py` の `INPUT_EMBEDDINGS` に追加してください。モデルのテストは registry 全体をパラメータ化して走査するため、自動的にテスト対象に入ります。

保存したモデルを別プロセスで読み込む際にも同じ登録が必要です。`to_static_model` は各トークンを単独で入力したときのモジュール出力を、そのトークンのベクトル行として書き出します([training.md](training.md#トークンの行を-model2vec-に書き出す) を参照)。

## 言語モデルに出力層を足す

隠れ状態 `(B, T, H)` から語彙全体のスコア `(B, T, V)` を求める計算を自作するときは、出力層を追加します。

1. `__init__(self, vocab_size, embedding_size, hidden_size, small_size)` と `forward(self, hidden, static_table) -> (B, T, V)` を持つ `nn.Module` を実装します。`TableUse.READ` の場合、`static_table` には出力用の別表が設定されていればその表、なければ入力の表が渡り、`embedding_size` はその列幅になります。それ以外の `TableUse` では `None` です。任意の `cost() -> OutputCost` メソッドを実装すると `output_cost()` がその値を返し、未実装なら `NotImplementedError` になります(`staticlms train` は学習開始前にその計算量または未実装である旨をログに出します)。`ProjectedOutput` の学習可能な表のように transformers の `_init_weights` が扱わないパラメータは、`StaticLMHeadModel._init_weights` で初期化します。射影を使う出力層の派生形は `ProjectedOutput` に対する `functools.partial` で定義できます。
2. 出力の表の扱いと `output_small_size` の有無を指定して、`OUTPUT_EMBEDDINGS` に名前を登録します。

   ```python
   from staticlms import OUTPUT_EMBEDDINGS, OutputSpec, TableUse

   OUTPUT_EMBEDDINGS['scaled'] = OutputSpec(TableUse.READ, small=False, build=ScaledOutput)
   ```

   これで設定の `output_embedding='scaled'` が有効になり、`output_small_size`、`output_static_unit`(`READ` のみ)、出力用の別表(`READ` または `INIT`)を受け付けるかが登録内容から決まります。head を持つモデルでも、入力と同じ規則で表を保持・保存して `forward` に渡します。StaticLMs 本体に組み込む方式は `src/staticlms/models/static_lm/modeling_static_lm.py` の `OUTPUT_EMBEDDINGS` に追加します。

## 言語モデルに head を足す

`StaticLMModel` は出力層を持たない本体モデルで、static 埋め込みの表、入力の埋め込み、Transformer で構成されます。別タスク用のモデルを作るには、`StaticLMForCausalLM` や `StaticLMForMaskedLM` と同じく `StaticLMModel` を組み合わせます。

1. `src/staticlms/models/static_lm/modeling_static_lm.py` に `StaticLMPreTrainedModel` のサブクラスを作り、transformers の慣例どおりタスク名に合わせて `StaticLMFor...` と名付けます。
2. `__init__` で `self.model = StaticLMModel(config, static_table)` とタスク用の head を構築し、最後に `self.post_init()` を呼びます。属性名は `base_model_prefix` と一致するよう `model` のままにしてください。別の head で学習した checkpoint から `from_pretrained` で本体を読み込めるのはこの名前によるものです。
3. `forward` で `self.model(input_ids, attention_mask=attention_mask, **kwargs).last_hidden_state`(形状 `(B, T, H)`)を取得し、transformers の `self.loss_function` で loss を計算します。tokenizer の `token_type_ids` などを `StaticLMModel` に渡すため、`**kwargs` はそのまま転送してください。入力が static 埋め込みの表を読む場合、表は `self.model.static_table` にあります。`StaticLMHeadModel` を継承した head では `self.model` の作成後かつ `post_init` の前に `_add_lm_head(config, static_table, output_static_table, hidden_size)` を呼ぶと、`lm_head`、`output_table`、出力用の別表が設定されます。loss が Trainer の `num_items_in_batch` を使わない限り、`accepts_loss_kwargs = False` のままにします。
4. `src/staticlms/__init__.py` で対応する `AutoModelFor...` にクラスを登録します。

masked language model のように後続のトークンも参照するタスクには、`bert` などの双方向の `text_config` が必要です。

## 生成の backend を足す

別の推論ランタイムで `StaticLMGenerator` を動かすには、registry `GENERATION_BACKENDS` に生成の backend を登録します([generation.md](generation.md) を参照)。次の 3 つのメソッドを持つクラスを実装してください。

- `from_pretrained(model_name_or_path, *, revision=None, token=None, **model_kwargs)`: ローカルのディレクトリまたは Hub のリポジトリからモデルを読み込む classmethod です。`model_kwargs` には `StaticLMGenerator.from_pretrained` に渡されたキーワード引数が入るため、受け取るオプション名を明示的な引数として定義し、綴り間違いで `TypeError` が出るようにします。
- `logits(input_ids, position_ids) -> (B, V)`: int64 配列 `input_ids` `(B, T)` とその位置 `position_ids` `(B, T)` を受け取り、末尾位置の次トークンに対する float32 スコア `(B, V)` を返します。backend 内部で過去トークンの key と value(または状態)を保持し、最初の呼び出しでは prompt 全体、以降の呼び出しでは各行 1 トークンずつを受け取ります。
- `reset()`: 新しい batch を処理する前に、保持しているキャッシュを消去します。

実装したクラスに名前を付けて登録します。

```python
from staticlms import GENERATION_BACKENDS

GENERATION_BACKENDS['openvino'] = OpenVINOBackend
```

これで `StaticLMGenerator.from_pretrained(path, backend='openvino')` から読み込めるようになり、標準の backend と同じくスコアからトークンを選択します。`import staticlms` の実行時に外部ランタイムを読み込まないよう、backend 固有のパッケージは `from_pretrained` の内部で import してください。

## 研究用のモデル

条件づけ・backbone・学習率の scheduler は、リポジトリの `research/` ディレクトリにある研究用モデル側の拡張箇所です([research/README_JA.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README_JA.md#拡張) を参照)。
