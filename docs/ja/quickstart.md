# クイックスタート

## コマンドラインから使う

以下のコマンドは clone したリポジトリのルートで実行してください(`examples/config/` は wheel には含まれません)。

```bash
staticlms train examples/config/train/lm_static.yaml                    # WikiText-103 をトークン化して学習し、outputs/lm_static に保存
staticlms eval examples/config/eval/lm.yaml --model_name_or_path outputs/lm_static \
    --output_file outputs/lm_static/eval.json                          # dev の CE を算出
```

transformers の `run_clm.py` と同様、どちらのコマンドも `datasets` でテキストを読み込み(`dataset_name`、または `train_file` と `validation_file`)、static モデルの tokenizer でトークン化して `block_size` トークンごとのブロックに分割します。分割したブロックは `HF_DATASETS_CACHE`(既定は `~/.cache/huggingface/datasets`)にキャッシュされます。詳細は [学習と評価](guides/training.md#データ) を参照してください。あらかじめ `staticlms tokenize` でファイルを 1 トークン 2 バイトのブロックとして保存しておけば、生テキストの代わりに `train_blocks` と `validation_blocks` から直接読み込めます([トークンブロックのディレクトリ](guides/training.md#トークンブロックのディレクトリ))。同梱のほかの設定ファイルも同じ形式で実行できます。

```bash
staticlms train examples/config/train/lm_baseline.yaml                  # 学習可能な入力埋め込み。outputs/lm_baseline に保存
staticlms train examples/config/train/lm_static_tied.yaml               # 入出力の両方で static な表を固定
staticlms train examples/config/train/lm_output_static_2m.yaml          # 出力層で potion-base-2M(幅 64)の行からスコアを計算
staticlms eval examples/config/eval/lm_generation.yaml                  # 生成テキストを 8 層の言語モデルで評価
staticlms eval examples/config/eval/lm.yaml                             # outputs/lm_baseline の dev の CE
staticlms train examples/config/train/lm_baseline_fineweb.yaml          # FineWeb の 1 ファイル(約 706M トークン)で 1 epoch 学習
staticlms train examples/config/train/lm_baseline_fineweb_packed.yaml   # 同じく各文書を切り詰めず packing して学習(trl が必要)
staticlms eval examples/config/eval/lm_fineweb.yaml                     # 評価用 FineWeb ファイルでの dev の CE
```

どちらのコマンドでも、設定ファイルの値はコマンドラインの flag で上書きできます。モデル自体の設定は `--config_overrides`、言語モデル内部の Transformer の設定は `--text_config_overrides`(`n_layer=4` など)で変更します。

```bash
staticlms train examples/config/train/lm_static.yaml --text_config_overrides n_layer=4 --lr_scheduler_type cosine \
    --lr_scheduler_kwargs '{}' --output_dir outputs/l4_cosine
staticlms eval examples/config/eval/lm.yaml --model_name_or_path outputs/l4_cosine \
    --output_file outputs/l4_cosine/eval.json
```

`pip` のみでインストールした場合は、YAML・JSON・TOML のいずれかで設定ファイルを用意してそのパスを渡します(書式は [設定](guides/configuration.md) を参照)。[examples/config/](https://github.com/iamtatsuki05/StaticLMs/tree/main/examples/config/) のテンプレートをコピーして書き換えるのが手軽です。学習なら [examples/config/train/lm_static.yaml](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/config/train/lm_static.yaml) をコピーし、`config_name` をローカルにコピーした `lm_static.json` のパスに変更したうえで、`dataset_name` と `dataset_config_name` を手元の dataset に合わせるか、ファイル入力(`.txt`、`.csv`、`.json`、`.jsonl`、`.parquet`)なら `train_file` と `validation_file` に置き換えてください。`minishlab/potion-base-8M` 以外の model2vec モデルを使う場合は `static_model_name_or_path` も変更します。

```bash
staticlms train path/to/train.yaml
```

`staticlms train --help` と `staticlms eval --help` で全引数をグループごとに確認できます。`staticlms schema train` は学習設定ファイルの JSON Schema を出力するため、エディタでの入力補完や検証に使えます([設定](guides/configuration.md#設定ファイルの-schemastaticlms-schema) を参照)。

設定ファイルを使わず、以下の Python API から直接扱うことも可能です。

## Python から使う

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

import staticlms  # Auto クラスにモデルを登録

tokenizer = AutoTokenizer.from_pretrained('minishlab/potion-base-8M')
model = AutoModelForCausalLM.from_pretrained('outputs/lm_baseline').eval()
# add_special_tokens=False を省くと末尾に文書の終端を表す [SEP] が付く
ids = tokenizer('the cat sat on', add_special_tokens=False, return_tensors='pt').input_ids

out = model(ids, labels=ids)  # out.loss。out.logits[:, t] が ids[:, t + 1] を予測する
# transformers の generate。top_k=0 で上位 50 トークンに限らず softmax 全体からサンプルする
generated = model.generate(ids, max_new_tokens=20, do_sample=True, temperature=0.7, top_k=0)
print(tokenizer.decode(generated[0]))
```

モデルを新規に構築するときは、`from_model2vec` に model2vec のモデル名またはパスを渡します。読み込んだ埋め込み行列が static 埋め込みの表となり、`vocab_size` と `embedding_size` はそのサイズから決まります。残りのキーワード引数は `StaticLMConfig` の設定項目です。`text_config` を省略した場合はトークン埋め込み表を除いた既定の GPT-2(`GPT2Config` の既定値である幅 768・12 層・dropout 0.1)が使われます。別の Transformer を使うには、`inputs_embeds` を受け取れる transformers モデルの `model_type` と、既定値が 0 でないすべての dropout 率を dict で `text_config` に指定してください。なお、`is_decoder: True` を指定しない BERT のような双方向 Transformer は、予測対象のトークン自体を参照してしまうため、因果言語モデルには使えません。

```python
from transformers import AutoTokenizer

from staticlms import StaticLMForCausalLM

name = 'minishlab/potion-base-8M'
model = StaticLMForCausalLM.from_model2vec(name, input_embedding='static')
model.save_pretrained('my_model')  # static 埋め込みの表も重みと一緒に保存される
AutoTokenizer.from_pretrained(name).save_pretrained('my_model')
```

双方向 Transformer を使う場合は `StaticLMForMaskedLM` で masked language model を構築します。学習後の本体はそのまま文埋め込みモデルとして利用できます([学習と評価](guides/training.md#文埋め込みモデルとして使う))。

```python
from staticlms import StaticLMForMaskedLM

bert = {
    'model_type': 'bert',
    'hidden_size': 256,
    'num_hidden_layers': 1,
    'num_attention_heads': 4,
    'intermediate_size': 1024,
    'vocab_size': 1,  # BERT 自体のトークン埋め込み表は staticlms 側で除去される
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
}
model = StaticLMForMaskedLM.from_model2vec(name, input_embedding='static', text_config=bert).eval()
inputs = tokenizer('the cat sat on the [MASK] .', return_tensors='pt')  # token_type_ids も含む
logits = model(**inputs).logits  # (1, T, V)。logits[:, t] が位置 t のトークンのロジットを表す
```

`model.to_static_model(tokenizer)` を呼ぶと、各トークンから Transformer への入力ベクトルが model2vec の `StaticModel` の行として書き出され、model2vec や sentence-transformers から読み込めます([学習と評価](guides/training.md#トークンの行を-model2vec-に書き出す))。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="StaticLMs と周辺ライブラリの関係図です。StaticLMs は静的な表を model2vec から読み込み(load_static_table)、各トークンの行を model2vec モデルの形式で書き出せます(to_static_model)。sentence-transformers は masked LM の学習済み本体(StaticLMModel)を文埋め込みモデルとして読み込み、全体は Transformers(PreTrainedModel、AutoModel、Trainer、GPT-2・BERT の本体)を基盤としています。" src="../_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>
