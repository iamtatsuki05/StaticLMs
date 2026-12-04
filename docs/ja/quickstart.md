# クイックスタート

## コマンドラインから使う

clone したリポジトリのルートで実行してください。`examples/config/` は wheel に含まれません。

```bash
staticlm train examples/config/train/lm_static.yaml                    # WikiText-103 をトークン化して学習。outputs/lm_static に保存する
staticlm eval examples/config/eval/lm.yaml --model_name_or_path outputs/lm_static \
    --output_file outputs/lm_static/eval.json                          # dev の CE
```

transformers の `run_clm.py` と同じく、どちらのコマンドも `datasets` でテキストを読み(`dataset_name`、または `train_file` と `validation_file`)、static なモデルの tokenizer でトークン化して、`block_size` トークンずつのブロックに切ります。トークン化したブロックは `HF_DATASETS_CACHE`(既定は `~/.cache/huggingface/datasets`)にキャッシュします。[学習と評価](guides/training.md#データ) を参照してください。`staticlm tokenize` はファイルのブロックを 1 トークンあたり 2 バイトで一度だけ保存し、`train_blocks` と `validation_blocks` はそれをテキストの代わりに読みます([トークンブロックのディレクトリ](guides/training.md#トークンブロックのディレクトリ))。ほかの設定も同じデータを読みます。

```bash
staticlm train examples/config/train/lm_baseline.yaml                  # 学習する入力の埋め込み。outputs/lm_baseline に保存する
staticlm train examples/config/train/lm_static_tied.yaml               # 入力と出力の両方で static な表を固定する
staticlm train examples/config/train/lm_output_static_2m.yaml          # 出力は potion-base-2M の幅 64 の行と照合する
staticlm eval examples/config/eval/lm_generation.yaml                  # 生成した文を 8 層の言語モデルで採点する
staticlm eval examples/config/eval/lm.yaml                             # outputs/lm_baseline の dev の CE
staticlm train examples/config/train/lm_baseline_fineweb.yaml          # FineWeb のファイル 1 つ(約 706M トークン)で 1 epoch 学習する
staticlm train examples/config/train/lm_baseline_fineweb_packed.yaml   # 同じ学習を、文書を丸ごと詰めて行う(trl が必要)
staticlm eval examples/config/eval/lm_fineweb.yaml                     # 学習に使っていない FineWeb のファイルでの dev の CE
```

どちらのコマンドも、ファイルの値はコマンドラインの flag で上書きできます。モデルの config の項目は `--config_overrides` で、言語モデルの Transformer の項目は `--text_config_overrides`(たとえば `n_layer=4`)で変えます。

```bash
staticlm train examples/config/train/lm_static.yaml --text_config_overrides n_layer=4 --lr_scheduler_type cosine \
    --lr_scheduler_kwargs '{}' --output_dir outputs/l4_cosine
staticlm eval examples/config/eval/lm.yaml --model_name_or_path outputs/l4_cosine \
    --output_file outputs/l4_cosine/eval.json
```

`pip` だけで入れた場合は、設定ファイル(YAML、JSON、TOML。[設定](guides/configuration.md) を参照)を自分で用意してそのパスを渡します。`staticlm train` と `staticlm eval` はどちらも設定ファイルを 1 つ受け取るので、[examples/config/](https://github.com/iamtatsuki05/staticlm/tree/main/examples/config/) のファイルを写して使ってください。学習なら [examples/config/train/lm_static.yaml](https://github.com/iamtatsuki05/staticlm/blob/main/examples/config/train/lm_static.yaml) を写し、`dataset_name` と `dataset_config_name` を手元の dataset に書き換えるか、テキストのファイル(`.txt`、`.csv`、`.json`、`.parquet`)なら代わりに `train_file`(と `validation_file`)を書きます。`config_name: examples/config/model/lm_static.json` は、そのファイルを写したものに置き換えます。表を `minishlab/potion-base-8M` 以外の model2vec のモデルから取るときは `static_model_name_or_path` も変えます。

```bash
staticlm train path/to/train.yaml
```

`staticlm train --help` と `staticlm eval --help` は全引数を群ごとに表示します。`staticlm schema train` は学習の設定ファイルの JSON Schema を出力し、エディタはこれで設定ファイルを補完・検査できます([設定](guides/configuration.md#設定ファイルの-schemastaticlm-schema) を参照)。

設定ファイルを使わずに、下の Python API から使うこともできます。

## Python から使う

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

import staticlm  # Auto のクラスに登録される

tokenizer = AutoTokenizer.from_pretrained('minishlab/potion-base-8M')
model = AutoModelForCausalLM.from_pretrained('outputs/lm_baseline').eval()
# add_special_tokens=False にしないと、プロンプトの末尾に新しい文書の始まりを表す [SEP] が付く
ids = tokenizer('the cat sat on', add_special_tokens=False, return_tensors='pt').input_ids

out = model(ids, labels=ids)  # out.loss。out.logits[:, t] が ids[:, t + 1] を予測する
# transformers の generate。top_k=0 で、確率の高い 50 トークンだけでなく softmax 全体からサンプルする
generated = model.generate(ids, max_new_tokens=20, do_sample=True, temperature=0.7, top_k=0)
print(tokenizer.decode(generated[0]))
```

モデルを新しく作る場合は、`from_model2vec` で model2vec のモデルから始めます。その埋め込み行列が static 埋め込みの表になり、`vocab_size` と `embedding_size` を決めます。ほかのキーワードは `StaticLMConfig` の項目です。`text_config` を渡さなければ、Transformer は `GPT2Config` の既定値どおりの GPT-2(幅 768 の 12 層、dropout 0.1)で、トークンの表だけを除きます。`text_config` には `inputs_embeds` を受け取る transformers のモデルならどれでも書けます。dict には `model_type` と、既定値が 0 でない dropout の率をすべて書きます。`is_decoder: True` を付けない BERT のような双方向の Transformer は、採点されるトークンを見てしまうので因果言語モデルになりません。

```python
from transformers import AutoTokenizer

from staticlm import StaticLMForCausalLM

name = 'minishlab/potion-base-8M'
model = StaticLMForCausalLM.from_model2vec(name, input_embedding='static')
model.save_pretrained('my_model')  # static 埋め込みの表も重みと一緒に保存される
AutoTokenizer.from_pretrained(name).save_pretrained('my_model')
```

双方向の Transformer からは masked language model を作ります。学習した本体は文埋め込みモデルになります([学習と評価](guides/training.md#文埋め込みモデルとして使う))。

```python
from staticlm import StaticLMForMaskedLM

bert = {
    'model_type': 'bert',
    'hidden_size': 256,
    'num_hidden_layers': 1,
    'num_attention_heads': 4,
    'intermediate_size': 1024,
    'vocab_size': 1,  # BERT のトークンの表は staticlm が外す
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
}
model = StaticLMForMaskedLM.from_model2vec(name, input_embedding='static', text_config=bert).eval()
inputs = tokenizer('the cat sat on the [MASK] .', return_tensors='pt')  # token_type_ids も含む
logits = model(**inputs).logits  # (1, T, V)。logits[:, t] はトークン t 自身を採点する
```

`model.to_static_model(tokenizer)` は、各トークンが Transformer の入力に寄与するベクトルを、model2vec の `StaticModel` の行として書き出します。model2vec と sentence-transformers で読めます([学習と評価](guides/training.md#トークンの行を-model2vec-に書き出す))。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../_static/brand/diagrams/ecosystem-dark.svg">
    <img alt="中央が StaticLM です。静的な表を model2vec から読み込み(load_static_table)、トークンごとの行を model2vec のモデルとして書き出せます(to_static_model)。sentence-transformers は、masked LM の本体(StaticLMModel)を文の埋め込みのモデルとして読み込みます。全体は Transformers(PreTrainedModel、AutoModel、Trainer、GPT-2 と BERT の本体)の上に作られています。" src="../_static/brand/diagrams/ecosystem-light.svg" width="830">
  </picture>
</p>
