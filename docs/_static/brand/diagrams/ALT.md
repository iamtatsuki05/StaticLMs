# Diagram alt text

Each diagram has a light and a dark SVG (`<name>-light.svg`, `<name>-dark.svg`).
Use the same alt text for both.

## overview

- en: Lookup of the token "cat" as one row in the frozen static table (`static_table`). That row becomes the input embedding for the trainable Transformer (`text_model`), and the output layer (`lm_head`) computes inner products against the table to score the vocabulary and choose the next token, "sat". Shown with `input_embedding` and `output_embedding` set to `static`.
- ja: トークン「cat」を凍結した静的な表(`static_table`)の 1 行から引き、入力埋め込みとして学習可能な Transformer(`text_model`)に渡す流れの図です。出力層(`lm_head`)は表の各行との内積で語彙全体のスコアを求め、次のトークン「sat」を選びます(`input_embedding` と `output_embedding` がともに `static` の場合)。

## embeddings

- en: Input and output embedding modes, showing frozen parts in grey and trainable parts in dark ink. Input: `learned` trains one row per token; `static` projects the frozen table E through a trainable matrix P; `static_small` concatenates E with a narrow trainable table S. Output: `learned` trains a V x H matrix W; `small_only` forms a low-rank head from a trainable map Q and a narrow trainable table S; `static` scores states against the frozen table E via Q; `static_small` pairs E with a narrow trainable table S.
- ja: `input_embedding` と `output_embedding` の各方式における凍結部分(灰色)と学習対象(濃色)の比較図です。入力側では、`learned` がトークンごとの行を学習し、`static` が凍結した表 E に学習可能な射影 P を掛け、`static_small` が E の横に小さな学習可能な表 S を並べます。出力側では、`learned` が V x H の行列 W を学習し、`small_only` が学習可能な写像 Q と幅の狭い表 S で低ランク出力を構成し、`static` が Q で写したベクトルと凍結した表 E の内積をとり、`static_small` が E に幅の狭い学習可能な表 S を組み合わせます。

## objectives

- en: Two models sharing the same static input embedding. `StaticLMForCausalLM` reads "the cat sat on" with causal (lower-triangular) attention and a GPT-2 Transformer by default to predict each next token, "cat sat on mat". `StaticLMForMaskedLM` reads "the [MASK] sat on" in both directions to predict the masked token "cat", and its trained body serves as a sentence encoder.
- ja: 共通の静的な入力埋め込みを用いる 2 種類のモデルです。`StaticLMForCausalLM` は下三角の因果的 attention を持つ Transformer(既定は GPT-2)で「the cat sat on」を読み、各位置の次のトークン「cat sat on mat」を予測します。`StaticLMForMaskedLM` は「the [MASK] sat on」を双方向に読んでマスク位置のトークン「cat」を予測し、学習後の本体は文埋め込みモデルとして利用できます。

## ecosystem

- en: StaticLMs between model2vec, sentence-transformers, and Transformers. StaticLMs loads its static table from model2vec (`load_static_table`) and exports token vectors back as a model2vec model (`to_static_model`). sentence-transformers loads the trained body of a masked language model (`StaticLMModel`) as a sentence encoder, and Hugging Face Transformers provides PreTrainedModel, AutoModel, Trainer, and the GPT-2 and BERT bodies.
- ja: StaticLMs と周辺ライブラリの関係図です。StaticLMs は静的な表を model2vec から読み込み(`load_static_table`)、各トークンの行を model2vec モデルの形式で書き出せます(`to_static_model`)。sentence-transformers は masked LM の学習済み本体(`StaticLMModel`)を文埋め込みモデルとして読み込み、全体は Transformers(PreTrainedModel、AutoModel、Trainer、GPT-2・BERT の本体)を基盤としています。

## packing

- en: Three texts of 6, 5, and 4 tokens plus 1 padding token packed into one 16-token row. `document_ids` identifies each token's text (-1 for padding), and `position_ids` restarts at 0 for each text. Block-diagonal attention masks keep tokens from attending across text boundaries, with lower-triangular blocks for a causal Transformer (GPT-2) and full blocks for a bidirectional Transformer (BERT).
- ja: 6、5、4 トークンの 3 つの文書と 1 トークンの padding を 16 トークンの 1 行に詰めた図です。`document_ids` は各トークンが属する文書(padding は -1)を表し、`position_ids` は文書ごとに 0 から振り直されます。ブロック対角の attention mask により文書境界をまたぐ参照を防ぎ、各ブロック内は因果的 Transformer(GPT-2)では下三角、双方向 Transformer(BERT)では全面になります。
