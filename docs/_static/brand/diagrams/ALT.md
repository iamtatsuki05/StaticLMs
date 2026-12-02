# Diagram alt text

Each diagram has a light and a dark SVG (`<name>-light.svg`, `<name>-dark.svg`).
Use the same alt text for both.

## overview

- en: A token, "cat", is looked up as one row of the frozen static table (`static_table`). The row becomes the input embedding, passes through the trained Transformer (`text_model`), and the output layer (`lm_head`) scores every token against the table to choose the next token, "sat". Shown with `input_embedding` and `output_embedding` set to `static`.
- ja: トークン「cat」を、凍結した静的な表(`static_table`)の 1 行として引きます。その行が入力の埋め込みになり、学習する Transformer(`text_model`)を通ったあと、出力層(`lm_head`)が表の各行との内積で語彙全体を採点し、次のトークン「sat」を選びます。`input_embedding` と `output_embedding` を `static` にした場合の図です。

## embeddings

- en: The modes of `input_embedding` and `output_embedding`, with frozen parts in grey and trained parts in dark. Input: `learned` trains a row per token; `static` reads the frozen table E through a learned projection P; `static_small` puts a small learned table S next to E. Output: `learned` trains a V x H matrix W; `small_only` is low rank, a learned map Q followed by a narrow learned table S; `static` scores against the frozen table E through Q; `static_small` adds a small learned correction S to E.
- ja: `input_embedding` と `output_embedding` の各方式で、凍結する部分(灰色)と学習する部分(濃色)を示した図です。入力では、`learned` はトークンごとの行を学習し、`static` は凍結した表 E を学習する射影 P で読み、`static_small` は E の隣に小さな学習する表 S を置きます。出力では、`learned` は V x H の行列 W を学習し、`small_only` は学習する写像 Q と幅の狭い学習する表 S による低ランクの出力、`static` は Q を通して凍結した表 E と照合し、`static_small` は E に小さな学習する補正 S を加えます。

## objectives

- en: Two models on the same static input embedding. `StaticLMForCausalLM` reads "the cat sat on" and predicts each next token, "cat sat on mat"; its attention is causal (lower triangular), and its Transformer is GPT-2 by default. `StaticLMForMaskedLM` reads "the [MASK] sat on" in both directions and predicts the masked token, "cat"; its trained body is a sentence encoder.
- ja: 同じ静的な入力の埋め込みの上に作る 2 つのモデルです。`StaticLMForCausalLM` は「the cat sat on」を読んで各位置の次のトークン「cat sat on mat」を予測し、attention は因果的(下三角)で、Transformer は既定で GPT-2 です。`StaticLMForMaskedLM` は「the [MASK] sat on」を両方向に読んで、隠したトークン「cat」を予測します。学習した本体は文の埋め込みのモデルとして使えます。

## ecosystem

- en: staticlm in the middle. It loads its static table from model2vec (`load_static_table`) and can export the token rows back as a model2vec model (`to_static_model`). sentence-transformers loads the body of a masked language model (`StaticLMModel`) as a sentence encoder. Everything builds on Transformers: PreTrainedModel, AutoModel, Trainer, and the GPT-2 and BERT bodies.
- ja: 中央が staticlm です。静的な表を model2vec から読み込み(`load_static_table`)、トークンごとの行を model2vec のモデルとして書き出せます(`to_static_model`)。sentence-transformers は、masked LM の本体(`StaticLMModel`)を文の埋め込みのモデルとして読み込みます。全体は Transformers(PreTrainedModel、AutoModel、Trainer、GPT-2 と BERT の本体)の上に作られています。

## packing

- en: Three texts of 6, 5 and 4 tokens and one padding token are packed into one row of 16 tokens. `document_ids` gives each token's text (-1 for the padding), and `position_ids` restart at 0 with each text. The attention masks are block diagonal: under a causal Transformer (GPT-2) each block is lower triangular, under a bidirectional one (BERT) each block is full, and no token attends across a text boundary.
- ja: 6、5、4 トークンの 3 つの文書と 1 トークンの padding を、16 トークンの 1 行に詰めた図です。`document_ids` は各トークンが属する文書(padding は -1)を、`position_ids` は文書ごとに 0 から数え直す位置を示します。attention の mask はブロック対角で、因果的な Transformer(GPT-2)では各ブロックが下三角、両方向の Transformer(BERT)では各ブロックが全面になり、どのトークンも文書の境界を越えて attention しません。
