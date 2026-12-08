# StaticLMs

StaticLMs builds small text generation models on static (model2vec) embeddings, aiming for language models light enough for fast CPU generation. Its main model is a causal language model that pairs a frozen static embedding table (or a learned baseline table) with a Transformer backbone. Models inherit from Hugging Face `PreTrainedModel` and train with `transformers.Trainer`.

Two experimental models live outside the package in the repository's [research/](https://github.com/iamtatsuki05/StaticLMs/tree/main/research) directory: the ReScan decoder, which reconstructs a sentence from the sum of its static token embeddings, and a two-stage language model that predicts each span's sum vector before generating its tokens.

- Source: <https://github.com/iamtatsuki05/StaticLMs>
- Issues: <https://github.com/iamtatsuki05/StaticLMs/issues>

```{toctree}
:maxdepth: 1
:caption: Get started

installation
quickstart
```

```{toctree}
:maxdepth: 1
:caption: Guides

guides/configuration
guides/training
guides/generation
guides/serving
guides/tracking
guides/distributed
guides/extending
```

```{toctree}
:maxdepth: 1
:caption: Conceptual guides

conceptual/positioning
conceptual/architecture
```

```{toctree}
:maxdepth: 1
:caption: API

api/models
api/trainer
api/generator
api/evaluation
api/static_table
```
