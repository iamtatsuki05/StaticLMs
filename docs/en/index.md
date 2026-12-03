# staticlm

staticlm is a library for small text generation models built on static (model2vec) embeddings, with the goal of language models light enough to run fast on a CPU. Its main model is a causal language model whose input embedding is learned or fixed to the static table. It is a Hugging Face `PreTrainedModel` that trains with `transformers.Trainer`. Two research models live in the repository's [research/](https://github.com/iamtatsuki05/staticlm/tree/main/research) directory and are not part of the package: the ReScan decoder, which decodes a sentence back from its sentence vector, the sum of the static embeddings of its tokens, and a two-stage language model that plans the sum vector of each span before emitting it.

- Source: <https://github.com/iamtatsuki05/staticlm>
- Issues: <https://github.com/iamtatsuki05/staticlm/issues>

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
