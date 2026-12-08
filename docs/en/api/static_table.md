# Static tables and embedding modes

`load_static_table` reads token vectors from a local or Hugging Face Hub model2vec checkpoint and scales them so the median row norm equals 1. `INPUT_EMBEDDINGS` and `OUTPUT_EMBEDDINGS` map config mode names to `InputSpec` and `OutputSpec` entries whose `TableUse` value controls whether the model stores, initializes from, or omits a static table (see [Architecture](../conceptual/architecture.md#registries) and [Extending StaticLMs](../guides/extending.md)).

## load_static_table

```{eval-rst}
.. autofunction:: staticlms.load_static_table
```

## TableUse

```{eval-rst}
.. autoclass:: staticlms.TableUse
   :members:
```

## InputSpec

```{eval-rst}
.. autoclass:: staticlms.InputSpec
   :members:
```

## OutputSpec

```{eval-rst}
.. autoclass:: staticlms.OutputSpec
   :members:
```

## INPUT_EMBEDDINGS

```{eval-rst}
.. autodata:: staticlms.INPUT_EMBEDDINGS
   :no-value:
```

## OUTPUT_EMBEDDINGS

```{eval-rst}
.. autodata:: staticlms.OUTPUT_EMBEDDINGS
   :no-value:
```

## \_\_version\_\_

```{eval-rst}
.. autodata:: staticlms.__version__
```
