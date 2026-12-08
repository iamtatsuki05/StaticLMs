# Generator

`StaticLMGenerator` generates token IDs from a saved causal language model on a pluggable backend from `GENERATION_BACKENDS` (`'torch'` or `'onnx'`), while `StaticLMTextGenerator` wraps it with a tokenizer and optional string preprocessing and postprocessing hooks (see [Fast generation on a CPU](../guides/generation.md)). Use `export_onnx_model` and `export_dynamic_quantized_onnx_model` to ahead-of-time export float32 and dynamic int8 ONNX graphs into a model directory.

## StaticLMGenerator

```{eval-rst}
.. autoclass:: staticlms.StaticLMGenerator
   :members:
```

## StaticLMTextGenerator

```{eval-rst}
.. autoclass:: staticlms.StaticLMTextGenerator
   :members:
```

## GENERATION_BACKENDS

```{eval-rst}
.. autodata:: staticlms.GENERATION_BACKENDS
   :no-value:
```

## export_onnx_model

```{eval-rst}
.. autofunction:: staticlms.export_onnx_model
```

## export_dynamic_quantized_onnx_model

```{eval-rst}
.. autofunction:: staticlms.export_dynamic_quantized_onnx_model
```
