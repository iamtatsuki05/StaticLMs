# Evaluation

`evaluate_language_model` scores held-out token blocks and computes per-block metric means with 95% percentile bootstrap confidence intervals, running full forward passes of the PyTorch model. `staticlms eval --backend` scores through a generation backend with cached token-by-token decoding instead. `EvaluationResult` is the frozen Pydantic model returned in Python and written as JSON by `staticlms eval` (see [Training and evaluation](../guides/training.md) and [Measure a backend from the command line](../guides/generation.md#measure-a-backend-from-the-command-line)).

## evaluate_language_model

```{eval-rst}
.. autofunction:: staticlms.evaluate_language_model
```

## EvaluationResult

```{eval-rst}
.. autoclass:: staticlms.EvaluationResult
   :members:
```
