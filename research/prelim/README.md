# prelim: the preliminary prototype

The throwaway scripts of the preliminary study that StaticLM was extracted from. They are kept as the reference for `research/tools/check_prelim_parity.py` and are not part of the package: nothing in `src/staticlm` imports them, and they are not type-checked.

- `sd.py`: one training and evaluation run. `--mode direct` is the plain language model (`StaticLM`), `--mode planner` and `--mode span` are the two-stage model (`SpanLM`); `--mode span --plan true` with one span is the decoder (`ReScanDecoder`).
- `flow.py`: samples the span vector with flow matching and decodes it (`SpanLM` with `plan: flow`). It imports `sd.py` from its own directory.
- `plan_upper.py`: an upper bound for a deterministic plan, from samples of a trained language model. Not ported to StaticLM.
- `prep_data.py`: tokenizes WikiText-103 and writes the static table (the `staticlm-prepare` command of earlier versions wrote the same files; see [research/README.md](../README.md)). It needs `pyarrow`, which StaticLM does not depend on.
- `summarize.py`: turns the per-run JSON files into Markdown tables.
- `s2s/`: a later, separate prototype of a sequence-to-sequence model whose encoder only sums the static rows of the input; see [s2s/README.md](s2s/README.md). The parity check does not use it.

The only changes from the code that produced the preliminary numbers are formatting and lint fixes (context managers for files, `itertools.pairwise`, unused names). [research/README.md](../README.md) lists how each prototype model maps to a StaticLM model.

```bash
PYTHONPATH=research uv run python research/tools/check_prelim_parity.py --sd_path research/prelim/sd.py
```
