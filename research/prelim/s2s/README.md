# prelim/s2s: a seq2seq prototype with a sum-of-rows encoder

A throwaway prototype from 2026-11-30 that asked whether a sequence-to-sequence model works when the encoder only adds up the static (model2vec) rows of the input sentence and trains nothing. It ran on one A100 per job. It is kept as the record of how its numbers were produced and is not part of the package: nothing in `src/staticlm` or `research/staticlm_research` imports it, and it is not type-checked.

The decoder has the shape of the research ReScan decoder (`research/staticlm_research/rescan/`): a shallow pre-LayerNorm Transformer that adds the sentence vector at every position (`raw`), or the sentence vector minus the rows of the tokens generated so far (`residual`, the formula of `ResidualConditioning`).

- `prep.py`: builds the paraphrase pairs (English TaPaCo) and the translation pairs (Tatoeba, English to German), tokenized, and writes `<out>/para.pkl` and `<out>/ende.pkl`. It needs `pyarrow`.
- `s2s.py`: trains and scores one run. It writes one JSON with the dev and test cross-entropy, the BLEU and chrF of greedy generation, the BLEU and chrF of copying the input, and ten generated examples. It needs `sacrebleu`.
- `summarize.py`: prints the JSON files of one output directory as Markdown tables.
- `runs_*.txt`: the conditions, one run per line: a run name, then the arguments of `s2s.py`.

The only changes from the code that produced the prototype's numbers are formatting and lint fixes: `ruff format`, an unused import removed, imports sorted, and a context manager for reading the JSON files.

## Running it

```bash
mkdir -p data out
python prep.py data                                                   # pair data into data/
while read -r name args; do                                           # one list of conditions, in order
    python s2s.py --data data --out out --name "$name" $args
done < runs_main_para.txt
python summarize.py out --select    # per condition, the step budget with the lowest final dev CE
```

The lists were run in this order: `runs_smoke.txt`, `runs_pilot_para.txt` and `runs_pilot_ende.txt` (to choose the step budgets), `runs_main_para.txt`, `runs_main_ende_l4.txt`, `runs_main_ende_l1.txt`, `runs_show.txt` (the `show` control), `runs_seed1_a.txt` and `runs_seed1_b.txt` (seed 1).

## How it is built

- The sentence vector is the sum of the rows of the input sentence. The table is divided by the median row norm, as `load_static_table` does.
- `--cond raw` adds `proj(z)` at every position; `--cond res` adds `proj(z - sum of the rows of the generated tokens)`; `--cond show` adds `proj(z)` and the row of the previous target token, the control for `res`. `--map` first multiplies `z` by a learned `D x D` matrix initialized to the identity.
- `--vec oracle` passes the sum of the rows of the reference output instead of the input (the upper bound of reconstruction). `--cond none` is a language model without a sentence vector.
- The output layer covers only the tokens that appear on the output side of the training data, plus `[UNK]` and EOS. For the cross-entropy, out-of-vocabulary tokens in the dev and test outputs are scored as `[UNK]`; BLEU and chrF compare against the original references.
- BLEU and chrF compare the output and the reference after both are decoded by the tokenizer (lowercased, and with accents removed by the multilingual model), with sacrebleu's defaults (BLEU 13a; chrF character order 6, word order 0).
- No checkpoint is saved; each run is scored at the end of training.
