# Training and evaluation

## Training loop

Training runs on `transformers.Trainer`. staticlm adds no loop of its own: checkpoints, resuming, logging (`report_to`), seeding, evaluation intervals and bf16 mixed precision are the Trainer's. `report_to: wandb` or `report_to: tensorboard` needs the `tracking` extra (`pip install 'staticlm[tracking]'`); see [tracking.md](tracking.md). `StaticLMTrainer` changes these things:

- `create_scheduler` builds the schedule named by `custom_lr_scheduler` from `staticlm.train.schedulers.CUSTOM_SCHEDULERS` (currently `prelim_cosine`).
- `get_decay_parameter_names` returns every parameter when `decay_all_parameters: true`.
- `log` adds throughput, the input token count, parameter norm, perplexity and GPU memory to every log, and raises when the logged training loss is NaN or infinite. `log_spaced_saves: true` saves checkpoints at log-spaced steps. `staticlm-train` also writes the arguments as given, `run_meta.json` and `progress.jsonl` into `<output_dir>/_staticlm/`. See [records.md](records.md).

The training set is an endless stream of windows of `block_size` tokens (by default the model's `max_position_embeddings`), each starting at a uniformly random offset of `train_file` (with replacement). The offsets come from a NumPy generator seeded by `[seed, worker id]`, so runs with different seeds never share a worker's stream. `train_windows: epoch` reads the non-overlapping windows of `train_file` instead, in a new random order each pass, as transformers' `run_clm.py` does with its blocks. Without dataloader workers or with one, no token is read twice before every full window has been read once; with `W` workers the passes of the workers end up to about `batch size x (W - 1)` windows apart. One pass is `tokens in train_file / block_size` windows (rounded down), and the logged `consumed_samples` divided by that is the number of epochs. Because both streams are endless, `max_steps` must be set. One optimizer step sees `per_device_train_batch_size x data-parallel processes x gradient_accumulation_steps x block_size` tokens (32,768 with the shipped configs on one GPU; see [Batch size and memory](#batch-size-and-memory)). With several GPUs, the processes split one stream instead of each drawing its own; see [distributed.md](distributed.md).

## Masked language model

`mlm: true` trains the config's masked language model, `StaticLMForMaskedLM` for `static_lm` (see [architecture.md](architecture.md#masked-language-model)), instead of the causal language model. The argument names are those of transformers' `run_mlm.py`:

```bash
staticlm-train config/train/mlm_static.yaml
staticlm-train config/train/mlm_static.yaml --mlm_probability 0.3 --text_config_overrides num_hidden_layers=4
```

The windows are the same as for the language model. transformers' `DataCollatorForLanguageModeling(tokenizer, mlm=True, mlm_probability=...)` masks each batch: it chooses `mlm_probability` (default 0.15) of the tokens, replaces 80% of the chosen ones with `[MASK]` and 10% with a random token, leaves 10% as they are, and sets the label of every other position to -100. The windows carry no `special_tokens_mask`, so the collator asks the tokenizer which ids are special and never chooses `[CLS]`, `[SEP]`, `[PAD]`, `[UNK]` or `[MASK]`. The masks are drawn again each time a window is read, evaluation included, so two evaluations of one checkpoint differ slightly. The logged `perplexity` is the exponential of the masked-token loss, not a language model's perplexity, and `staticlm-eval`, which scores causal language models, refuses a masked language model checkpoint before computing any metric. A `mlm_probability` other than 0.15 without `mlm: true` is an error, and so is `mlm: true` with `rescan` or `span_lm`, which have no masked language model.

`config/train/mlm_static.yaml` trains one BERT layer of width 256 (`config/model/mlm_static.json`) on the static input, with the width, windows, token budget and schedule of `lm_static.yaml`. Its BERT config states `hidden_dropout_prob` and `attention_probs_dropout_prob` as 0.0, like the language models (BERT's default is 0.1), and `type_vocab_size: 1`: staticlm does not read `token_type_ids`, so BERT adds its first token-type row at every position and a second row would never be trained.

### Use as a sentence encoder

The body of a trained masked language model is a sentence encoder for [sentence-transformers](https://sbert.net). `staticlm-train` saves the tokenizer next to the weights, and sentence-transformers' `Transformer` module loads the body through `AutoModel`, so it needs `import staticlm` and no `trust_remote_code`:

```python
import staticlm  # registers static_lm with the Auto classes
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

body = Transformer('outputs/mlm_static/final')  # loads the trained StaticLMModel through AutoModel
encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')])
embeddings = encoder.encode(['the cat sat on the mat', 'a dog barked'])  # (2, 256)
encoder.save('outputs/mlm_static/sentence_encoder')  # SentenceTransformer(that directory) loads it again
```

When it loads the body, transformers reports the masked language model's head (`transform.*`, `lm_head.*`) as unexpected weights; the body itself loads in full. Mean pooling skips padding, and a bidirectional Transformer does not attend to it, so a sentence gets the same embedding alone and in a padded batch. sentence-transformers is not a dependency of staticlm; install it yourself. The tests that check this snippet's modules and the padding run only where it is installed (checked with 6.3.0), so the test suite skips them otherwise. staticlm does not yet train the encoder further with a contrastive loss.

### Export the token rows to model2vec

`to_static_model(tokenizer, normalize=False)` turns the token rows of any `static_lm` model (`StaticLMModel`, `StaticLMForCausalLM` or `StaticLMForMaskedLM`) into a [model2vec](https://github.com/MinishLab/model2vec) `StaticModel`. It embeds a text as the mean of its tokens' rows, without the Transformer. It needs the `model2vec` extra (`pip install 'staticlm[model2vec]'`):

```python
import staticlm  # registers static_lm with the Auto classes
from model2vec import StaticModel
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained('outputs/lm_baseline/final')
tokenizer = AutoTokenizer.from_pretrained('outputs/lm_baseline/final')
model.to_static_model(tokenizer, normalize=True).save_pretrained('outputs/lm_baseline/model2vec')
static_model = StaticModel.from_pretrained('outputs/lm_baseline/model2vec')
embeddings = static_model.encode(['the cat sat on the mat'])  # (1, 256)
```

Only the input side is exported: the output layer, including a separate `output_static_table`, is not part of the `StaticModel`. Save it in a directory of its own: model2vec writes its own `config.json`, which would replace the model's. sentence-transformers loads the same directory as a `StaticEmbedding` module, followed by `Normalize` when `normalize=True` (checked with sentence-transformers 6.3.0 and model2vec 0.11.0).

The `StaticModel` has `vocab_size` rows, one per token id of the tokenizer. The row of token `x` is the vector `x` contributes to the Transformer's input: the input embedding's output for `x` alone (see the table in [architecture.md](architecture.md#language-model)). Its width is the Transformer's `hidden_size` for every `input_embedding`. For `learned` the row is the learned row `W_e[x]`. For the other modes it is a trained projection: `P E[x]` for `static`, `P [E[x]; S[x]]` for `static_small` and `P E'[x]` for `static_init` (the trained copy, then `P`). So even `static` exports something trained, not the static table it was built from.

The Transformer adds the position embeddings (GPT-2) or the position and token-type embeddings and LayerNorm (BERT) after the input embedding, so the rows hold no position. This exports rows only. It is not model2vec's distillation, which embeds each token with the whole Transformer: model2vec's `distill` extra (0.11.0) requires transformers older than 5.4, which staticlm cannot use.

## Learning-rate schedules

Set `lr_scheduler_type`. The shipped default is WSD (warmup, stable, decay):

```yaml
lr_scheduler_type: warmup_stable_decay
warmup_steps: 0.03            # a value below 1 is a fraction of max_steps
lr_scheduler_kwargs:
  num_decay_steps: 3000       # 30% of 10,000 steps; the stable phase is the remainder
  decay_type: linear
  min_lr_ratio: 0.0
```

The decay is linear: the rate falls in a straight line from the peak to `min_lr_ratio` times the peak at the last step. Every shipped config that uses WSD sets `decay_type: linear`. For a cosine decay, set `decay_type: cosine` (or pass `--lr_scheduler_kwargs '{"num_decay_steps": 3000, "decay_type": "cosine", "min_lr_ratio": 0.0}'`); `1-sqrt` is the third shape transformers offers. Do not leave `decay_type` out: transformers then decays with a cosine.

Earlier versions of the shipped configs decayed with a cosine (see the [changelog](https://github.com/iamtatsuki05/staticlm/blob/main/CHANGELOG.md)). Models trained with those configs, and the measured WSD results in [distributed.md](distributed.md#measurements) and [reproduce.md](reproduce.md#results), used the cosine decay.

To switch to transformers' `cosine` schedule, which has no stable phase, change one line and drop the WSD-only arguments:

```yaml
lr_scheduler_type: cosine
lr_scheduler_kwargs: {}
```

or on the command line: `--lr_scheduler_type cosine --lr_scheduler_kwargs '{}'`. `linear`, `constant_with_warmup`, `cosine_with_min_lr` and the other transformers schedules work the same way.

`custom_lr_scheduler: prelim_cosine` reproduces the preliminary experiment: the factor at step `s` is `min(1, (s+1)/warmup) * 0.5 * (1 + cos(pi * s / max_steps))`. Unlike transformers' `cosine`, the cosine starts at step 0 instead of after warmup. `custom_lr_scheduler` replaces `lr_scheduler_type`, so leave `lr_scheduler_type` and `lr_scheduler_kwargs` unset; a non-default `lr_scheduler_type` or a non-empty `lr_scheduler_kwargs` raises an error. To go back to a transformers schedule from `prelim_repro.yaml`, remove its `custom_lr_scheduler` line. A flag cannot set it back to `null`: `--custom_lr_scheduler None` passes the string `None`, which is an error.

## Optimizer

The default is the Trainer's AdamW, which skips weight decay on biases and LayerNorm weights. `config/train/prelim_repro.yaml` matches the preliminary experiment instead: `optim: adamw_torch`, betas (0.9, 0.95), `weight_decay: 0.01` on every parameter (`decay_all_parameters: true`), gradient clipping at 1.0.

`use_muon: true` trains with two optimizers. [Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html) (`torch.optim.Muon`) updates the weight of every `nn.Linear`, and of every `Conv1D` of a GPT-2 Transformer, except the projection to the vocabulary: the attention and MLP matrices, the input projection and the map `lm_head.proj` of every `output_embedding` but `learned`. The optimizer named by `optim` updates the rest: embedding tables, the vocabulary projection, the vocabulary-sized tables of the output layers (`lm_head.small`, `lm_head.rows_table`), recurrent weights, biases and LayerNorm weights. `muon_learning_rate` (default 0.02) and `muon_momentum` (default 0.95) are Muon's; `weight_decay` applies to Muon's matrices and to the other optimizer's decayed parameters. Muon decays a matrix by `1 - muon_learning_rate x weight_decay` per step, so the same `weight_decay` is `muon_learning_rate / learning_rate` times stronger on Muon's matrices than under the other optimizer (20 times with 0.02 and 1e-3). torch scales Muon's rate per matrix by `sqrt(max(1, rows / columns))` of the stored weight; `muon_learning_rate` and the logged value are the rate before that scaling. GPT-2's `Conv1D` stores its matrix transposed (input by output), so its factors differ from those of the research models' `nn.Linear` blocks of the same shape: 1 for the attention's `c_attn` (`sqrt(3)` for `qkv`), 1 for the MLP's first matrix and 2 for its second (2 and 1 for `nn.Linear`). `optim` must be `adamw_torch`, `adamw_torch_fused`, `adafactor` or `sgd`. One schedule scales both learning rates (`reduce_lr_on_plateau` works, but `muon_learning_rate` is then not logged), and checkpoints save and restore both states. It is an error together with `deepspeed`, and a checkpoint cannot be resumed with a different `use_muon` setting.

## Steps that wait for the GPU

The CPU queues the GPU work of the next step while the GPU still runs the current one, unless a step reads a value from the GPU. Two Trainer options read one at every step, so staticlm turns both off:

- `logging_nan_inf_filter` checks every loss for NaN or inf. staticlm sets its default to `false` (the Trainer's is `true`). Training then stops at the next log after a NaN or infinite loss (see [records.md](records.md#a-nan-or-infinite-loss-stops-training)).
- `include_num_input_tokens_seen` counts the tokens of every batch with `.item()`. The Trainer's default is `no`, and the shipped configs no longer set it. staticlm counts the tokens from the step instead, under the same names (see [records.md](records.md#token-counts)).

Measured on an RTX 3090 with the Trainer, three alternating runs each: 442.5k tokens per second with both on, 450.6k with both off (+1.8%). Losses and weights stay bit-identical. To get the Trainer's behavior back, set `logging_nan_inf_filter: true` or `include_num_input_tokens_seen: true` in the config or as a flag.

## Batch size and memory

The first two settings are the Trainer's own; staticlm only makes the model support checkpointing. The third is staticlm's.

- `gradient_accumulation_steps: k` runs `k` micro-batches of `per_device_train_batch_size` windows before each optimizer step. The model's loss is a mean over equally long windows, and the Trainer divides each micro-batch loss by `k`, so accumulating 4 micro-batches of `B/4` gives the same gradient as one batch of `B`. A test checks this on the same windows with SGD (weights within 1e-7). `max_steps`, `logging_steps`, `save_steps` and the schedule count optimizer steps, not micro-batches.
- `activation_checkpointing: true` (the transformers 5 name; `gradient_checkpointing` is its deprecated alias) recomputes each Transformer layer in the backward pass instead of keeping its activations. The loss and the gradients are the same as without it (a test checks both). The research models need at least one Transformer layer: their `gru` and `lstm` backbones and `num_hidden_layers: 0` raise an error.

- `global_batch_size: N` (a staticlm argument, in place of `per_device_train_batch_size`) fixes the windows per optimizer step over all processes and sets `per_device_train_batch_size = N / (data-parallel processes x gradient_accumulation_steps)`. It is an error when that does not divide, and when `per_device_train_batch_size` is set to anything but its default (8). See [distributed.md](distributed.md).

Tokens per optimizer step = `per_device_train_batch_size x data-parallel processes x gradient_accumulation_steps x block_size`, which is `global_batch_size x block_size` when `global_batch_size` is set. The data-parallel processes are the processes that read different batches: the world size (1 for a plain `staticlm-train` run, the process count under `torchrun` or `accelerate launch`), divided by `tensor_parallel.autotp_size` under DeepSpeed AutoTP, whose ranks share a batch (AutoTP spans all processes, so that is 1). To keep the shipped 32,768 tokens with less memory on one GPU, use `per_device_train_batch_size: 256` with `gradient_accumulation_steps: 4`, or `global_batch_size: 1024` with `gradient_accumulation_steps: 4`.

## Precision

With `bf16: true` the forward pass runs under bf16 autocast; weights and optimizer state stay float32, and the loss is computed from float32 logits. The `gru` and `lstm` backbones switch autocast off and run in float32. Under `deepspeed` with the shipped `ds_config` files, DeepSpeed's own bf16 mode applies instead and casts the whole model to bfloat16; see [distributed.md](distributed.md#deepspeed).

## Evaluation

`staticlm-eval` scores the first `max_eval_samples` non-overlapping windows of `validation_file` (4,000 windows of 32 tokens from `valid.bin` in the shipped config). Every metric is computed per window, and the reported value is the mean over windows with a 95% bootstrap interval that resamples windows. The interval comes from `scipy.stats.bootstrap` (percentile method, `bootstrap_samples` resamples, a NumPy generator seeded with `seed`). It draws the same resamples and takes the same percentiles as the prototype's `boot`; a test checks this.

| Metric | Meaning |
|---|---|
| `ce` | Mean token cross-entropy (nats) |
| `ce_q0` ... `ce_q3` | Cross-entropy of the first to last quarter of the positions |
| `ce_noise0.2`, `ce_noise0.5` | Cross-entropy when a random direction of 20% / 50% of the sentence vector's length is added to it |
| `gen_bag_overlap` | Greedy decoding from the true sentence vector: fraction of reference tokens produced, counting repeats |
| `gen_bigram_overlap` | Same for adjacent token pairs |

A language model gets `ce`, from its own windows of `max_position_embeddings` tokens. For `static_lm`, `logits[:, t]` predicts token `t + 1`, so the first token of each window is not scored. A two-stage model (`span_lm`) whose planner is regressed (`plan: joint` or `detach`, and `planner_only`) also gets the preliminary experiment's plan metrics: `cos_c` and `cos_o`, the cosine between the predicted and the true content and order vectors (mean over spans), and `first_tok_acc`, how often the token whose unit row is closest to the predicted order vector is the span's first token. With `planner_only` there is no `ce`. `config/eval/lm.yaml` scores the first 480 windows of 512 tokens of `valid.bin` in batches of 16, as the preliminary experiment did, leaving `noise_ratios` and `greedy` off (both are decoder options and an error for a language model).

For `span_lm` with `plan: joint` or `detach`, the training `loss` (and the logged `perplexity`, which is `exp(loss)`) includes the weighted regression loss, so it is not a cross-entropy; use `staticlm-eval` for `ce`. With `plan: flow` it is the cross-entropy plus the weighted flow-matching loss, and `staticlm-eval`'s `ce` is the cross-entropy given the true span vectors.

### Generation quality

With `evaluator_name_or_path` set, `staticlm-eval` also continues each window and scores the new tokens, as the preliminary experiment's `flow.py` did. The first `prefix_length` tokens are the prompt, the model appends `max_new_tokens` tokens, and the evaluator (a separately trained `static_lm`, 8 layers in the prototype) scores them. `config/eval/lm_generation.yaml` uses 256 windows, a 256-token prompt and 64 new tokens.

| Metric | Meaning |
|---|---|
| `<label>/nll` | Mean cross-entropy of the new tokens under the evaluator. Lower is not always better: repetitive text scores low |
| `<label>/distinct` | Fraction of distinct tokens among the new tokens; read it next to `nll` |
| `<label>/match_gold` | Fraction of new tokens equal to the reference at the same position |
| `flow<N>/cos_to_gold_code` | Cosine between each sampled span vector and the true vector of the reference span |
| `flow<N>/recode_cos_c`, `recode_cos_o` | Cosine between each sampled vector and the vectors of the span decoded from it (content and order parts) |

The labels are `gold` (the reference continuation; `nll` and `distinct` only), `sample_t<T>` for a `static_lm` sampled at each of `temperatures`, and for a `span_lm` with `plan: flow`, `flow<N>` (span vectors sampled with `N` Euler steps for each of `flow_steps`, each span decoded greedily) and `oracle` (the true span vectors of the reference decoded the same way). While a span is decoded, earlier spans keep the vectors of their own tokens, as in the prototype. The evaluator scores in float32 even with `bf16: true`, as in the prototype. Differences from the prototype: the prototype's labels `flow` and `flow8` are `flow32` and `flow8` here; `distinct` gets a per-window interval (the prototype averaged it per batch of 64), and `cos_to_gold_code` is averaged over spans per window before the bootstrap (the prototype resampled (window, span) pairs; the mean is the same, the interval differs); with `target: content` there is no `recode_cos_o` (the prototype still reported one, computed from the reference's order vector). `temperatures` and `flow_steps` must be distinct, positive values.

### Result schema

```json
{
  "model_name_or_path": "outputs/default/final",
  "validation_file": "data/wikitext103_potion8m/valid.bin",
  "num_windows": 4000,
  "window_length": 32,
  "device": "NVIDIA A100-SXM4-40GB",
  "metrics": {
    "ce": {"mean": 2.33, "ci_low": 2.31, "ci_high": 2.35},
    "ce_q0": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
  }
}
```

Every entry in `metrics` has the same three fields. The numbers above only show the shape.

## Slurm

`scripts/slurm/setup.sbatch` builds a venv with pip (no uv needed on compute nodes), and `scripts/slurm/train_eval.sbatch` trains one config and evaluates it. Both are submitted from the work directory `$STATICLM_ROOT`, which holds `code/` (this repository), `venv/`, `outputs/` and `logs/`. See [reproduce.md](reproduce.md) for the exact commands.

Compute nodes without network read the static model (`static_model_name_or_path`, its table and tokenizer, and `output_static_model_name_or_path` when it is set) from the Hugging Face Hub cache. Download it on a node with network first, for example `hf download minishlab/potion-base-8M` (add `--revision` when the run pins `static_model_revision`), with the same `HF_HOME` the job uses, and run the job with `HF_HUB_OFFLINE=1`.
