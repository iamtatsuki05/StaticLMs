# Distributed training

staticlm trains on several GPUs through the Trainer and its integrations. DDP comes from `torchrun` or `accelerate launch`, DeepSpeed ZeRO and AutoTP tensor parallelism from `TrainingArguments.deepspeed`, and compilation from `torch_compile`. staticlm adds no distributed code of its own. It adds the `global_batch_size` key, checks that reject settings which would silently change a run, and a decoder whose layers AutoTP can split.

## Keep the batch, add GPUs

Past the critical batch size, a larger batch no longer buys fewer steps. To train faster without growing the batch, fix the blocks per optimizer step over all processes and let each GPU take a share:

```yaml
global_batch_size: 1024          # in place of per_device_train_batch_size
gradient_accumulation_steps: 1
```

staticlm sets `per_device_train_batch_size = global_batch_size / (data-parallel processes x gradient_accumulation_steps)`: 1,024 on one GPU, 512 on two, 256 on four. A value that does not divide is an error, and so is setting `per_device_train_batch_size` as well (leave it at its default, 8). `config/train/distributed.yaml` is the default recipe with `global_batch_size: 1024`.

The data-parallel processes are the processes that read different batches. staticlm reads the count from `WORLD_SIZE`, which `torchrun`, `accelerate launch` and the `deepspeed` launcher set in every process; a plain `staticlm-train` run is one process. Under AutoTP the ranks of one tensor-parallel group read the same batch, and the Trainer makes one group of all processes, so the count is 1 (`autotp_size` must equal `WORLD_SIZE`). After building the Trainer, staticlm checks that the Trainer's own total batch (`get_total_train_batch_size`) equals `global_batch_size`; one process that sees several GPUs (the Trainer then wraps the model in `nn.DataParallel`) fails this check.

Tokens per optimizer step = `global_batch_size x block_size` = 32,768 with the shipped configs, on any number of GPUs.

## Launching

One process per GPU:

```bash
torchrun --standalone --nproc_per_node=4 scripts/train/train.py config/train/distributed.yaml
accelerate launch --num_processes=4 scripts/train/train.py config/train/distributed.yaml
```

On Slurm, `scripts/slurm/train_eval_multi_gpu.sbatch` starts `torchrun` with one process per GPU of the allocation and then scores the model. Request GPUs of one type on one node:

```bash
sbatch --gres=gpu:a100:4 \
    --export=ALL,STATICLM_ROOT=$PWD,CONFIG=config/train/distributed.yaml,EVAL_CONFIG=config/eval/default.yaml,NAME=ddp4 \
    code/scripts/slurm/train_eval_multi_gpu.sbatch
```

## Data loading

Rank 0 tokenizes the text into the `datasets` cache first (`main_process_first`), and the other ranks of the node then read the cache, so every rank holds the same blocks (see [training.md](training.md#data)). The training set is a map-style dataset: accelerate shards one seeded shuffle of the blocks, so each rank reads its own share of every batch. With `streaming: true` it is one iterable stream instead, and accelerate offers two ways to hand it to several processes, chosen with `accelerator_config.dispatch_batches`:

- `true` (accelerate's default for an iterable dataset): rank 0 reads the blocks of every rank and sends each rank its slice.
- `false`: every rank reads the whole stream through `IterableDatasetShard` and keeps only its slice.

Either way every rank gets different blocks and no block goes to two ranks; a test runs two processes and checks this against a one-process run, and checks that the loss history matches it. `config/train/distributed.yaml` sets `dispatch_batches: false` because it was faster in every paired run with the endless window stream that staticlm read before the `datasets` pipeline, an iterable dataset like `streaming` (DDP, 1,000 steps, 4 repeats each, alternating). For a map-style dataset `false` is accelerate's default:

| GPUs | `true` (rank 0 reads), s/step | `false` (every rank reads), s/step |
|---|---|---|
| 2 | 0.0333, 0.0342, 0.0355, 0.0352 (mean 0.0346) | 0.0320, 0.0322, 0.0324, 0.0339 (mean 0.0326) |
| 4 | 0.0215, 0.0240, 0.0231, 0.0228 (mean 0.0228) | 0.0208, 0.0216, 0.0224, 0.0224 (mean 0.0218) |

Reading the windows cost little either way (0.5 ms per step on one GPU, done by the data loader workers). The likely cost of `true` (inferred, not profiled) is that every step waits for rank 0 to send the batch layout (`broadcast_object_list`) and then the batch itself. An earlier 200-step smoke run on 2 GPUs showed the opposite order (0.0332 against 0.0346 s/step, three logging intervals), so the gap is small. The 10,000-step DDP runs in [Measurements](#measurements) used `true`, accelerate's default.

## DDP, ZeRO or AutoTP

| | What is split | Use when |
|---|---|---|
| DDP | The batch. Every GPU holds the whole model and optimizer state | The model fits on one GPU. The default choice |
| DeepSpeed ZeRO-1 / 2 | The batch, plus the optimizer state (1) and the gradients (2) | The optimizer state does not fit |
| DeepSpeed AutoTP | Each layer's weights. Every GPU of a group reads the same batch | One step is too slow even at a small per-GPU batch and the model is wide enough to split |

For staticlm's decoders, splitting the batch was faster than splitting the layers in every comparison measured (see [Measurements](#measurements)). The one comparison with the same engine and precision settings is on 2 GPUs under DeepSpeed: ZeRO-1 took 0.0297 s/step and AutoTP with the vocabulary split 0.0400. The other AutoTP comparisons are against the Trainer's DDP, so they also compare DeepSpeed with the Trainer. The fastest configuration measured was DDP with `torch_compile` (3.0 times one GPU on 4 GPUs). AutoTP pays off only with the vocabulary split, because the output layer is most of the step, and it is the choice only when the model no longer fits on one GPU.

## DeepSpeed

Install the extra (Linux with CUDA; DeepSpeed does not install on macOS):

```bash
pip install 'staticlm[distributed]'
```

Pass a config with `deepspeed`. The examples in `config/train/ds_config/` are `ds_zero1.json`, `ds_zero2.json` and `ds_zero0_tp.json` (AutoTP):

```bash
torchrun --standalone --nproc_per_node=2 scripts/train/train.py config/train/distributed.yaml \
    --deepspeed config/train/ds_config/ds_zero1.json
```

- **Precision.** The example configs set `"fp16": {"enabled": "auto"}` and `"bf16": {"enabled": "auto"}`, so DeepSpeed follows `fp16` and `bf16`. With `bf16: true`, DeepSpeed's `bf16` mode casts the whole model to bfloat16, the static table included, and sums the sentence vector in bfloat16; the Trainer's own `bf16: true` without DeepSpeed keeps the weights and the table in float32 and only runs the matrix products in bfloat16. To get that behaviour under DeepSpeed, set `bf16: false` and replace the two entries with `"bf16": {"enabled": false}` and `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}`. The measurements below were taken with that autocast setting; the `"auto"` configs have not been measured.
- **Optimizer and schedule stay the Trainer's.** A config with an `optimizer` or `scheduler` section is an error: DeepSpeed would build its own and ignore `optim`, `lr_scheduler_type`, `custom_lr_scheduler` and `decay_all_parameters`. Batch sizes and clipping are `"auto"`, so the Trainer fills them in.
- **Without DeepSpeed installed**, a `deepspeed` setting is an error that names the extra.
- **Pass the config with `deepspeed`.** Choosing DeepSpeed through accelerate (`accelerate config`, `accelerate launch --use_deepspeed`) is an error, because the Trainer then never sees the config and none of these checks run.

### AutoTP

`config/train/ds_config/ds_zero0_tp.json` splits each Transformer block over `tensor_parallel.autotp_size` GPUs with `partition_config`:

| Parameter | Split | Effect |
|---|---|---|
| `backbone.layers.*.attn.qkv.weight` | column, `shape: [3, -1]` | Each rank gets the q, k and v rows of whole heads |
| `backbone.layers.*.attn.out.weight` | row | Partial outputs are summed over the group |
| `backbone.layers.*.mlp.0.weight` | column | Each rank gets a slice of the 4H hidden units |
| `backbone.layers.*.mlp.2.weight` | row | Partial outputs are summed over the group |

`vocab_parallel_lm_head: true` splits the output layer over the vocabulary, and the loss is computed from the vocabulary shards (DeepSpeed's distributed cross-entropy) without gathering full logits. `vocab_parallel_embedding: true` does the same for the input token embedding. Without these two flags the output layer and the embeddings stay whole on every rank. Everything else (conditioning, position embeddings, LayerNorms) stays whole.

For this, the decoder follows AutoTP's rules. The output layer is an `nn.Linear` named `lm_head`, and the loss goes through the model's `loss_function` hook, which AutoTP replaces with the vocabulary-parallel loss. The attention takes the head count from the qkv output instead of the input width. The static table is a frozen parameter rather than a buffer, because AutoTP's save (DeepSpeed 0.20.2, `_replace_module_consolidated_state_dict`) gathers parameters only and would leave the table out of the saved model. None of this changes the state dict keys or the numbers: saved models from earlier versions load as before, and `scripts/tools/check_prelim_parity.py` still matches the prototype within 1e-5.

## torch.compile

`torch_compile: true` is the Trainer's option: it compiles the model with `torch.compile` before training. The first steps are slower while it compiles. On one GPU it made the default recipe 1.73 times faster and halved the peak memory (table below).

## Measurements

All runs: NVIDIA A100-SXM4-40GB on one node, the default recipe (`config/train/distributed.yaml`: one Transformer layer, hidden 256, residual conditioning, 32-token windows, `global_batch_size: 1024`, WSD with the cosine decay the config had then (it now decays linearly, see [training.md](training.md#learning-rate-schedules)), 10,000 steps, but with accelerate's default `dispatch_batches: true`; precision in [Precision of these runs](#precision-of-these-runs)), DeepSpeed 0.20.2, torch 2.15.0, transformers 5.24.1. dev CE is `staticlm-eval` on the first 4,000 windows of `valid.bin` (the token file of the pipeline before `datasets`; the same blocks as the first 4,000 of WikiText-103's validation split with `add_special_tokens: false`, up to the remainders described in [training.md](training.md#data)). Step time is the mean `seconds_per_step` of the logging intervals after the first; tokens/s is `tokens_per_second` over the same intervals. Peak memory is `max_memory_allocated` on rank 0. Training time is the Trainer's `train_runtime`. Each configuration ran once, and other jobs shared the node, so differences of a few percent are within noise.

| Configuration | GPUs | Mixed precision | dev CE | tokens/s | s/step | Speed-up | Peak memory (GiB) | Training time (s) |
|---|---|---|---|---|---|---|---|---|
| One GPU | 1 | Trainer `bf16` | 2.1891 | 621,000 | 0.0527 | 1.00 | 11.39 | 528 |
| DDP | 2 | Trainer `bf16` | 2.1884 | 997,000 | 0.0329 | 1.60 | 5.86 | 330 |
| DDP | 4 | Trainer `bf16` | 2.1878 | 1,486,000 | 0.0222 | 2.38 | 3.07 | 223 |
| AutoTP, vocabulary split | 2 | DeepSpeed `torch_autocast` | 2.1888 | 820,000 | 0.0400 | 1.32 | 5.88 | 401 |
| AutoTP, vocabulary split | 4 | DeepSpeed `torch_autocast` | 2.1880 | 1,283,000 | 0.0255 | 2.06 | 3.07 | 258 |
| AutoTP, no vocabulary split | 2 | DeepSpeed `torch_autocast` | 2.1900 | 651,000 | 0.0503 | 1.05 | 11.32 | 510 |
| AutoTP, no vocabulary split | 4 | DeepSpeed `torch_autocast` | 2.1898 | 652,000 | 0.0503 | 1.05 | 11.26 | 506 |
| ZeRO-1 | 2 | DeepSpeed `torch_autocast` | 2.1889 | 1,104,000 | 0.0297 | 1.78 | 5.78 | 298 |
| One GPU, `torch_compile` | 1 | Trainer `bf16` | 2.1898 | 1,076,000 | 0.0305 | 1.73 | 5.98 | 313 |
| DDP, `torch_compile` | 2 | Trainer `bf16` | 2.1894 | 1,491,000 | 0.0220 | 2.40 | 4.96 | 239 |
| DDP, `torch_compile` | 4 | Trainer `bf16` | 2.1877 | 1,888,000 | 0.0175 | 3.02 | 2.62 | 195 |

Every dev CE is within 0.002 of the one-GPU run (and within 0.004 of 2.1868, the same recipe trained with the first version of staticlm), so splitting the batch or the layers did not change the result.

### Precision of these runs

Every run kept the weights, the static table and the optimizer state in float32 and ran the matrix products in bfloat16 under `torch.autocast`. None used DeepSpeed's own `bf16` mode. The runs reached autocast by two switches:

- **Trainer `bf16`** (one GPU and DDP rows): `bf16: true` from `config/train/distributed.yaml`. DDP all-reduces float32 gradients.
- **DeepSpeed `torch_autocast`** (AutoTP and ZeRO-1 rows): `--bf16 False` with `"bf16": {"enabled": false}` and `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}` in the DeepSpeed config, which the example configs used when these runs were made (see [DeepSpeed](#deepspeed)). Under ZeRO, DeepSpeed 0.20.2 then reduces the gradients of `nn.Linear` weights in bfloat16. AutoTP as run here exchanges no gradients, because every rank reads the same batch.

So both groups run the forward and backward passes under the same autocast setting, but a row of one group differs from a row of the other in two more ways than the split: the engine that runs the step (DeepSpeed or the Trainer's DDP) and, for ZeRO-1 against DDP, the precision of the gradient exchange. Compare within a group to see the effect of the split alone; a gap between groups may come from any of the three.

### Where one step goes

One GPU, the same model and batch under bfloat16 autocast, timed with CUDA events over 200 steps after 50 warm-up steps, without overlap (milliseconds per step):

| Part | 1 layer, hidden 256 | 8 layers, hidden 256 | 8 layers, hidden 1024 |
|---|---|---|---|
| Data (waiting for the next batch) | 0.5 | 0.5 | 0.5 |
| Forward, embeddings and Transformer | 1.9 | 9.3 | 46.2 |
| Forward, output layer and loss | 17.3 | 17.2 | 22.4 |
| Backward, output layer and loss | 23.4 | 23.4 | 34.0 |
| Backward, the rest | 3.5 | 23.6 | 112.5 |
| Optimizer (clipping and AdamW) | 0.6 | 0.7 | 4.9 |
| Total, without data | 46.8 | 74.3 | 220.0 |

With one layer, the output layer (29,528 classes for 32,768 positions) and its loss take 87% of the step. Data loading is not the limit.

### Deeper and wider models

1,000 steps, speed only (s/step, speed-up over one GPU of the same model). The one-GPU and DDP columns use the Trainer's `bf16`, the AutoTP columns DeepSpeed's `torch_autocast`, as in the table above:

| Model | One GPU | DDP 2 | DDP 4 | AutoTP 2, vocab | AutoTP 4, vocab | AutoTP 2, no vocab | AutoTP 4, no vocab |
|---|---|---|---|---|---|---|---|
| 8 layers, hidden 256, 4 heads | 0.0821 | 0.0607 (1.35) | 0.0522 (1.57) | 0.0750 (1.09) | 0.0602 (1.36) | 0.0857 (0.96) | 0.0806 (1.02) |
| 8 layers, hidden 1024, 16 heads | 0.2264 | 0.1300 (1.74) | 0.0797 (2.84) | 0.2006 (1.13) | 0.1435 (1.58) | 0.2130 (1.06) | 0.1769 (1.28) |

DDP stays ahead. AutoTP gains more as the layers get wider, but at hidden 1024 it is still well behind DDP. No DeepSpeed data-parallel run was made at these sizes, so these gaps also include the engine difference.

### Why some configurations did not speed up

- **AutoTP without the vocabulary split** (measured: 1.05 times on both 2 and 4 GPUs, and the same peak memory as one GPU). Every rank computes the whole output layer and loss for the whole batch, which is most of the step, so splitting the Transformer layer saves little.
- **AutoTP with the vocabulary split, behind DDP** (inferred from the step breakdown, not profiled under AutoTP). Every AutoTP rank still runs the embeddings, conditioning and LayerNorms for the whole batch, and each split layer and the vocabulary-parallel loss add an all-reduce of activations in the forward and backward passes. DDP splits all of the work and communicates once per step. AutoTP is also behind ZeRO-1, which runs on the same engine with the same precision settings (2 GPUs: 0.0400 against 0.0297 s/step), so on 2 GPUs the engine alone does not explain the gap. On 4 GPUs and for the deeper models, AutoTP was compared only with the Trainer's DDP.
- **DDP below linear** (2.38 times on 4 GPUs; cause not measured). A guess: costs that do not shrink with the per-GPU batch, such as the Trainer's per-step overhead (the bare loop above takes 46.8 ms against the Trainer's 52.7 ms) and the gradient all-reduce.
- **ZeRO-1 ahead of DDP** (measured once, 0.0297 against 0.0329 s/step; cause not measured). This comparison is confounded: the two runs differ in the engine and in the gradient precision as well as in sharding the optimizer state. A guess: the bfloat16 gradient reduction (half the bytes of DDP's float32 all-reduce) and each rank updating only its half of the optimizer state.
- **torch.compile** (measured: 1.73 times, peak memory 11.39 to 5.98 GiB). The likely reason (inferred): compilation fuses the float32 cast of the logits with the cross-entropy, so the float32 copy of the 32,768 x 29,528 logits is not written to memory, and that part dominates the step.

Not measured: AutoTP against data parallelism on the same engine with 4 GPUs and with the deeper models (for example ZeRO-1 with the same `torch_autocast` config), and DDP against ZeRO-1 with the same gradient precision.

## Constraints

- AutoTP gives each rank whole attention heads: `num_attention_heads` must be divisible by `autotp_size` (an error otherwise), so 4 heads allow at most 4 ranks.
- AutoTP needs Transformer layers. The `gru` and `lstm` backbones and `num_hidden_layers: 0` are errors.
- AutoTP needs `zero_optimization.stage3_gather_16bit_weights_on_model_save: true`, without which the Trainer saves no model weights (an error otherwise). The saved `final/` model is whole and loads on one GPU.
- The Trainer's AutoTP makes one tensor-parallel group of all processes and hands every process the same batch, so AutoTP cannot be combined with data parallelism here. `autotp_size` must equal the number of processes (an error otherwise; `config/train/ds_config/ds_zero0_tp.json` is for 2 GPUs). DeepSpeed advises against resuming a DeepSpeed checkpoint with a different `autotp_size` or number of GPUs; resume with the same layout.
- staticlm's `num_input_tokens_seen`, `tokens_per_second` and `samples_per_second` count the shared batch of the AutoTP ranks once. With `include_num_input_tokens_seen` on, the Trainer's `num_input_tokens_seen` and `train_tokens_per_second` count each rank's copy of the batch, so they are `autotp_size` times too large (see [records.md](records.md#token-counts)).
- The DeepSpeed tests (`tests/staticlm/train/test_deepspeed.py`) need Linux, two CUDA GPUs and the extra; elsewhere they are skipped. Run them on a GPU node.

## The libraries' part and staticlm's

| Part | Where |
|---|---|
| Process launch, DDP, gradient all-reduce | `torchrun` / `accelerate launch`, the Trainer |
| Tokenizing once per node, splitting the blocks over ranks | transformers (`main_process_first`), accelerate (sampler sharding; `DataLoaderDispatcher` or `IterableDatasetShard` with `streaming`) |
| ZeRO, AutoTP, vocabulary-parallel loss, gathering weights on save | DeepSpeed through `TrainingArguments.deepspeed` |
| Compilation | the Trainer's `torch_compile` |
| `global_batch_size` | staticlm: the Trainer has no global batch setting |
| Rejecting DeepSpeed `optimizer` / `scheduler` sections, AutoTP on models it cannot split, missing DeepSpeed | staticlm: these would otherwise be silently ignored or fail late |
| Throughput metrics that count AutoTP ranks once | staticlm: the Trainer's token count adds every rank |
