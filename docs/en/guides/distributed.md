# Distributed training

StaticLM trains on several GPUs through the Trainer and its integrations. DDP comes from `torchrun` or `accelerate launch`, DeepSpeed ZeRO from `TrainingArguments.deepspeed`, and compilation from `torch_compile`. Tensor parallelism comes from transformers' tensor-parallel plans, with `parallelism_config.tp_size` (see [Tensor parallelism](#tensor-parallelism)). StaticLM adds the `global_batch_size` key, the plans of its models, and checks that reject settings which would silently change a run. StaticLM refuses DeepSpeed AutoTP (`tensor_parallel.autotp_size` other than 1); the research code uses it, see [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#deepspeed-autotp).

## Keep the batch, add GPUs

Past the critical batch size, a larger batch no longer buys fewer steps. To train faster without growing the batch, fix the blocks per optimizer step over all processes and let each GPU take a share:

```yaml
global_batch_size: 1024          # in place of per_device_train_batch_size
gradient_accumulation_steps: 1
```

StaticLM sets `per_device_train_batch_size = global_batch_size / (data-parallel processes x gradient_accumulation_steps)`: 1,024 on one GPU, 512 on two, 256 on four. A value that does not divide is an error, and so is setting `per_device_train_batch_size` as well (leave it at its default, 8). `examples/config/train/lm_static_distributed.yaml` is `lm_static.yaml` with `global_batch_size: 64`.

The data-parallel processes are the processes that read different batches. StaticLM reads the count from `WORLD_SIZE`, which `torchrun`, `accelerate launch` and the `deepspeed` launcher set in every process; a plain `staticlm train` run is one process. After building the Trainer, StaticLM checks that the Trainer's own total batch (`get_total_train_batch_size`) equals `global_batch_size`; one process that sees several GPUs (the Trainer then wraps the model in `nn.DataParallel`) fails this check.

Tokens per optimizer step = `global_batch_size x block_size` = 32,768 with the shipped configs, on any number of GPUs.

## Launching

One process per GPU:

```bash
torchrun --standalone --nproc_per_node=4 --no-python staticlm train examples/config/train/lm_static_distributed.yaml
accelerate launch --num_processes=4 --no_python staticlm train examples/config/train/lm_static_distributed.yaml
```

`--no-python` (`--no_python` for accelerate) runs the `staticlm train` command itself instead of a Python script.

## Data loading

Rank 0 tokenizes the text into the `datasets` cache first (`main_process_first`), and the other ranks of the node then read the cache, so every rank holds the same blocks (see [training.md](training.md#data)). The training set is a map-style dataset: accelerate shards one seeded shuffle of the blocks, so each rank reads its own share of every batch. With `streaming: true` it is one iterable stream instead, and accelerate offers two ways to hand it to several processes, chosen with `accelerator_config.dispatch_batches`:

- `true` (accelerate's default for an iterable dataset): rank 0 reads the blocks of every rank and sends each rank its slice.
- `false`: every rank reads the whole stream through `IterableDatasetShard` and keeps only its slice.

Either way every rank gets different blocks and no block goes to two ranks; a test runs two processes and checks this against a one-process run, and checks that the loss history matches it. For a map-style dataset `false` is accelerate's default. `examples/config/train/lm_static_distributed.yaml` sets `dispatch_batches: false` for streaming too: with a stream, `false` was the faster of the two in paired runs of the research ReScan decoder, by 4 to 6 percent of the step time, and an earlier short run showed the opposite order (the runs and their conditions are in [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#dispatch_batches-with-a-stream)).

## DDP or ZeRO

| | What is split | Use when |
|---|---|---|
| DDP | The batch. Every GPU holds the whole model and optimizer state | The model fits on one GPU. The default choice |
| DeepSpeed ZeRO-1 / 2 | The batch, plus the optimizer state (1) and the gradients (2) | The optimizer state does not fit |

This repository has no speed measurements of StaticLM's own models on several GPUs. The multi-GPU runs it has were made with the research ReScan decoder, whose step is dominated by its output layer; they compare DDP, ZeRO-1, AutoTP and `torch_compile` under stated conditions in [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#measurements). Measure your own model before you choose.

## Tensor parallelism

DDP gets faster at a fixed global batch only while each GPU's share of the batch keeps it busy. Tensor parallelism splits each layer instead: the processes of a group read the same batch, and each computes a slice of every attention and feed-forward layer. Set the Trainer's `parallelism_config` (accelerate's `ParallelismConfig`) with `tp_size` equal to the number of processes:

```yaml
parallelism_config:
  tp_size: 2
global_batch_size: 64
```

```bash
torchrun --standalone --nproc_per_node=2 --no-python staticlm train path/to/tensor_parallel.yaml
```

`staticlm.tensor_parallel.shard_model` splits the model after it is built, with the plans in `BODY_PLANS`:

| Part | Split |
|---|---|
| Attention (`llama`, `lfm2`) | query, key and value projections by head, output projection by input; `lfm2`'s per-head query and key norms stay whole, their gradient summed over the group |
| Feed-forward | gate and up projections by column, down projection by row |
| `lfm2` short convolution | the B, C and x parts of its input projection and the convolution's channels, output projection by row |
| `learned` output layer and its loss | by vocabulary; the loss reduces the softmax over the slices without gathering the logits |
| Everything else (input layer, norms, rotary tables, other output layers) | whole on every process |

The run equals a run on one process at the same `global_batch_size`, up to rounding: a test trains both body types, with a split and an unsplit output layer, gradient accumulation, clipping and evaluation, on two CPU processes and one, and compares the losses, the gradient norms, the optimizer statistics, the token count and the saved weights. The saved model is whole and loads on one process.

Constraints (each an error otherwise):

- The model is a `StaticLMForCausalLM` with a `llama` or `lfm2` Transformer; attention heads and key/value heads (and for `lfm2` the hidden size) divisible by `tp_size`.
- `tp_size` equals the number of processes: one group reads one batch, and data parallelism beside it is not supported. `dp_replicate_size`, `dp_shard_size`, `cp_size` and `sp_size` stay 1.
- Not with `use_muon` (Muon orthogonalizes whole weight matrices), `deepspeed` or `torch_compile` (not checked with the split model); accelerate 1.12 or later.
- No resuming: transformers saves the split weights but cannot load them back into a split model. Set `save_strategy: 'no'`, or `save_only_model: true` for checkpoints of the weights alone; `resume_from_checkpoint` is refused.
- `vocab_size` large enough that every process holds rows of a `learned` output layer.
- Training only: the split model returns each process's slice of the logits, so generate and score with the saved model.

accelerate takes a `parallelism_config` only on GPUs; on CPU processes it is an error from accelerate.

On GPUs it has been measured at 2 processes only, on one node of two NVIDIA RTX PRO 6000 Blackwell GPUs with an `lfm2` body of width 384 and 6 layers. With a global batch of 128 blocks of 512 tokens, bf16, 120 steps and two rounds, tensor parallelism trained 0.25M tokens per second, 0.77 times one GPU, and DDP trained 0.65M, 2.0 times one GPU; none of these three runs was compiled. DDP with `torch_compile` trained 1.12M, but a compiled single GPU was not measured, so that rate does not say how DDP scales. At this size DDP is the faster choice. The comparison at 4 processes and at the largest sizes waits for free GPUs. In float32 (TF32 off, global batch 64, 200 steps), the loss followed the one-GPU run. For the `lfm2` body it stayed within a relative 1.3e-5 at every step, with a dev loss of 5.68111 against 5.68119. For a Llama body of the same width and depth it agreed within 3e-7 for 30 steps. After that the two runs drifted apart by up to 2.4e-3 at steps where the gradient norm jumped, with a dev loss of 6.21822 against 6.22266. This drift is attributed to rounding amplified at those steps, not shown: the same setting was not rerun on one GPU.

## DeepSpeed

Install the extra (Linux with CUDA; DeepSpeed does not install on macOS):

```bash
pip install 'staticlm[distributed]'
```

Pass a config with `deepspeed`. The examples in `examples/config/train/ds_config/` are `ds_zero1.json` and `ds_zero2.json`:

```bash
torchrun --standalone --nproc_per_node=2 --no-python staticlm train examples/config/train/lm_static_distributed.yaml \
    --deepspeed examples/config/train/ds_config/ds_zero1.json
```

- **Precision.** The example configs set `"fp16": {"enabled": "auto"}` and `"bf16": {"enabled": "auto"}`, so DeepSpeed follows `fp16` and `bf16`. With `bf16: true`, DeepSpeed's `bf16` mode casts the whole model to bfloat16, the static table included; the Trainer's own `bf16: true` without DeepSpeed keeps the weights and the table in float32 and only runs the matrix products in bfloat16. To get that behaviour under DeepSpeed, set `bf16: false` and replace the two entries with `"bf16": {"enabled": false}` and `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}`. The `"auto"` configs have not been timed.
- **Optimizer and schedule stay the Trainer's.** A config with an `optimizer` or `scheduler` section is an error: DeepSpeed would build its own and ignore `optim` and `lr_scheduler_type`. Batch sizes and clipping are `"auto"`, so the Trainer fills them in.
- **Without DeepSpeed installed**, a `deepspeed` setting is an error that names the extra.
- **Pass the config with `deepspeed`.** Choosing DeepSpeed through accelerate (`accelerate config`, `accelerate launch --use_deepspeed`) is an error, because the Trainer then never sees the config and none of these checks run.

## torch.compile

`torch_compile: true` is the Trainer's option: it compiles the model with `torch.compile` before training. The first steps are slower while it compiles. How much it gains afterwards depends on the model; the repository's measurements of it were made with the research ReScan decoder on 1, 2 and 4 GPUs, in [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#measurements).

## Constraints

- The DeepSpeed tests (`tests/cli/test_deepspeed.py`) need Linux, two CUDA GPUs and the extra; elsewhere they are skipped. Run them on a GPU node.

## The libraries' part and StaticLM's

| Part | Where |
|---|---|
| Process launch, DDP, gradient all-reduce | `torchrun` / `accelerate launch`, the Trainer |
| Tokenizing once per node, splitting the blocks over ranks | transformers (`main_process_first`), accelerate (sampler sharding; `DataLoaderDispatcher` or `IterableDatasetShard` with `streaming`) |
| ZeRO, gathering weights on save | DeepSpeed through `TrainingArguments.deepspeed` |
| Compilation | the Trainer's `torch_compile` |
| `global_batch_size` | StaticLM: the Trainer has no global batch setting |
| Tensor-parallel layers and the device mesh | transformers' tensor-parallel plans and styles, accelerate's `ParallelismConfig` |
| The plans of the `llama` and `lfm2` bodies, the vocabulary-parallel loss, evaluating once per group | StaticLM (`staticlm.tensor_parallel`, `StaticLMTrainer.evaluation_loop`): transformers' plan for `lfm2` splits only the token table, and accelerate's `gather_for_metrics` would count each block once per process of a group |
| Rejecting DeepSpeed `optimizer` / `scheduler` sections, missing DeepSpeed | StaticLM: these would otherwise be silently ignored or fail late |
| Throughput metrics that count the tensor-parallel ranks of one batch once | StaticLM: the Trainer's token count adds every rank |
