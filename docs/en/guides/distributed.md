# Distributed training

staticlm trains on several GPUs through the Trainer and its integrations. DDP comes from `torchrun` or `accelerate launch`, DeepSpeed ZeRO from `TrainingArguments.deepspeed`, and compilation from `torch_compile`. staticlm adds no distributed code of its own. It adds the `global_batch_size` key and checks that reject settings which would silently change a run. staticlm refuses DeepSpeed AutoTP tensor parallelism (`tensor_parallel.autotp_size` other than 1), which has not been checked with its models; the research code uses it, see [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#deepspeed-autotp).

## Keep the batch, add GPUs

Past the critical batch size, a larger batch no longer buys fewer steps. To train faster without growing the batch, fix the blocks per optimizer step over all processes and let each GPU take a share:

```yaml
global_batch_size: 1024          # in place of per_device_train_batch_size
gradient_accumulation_steps: 1
```

staticlm sets `per_device_train_batch_size = global_batch_size / (data-parallel processes x gradient_accumulation_steps)`: 1,024 on one GPU, 512 on two, 256 on four. A value that does not divide is an error, and so is setting `per_device_train_batch_size` as well (leave it at its default, 8). `examples/config/train/lm_static_distributed.yaml` is `lm_static.yaml` with `global_batch_size: 64`.

The data-parallel processes are the processes that read different batches. staticlm reads the count from `WORLD_SIZE`, which `torchrun`, `accelerate launch` and the `deepspeed` launcher set in every process; a plain `staticlm train` run is one process. After building the Trainer, staticlm checks that the Trainer's own total batch (`get_total_train_batch_size`) equals `global_batch_size`; one process that sees several GPUs (the Trainer then wraps the model in `nn.DataParallel`) fails this check.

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

Either way every rank gets different blocks and no block goes to two ranks; a test runs two processes and checks this against a one-process run, and checks that the loss history matches it. `examples/config/train/lm_static_distributed.yaml` sets `dispatch_batches: false` because it was faster in every paired run of the ReScan decoder's recipe with the endless window stream that staticlm read before the `datasets` pipeline, an iterable dataset like `streaming` (DDP, 1,000 steps, 4 repeats each, alternating). For a map-style dataset `false` is accelerate's default:

| GPUs | `true` (rank 0 reads), s/step | `false` (every rank reads), s/step |
|---|---|---|
| 2 | 0.0333, 0.0342, 0.0355, 0.0352 (mean 0.0346) | 0.0320, 0.0322, 0.0324, 0.0339 (mean 0.0326) |
| 4 | 0.0215, 0.0240, 0.0231, 0.0228 (mean 0.0228) | 0.0208, 0.0216, 0.0224, 0.0224 (mean 0.0218) |

Reading the windows cost little either way (0.5 ms per step on one GPU, done by the data loader workers). The likely cost of `true` (inferred, not profiled) is that every step waits for rank 0 to send the batch layout (`broadcast_object_list`) and then the batch itself. An earlier 200-step smoke run on 2 GPUs showed the opposite order (0.0332 against 0.0346 s/step, three logging intervals), so the gap is small. The 10,000-step DDP runs measured with the ReScan decoder ([research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#measurements)) used `true`, accelerate's default.

## DDP or ZeRO

| | What is split | Use when |
|---|---|---|
| DDP | The batch. Every GPU holds the whole model and optimizer state | The model fits on one GPU. The default choice |
| DeepSpeed ZeRO-1 / 2 | The batch, plus the optimizer state (1) and the gradients (2) | The optimizer state does not fit |

With the ReScan decoder, splitting the batch was faster than splitting the layers with DeepSpeed AutoTP in every comparison measured, and the fastest configuration was DDP with `torch_compile` (3.0 times one GPU on 4 GPUs; see [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#measurements)).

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

- **Precision.** The example configs set `"fp16": {"enabled": "auto"}` and `"bf16": {"enabled": "auto"}`, so DeepSpeed follows `fp16` and `bf16`. With `bf16: true`, DeepSpeed's `bf16` mode casts the whole model to bfloat16, the static table included; the Trainer's own `bf16: true` without DeepSpeed keeps the weights and the table in float32 and only runs the matrix products in bfloat16. To get that behaviour under DeepSpeed, set `bf16: false` and replace the two entries with `"bf16": {"enabled": false}` and `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}`. The measurements in [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#measurements) were taken with that autocast setting; the `"auto"` configs have not been measured.
- **Optimizer and schedule stay the Trainer's.** A config with an `optimizer` or `scheduler` section is an error: DeepSpeed would build its own and ignore `optim` and `lr_scheduler_type`. Batch sizes and clipping are `"auto"`, so the Trainer fills them in.
- **Without DeepSpeed installed**, a `deepspeed` setting is an error that names the extra.
- **Pass the config with `deepspeed`.** Choosing DeepSpeed through accelerate (`accelerate config`, `accelerate launch --use_deepspeed`) is an error, because the Trainer then never sees the config and none of these checks run.

## torch.compile

`torch_compile: true` is the Trainer's option: it compiles the model with `torch.compile` before training. The first steps are slower while it compiles. On one GPU it made the ReScan decoder's default recipe 1.73 times faster and halved the peak memory ([research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#measurements)).

## Constraints

- The DeepSpeed tests (`tests/cli/test_deepspeed.py`) need Linux, two CUDA GPUs and the extra; elsewhere they are skipped. Run them on a GPU node.

## The libraries' part and staticlm's

| Part | Where |
|---|---|
| Process launch, DDP, gradient all-reduce | `torchrun` / `accelerate launch`, the Trainer |
| Tokenizing once per node, splitting the blocks over ranks | transformers (`main_process_first`), accelerate (sampler sharding; `DataLoaderDispatcher` or `IterableDatasetShard` with `streaming`) |
| ZeRO, gathering weights on save | DeepSpeed through `TrainingArguments.deepspeed` |
| Compilation | the Trainer's `torch_compile` |
| `global_batch_size` | staticlm: the Trainer has no global batch setting |
| Rejecting DeepSpeed `optimizer` / `scheduler` sections, missing DeepSpeed | staticlm: these would otherwise be silently ignored or fail late |
| Throughput metrics that count the tensor-parallel ranks of one batch once | staticlm: the Trainer's token count adds every rank |
