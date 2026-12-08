# Distributed training

StaticLMs runs multi-GPU training through the Hugging Face Trainer and its integrations: `torchrun` or `accelerate launch` for DDP, `TrainingArguments.deepspeed` for DeepSpeed ZeRO, `torch_compile` for model compilation, and `parallelism_config.tp_size` for tensor parallelism (see [Tensor parallelism](#tensor-parallelism)). StaticLMs adds the `global_batch_size` option, tensor-parallel sharding plans for its models, and startup checks that reject misconfigurations before training begins. StaticLMs rejects DeepSpeed AutoTP (`tensor_parallel.autotp_size` other than 1); only the experimental models in `research/` use AutoTP (see [research/README.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README.md#deepspeed-autotp)).

## Keep the batch, add GPUs

Past the critical batch size, increasing the batch size no longer reduces the number of steps needed to converge. To train faster with more GPUs while keeping a fixed batch size, set the total blocks per optimizer step across all processes and let each GPU take an equal share:

```yaml
global_batch_size: 1024          # in place of per_device_train_batch_size
gradient_accumulation_steps: 1
```

StaticLMs computes `per_device_train_batch_size = global_batch_size / (data-parallel processes x gradient_accumulation_steps)`: 1,024 on one GPU, 512 on two, and 256 on four. StaticLMs raises an error if `global_batch_size` is not divisible by `data-parallel processes x gradient_accumulation_steps`, or if you also set `per_device_train_batch_size`. The CLI rejects the two together even when `per_device_train_batch_size` is 8; in Python, `StaticLMTrainingArguments` rejects only a value other than the default 8. `examples/config/train/lm_static_distributed.yaml` uses the same settings as `lm_static.yaml` with `global_batch_size: 64`.

Data-parallel processes are processes that read distinct batches. StaticLMs reads the process count from `WORLD_SIZE`, which `torchrun`, `accelerate launch`, and the `deepspeed` launcher set in every process; running `staticlms train` without a launcher uses one process. After building the Trainer, StaticLMs verifies that the Trainer's total batch (`get_total_train_batch_size`) matches `global_batch_size`. Running a single process when multiple GPUs are visible causes the Trainer to wrap the model in `nn.DataParallel` and fails this check.

Each optimizer step processes `global_batch_size x block_size` tokens (32,768 tokens in the shipped configs), regardless of the GPU count.

## Launching

Launch one process per GPU:

```bash
torchrun --standalone --nproc_per_node=4 --no-python staticlms train examples/config/train/lm_static_distributed.yaml
accelerate launch --num_processes=4 --no_python staticlms train examples/config/train/lm_static_distributed.yaml
```

`--no-python` (`--no_python` for `accelerate`) executes the `staticlms train` CLI binary rather than a Python script file.

## Data loading

Rank 0 tokenizes the text into the `datasets` cache first (`main_process_first`), and the remaining ranks on the node then open the cached dataset so every rank sees the same blocks (see [training.md](training.md#data)). By default, the training set is a map-style dataset: `accelerate` shards a single seeded shuffle of the blocks across ranks so each rank reads its own slice of every batch. With `streaming: true`, the dataset becomes an iterable stream, and `accelerator_config.dispatch_batches` selects between two distribution modes in `accelerate`:

- `true` (`accelerate`'s default for iterable datasets): rank 0 reads blocks for all ranks and dispatches each rank's slice.
- `false`: every rank reads the full stream via `IterableDatasetShard` and keeps only its assigned slice.

Under both modes, ranks receive disjoint blocks with no duplicates; a two-process test verifies block assignment and loss parity against a single-process run. For map-style datasets, `accelerate` defaults to `false`. `examples/config/train/lm_static_distributed.yaml` sets `dispatch_batches: false` for streaming as well: in paired multi-GPU runs of the experimental ReScan decoder in `research/`, `false` reduced step time by 4% to 6%, although an earlier shorter run favored `true` (see [research/README.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README.md#dispatch_batches-with-a-stream) for run conditions).

## DDP or ZeRO

| Mode | Sharded across GPUs | Recommended when |
|---|---|---|
| DDP | Batch only; each GPU holds a full copy of the model and optimizer state | The model and optimizer fit on one GPU (default choice) |
| DeepSpeed ZeRO-1 / 2 | Batch plus optimizer state (ZeRO-1) and gradients (ZeRO-2) | Optimizer state exceeds single-GPU memory |

This repository does not include multi-GPU speed benchmarks for StaticLMs' own `static_lm` models. Existing multi-GPU benchmarks in [research/README.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README.md#measurements) measured the experimental ReScan decoder in `research/`, where the output layer dominates step time, comparing DDP, ZeRO-1, AutoTP, and `torch_compile`. Benchmark your own model on your hardware before choosing.

## Tensor parallelism

At a fixed `global_batch_size`, adding DDP ranks stops speeding up training once the per-GPU micro-batch becomes too small to saturate each GPU. Tensor parallelism shards individual layers instead: all processes in a tensor-parallel group read the same batch, and each computes a slice of every attention and feed-forward layer. Configure `parallelism_config` (`accelerate`'s `ParallelismConfig`) with `tp_size` equal to the process count:

```yaml
parallelism_config:
  tp_size: 2
global_batch_size: 64
```

```bash
torchrun --standalone --nproc_per_node=2 --no-python staticlms train path/to/tensor_parallel.yaml
```

After building the model, `staticlms.tensor_parallel.shard_model` partitions layers according to `BODY_PLANS`:

| Component | Sharding scheme |
|---|---|
| Attention (`llama`, `lfm2`) | Query, key, and value projections split by head; output projection split by input dimension; `lfm2` per-head query/key norms stay unsharded with gradients summed across the group |
| Feed-forward | Gate and up projections split by column; down projection split by row |
| `lfm2` short convolution | B, C, and x slices of the input projection plus convolution channels; output projection split by row |
| `learned` output layer and loss | Split across vocabulary; the loss computes vocabulary-parallel softmax across slices without gathering full logits |
| Remaining modules (input layer, norms, rotary tables, other output modes) | Replicated in full on every process |

Training matches a single-process run at the same `global_batch_size` up to floating-point rounding. Tests train both `llama` and `lfm2` backbones (with sharded and unsharded output layers, gradient accumulation, gradient clipping, and evaluation) across one and two CPU processes, verifying losses, gradient norms, optimizer statistics, token counts, and saved weights. Saving merges shards into a standard unsharded checkpoint that loads on a single process.

StaticLMs enforces these constraints at startup and raises an error if any is violated:

- Model must be `StaticLMForCausalLM` with a `llama` or `lfm2` Transformer, and attention heads plus key/value heads (and `hidden_size` for `lfm2`) must be divisible by `tp_size`.
- `tp_size` must equal the total process count: a single tensor-parallel group reads one batch, and hybrid data + tensor parallelism is not supported (`dp_replicate_size`, `dp_shard_size`, `cp_size`, and `sp_size` must remain 1).
- Incompatible with `use_muon` (Muon orthogonalizes full weight matrices), `deepspeed`, and `torch_compile` (untested on sharded models). Requires `accelerate` 1.12 or later.
- Checkpoint resumption is unsupported because `transformers` saves sharded weights that it cannot reload into a sharded model. Set `save_strategy: 'no'`, or set `save_only_model: true` to save model weights alone; `resume_from_checkpoint` is rejected.
- For a `learned` output layer, `vocab_size` must be large enough for every process to hold at least one row.
- Training only: forward returns each process's vocabulary slice of logits, so run generation and evaluation on the saved checkpoint from a single process.

`accelerate` accepts `parallelism_config` only on GPUs and raises an error on CPU processes.

GPU benchmarks so far cover two processes on a single node with two NVIDIA RTX PRO 6000 Blackwell GPUs, using a 6-layer `lfm2` backbone of width 384 (global batch of 128 blocks of 512 tokens, bf16, 120 steps, two runs). Without `torch_compile`, tensor parallelism reached 0.25M tokens/s (0.77x single-GPU throughput) while DDP reached 0.65M tokens/s (2.0x single-GPU throughput). DDP with `torch_compile` reached 1.12M tokens/s, though single-GPU compiled throughput was not measured in that test. At this model size DDP is faster; 4-GPU runs and larger models have not been benchmarked yet. In float32 accuracy checks (TF32 disabled, global batch 64, 200 steps), `lfm2` matched single-GPU loss within a relative difference of 1.3e-5 at every step (dev loss 5.68111 vs. 5.68119). A Llama backbone of the same width and depth matched within 3e-7 for the first 30 steps, then diverged by up to 2.4e-3 at steps where the gradient norm spiked (dev loss 6.21822 vs. 6.22266); this drift is likely rounding error amplified at those gradient spikes, though the single-GPU run was not repeated to confirm.

## DeepSpeed

Install the `distributed` extra on Linux with CUDA (DeepSpeed is not available on macOS):

```bash
pip install 'staticlms[distributed]'
```

Pass a DeepSpeed JSON config via `deepspeed`. Sample configs live in `examples/config/train/ds_config/` (`ds_zero1.json` and `ds_zero2.json`):

```bash
torchrun --standalone --nproc_per_node=2 --no-python staticlms train examples/config/train/lm_static_distributed.yaml \
    --deepspeed examples/config/train/ds_config/ds_zero1.json
```

- The sample configs set `"fp16": {"enabled": "auto"}` and `"bf16": {"enabled": "auto"}` so DeepSpeed follows the Trainer's `fp16` and `bf16` flags. With `bf16: true`, DeepSpeed casts the entire model (including the static embedding table) to bfloat16, whereas the Trainer without DeepSpeed keeps weights and the table in float32 and runs matrix multiplications under bfloat16 autocast. To match autocast behavior under DeepSpeed, set `bf16: false` and replace those entries in the DeepSpeed JSON with `"bf16": {"enabled": false}` and `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}`. Throughput under the `"auto"` configs has not been benchmarked.
- StaticLMs rejects any DeepSpeed config containing an `optimizer` or `scheduler` section, because DeepSpeed would instantiate its own optimizer or scheduler and ignore `optim` and `lr_scheduler_type`. Batch sizes and gradient clipping use `"auto"` so the Trainer populates them.
- Passing `deepspeed` when DeepSpeed is not installed raises an error naming the `distributed` extra.
- Enabling DeepSpeed through `accelerate` (`accelerate config` or `accelerate launch --use_deepspeed`) is rejected because the Trainer cannot inspect the DeepSpeed config or run the validation checks above. Pass the config via `deepspeed` instead.

## torch.compile

Setting `torch_compile: true` compiles the model with `torch.compile` through the Trainer before step 1. Initial steps take longer while PyTorch compiles graphs, and steady-state speedup depends on the model architecture; multi-GPU `torch_compile` measurements on 1, 2, and 4 GPUs for the experimental ReScan decoder are documented in [research/README.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README.md#measurements).

## Constraints

- Running the DeepSpeed test suite (`tests/cli/test_deepspeed.py`) requires Linux, at least two CUDA GPUs, and `staticlms[distributed]`; on other machines pytest skips those tests.

## Division of work between libraries and StaticLMs

| Responsibility | Handled by |
|---|---|
| Process launch, DDP, gradient all-reduce | `torchrun` / `accelerate launch`, Trainer |
| Single-process tokenization per node and rank sharding | `transformers` (`main_process_first`), `accelerate` (sampler sharding; `DataLoaderDispatcher` or `IterableDatasetShard` for `streaming`) |
| ZeRO sharding and weight gathering on save | DeepSpeed via `TrainingArguments.deepspeed` |
| Graph compilation | Trainer (`torch_compile`) |
| `global_batch_size` calculation and validation | StaticLMs (the Trainer has no global batch option) |
| Tensor-parallel layer primitives and device mesh | `transformers` tensor-parallel plans/styles and `accelerate`'s `ParallelismConfig` |
| `llama` and `lfm2` sharding plans, vocab-parallel loss, deduplicated group evaluation | StaticLMs (`staticlms.tensor_parallel`, `StaticLMTrainer.evaluation_loop`): `transformers` only shards the token table for `lfm2`, and `accelerate`'s `gather_for_metrics` would otherwise count each block once per rank in a TP group |
| Rejecting DeepSpeed `optimizer` / `scheduler` sections and missing DeepSpeed | StaticLMs (prevents ignored flags or late runtime failures) |
| Counting shared tensor-parallel batches once in throughput metrics | StaticLMs (the Trainer's default token counter sums across all ranks) |
