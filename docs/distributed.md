# Distributed training

rescan trains on several GPUs through the Trainer and its integrations. DDP comes from `torchrun` or `accelerate launch`, DeepSpeed ZeRO and AutoTP tensor parallelism from `TrainingArguments.deepspeed`, and compilation from `torch_compile`. rescan adds no distributed code of its own. It adds the `global_batch_size` key, checks that reject settings which would silently change a run, and a decoder whose layers AutoTP can split.

## Keep the batch, add GPUs

Past the critical batch size, a larger batch no longer buys fewer steps. To train faster without growing the batch, fix the windows per optimizer step over all processes and let each GPU take a share:

```yaml
training:
  global_batch_size: 1024          # in place of per_device_train_batch_size
  gradient_accumulation_steps: 1
```

rescan sets `per_device_train_batch_size = global_batch_size / (data-parallel processes x gradient_accumulation_steps)`: 1,024 on one GPU, 512 on two, 256 on four. A value that does not divide is an error, and so is setting `per_device_train_batch_size` as well (on the command line, add `--training.per_device_train_batch_size=None` to override a config that sets it). `config/train/distributed.yaml` is the default recipe with `global_batch_size: 1024`.

The data-parallel processes are the processes that read different batches. rescan reads the count from `WORLD_SIZE`, which `torchrun`, `accelerate launch` and the `deepspeed` launcher set in every process; a plain `rescan-train` run is one process. Under AutoTP the ranks of one tensor-parallel group read the same batch, and the Trainer makes one group of all processes, so the count is 1 (`autotp_size` must equal `WORLD_SIZE`). After building the Trainer, rescan checks that the Trainer's own total batch (`get_total_train_batch_size`) equals `global_batch_size`; one process that sees several GPUs (the Trainer then wraps the model in `nn.DataParallel`) fails this check.

Tokens per optimizer step = `global_batch_size x max_positions` = 32,768 with the shipped configs, on any number of GPUs.

## Launching

One process per GPU:

```bash
torchrun --standalone --nproc_per_node=4 scripts/train/train.py config/train/distributed.yaml
accelerate launch --num_processes=4 scripts/train/train.py config/train/distributed.yaml
```

On Slurm, `scripts/slurm/train_eval_multi_gpu.sbatch` starts `torchrun` with one process per GPU of the allocation and then scores the model. Request GPUs of one type on one node:

```bash
sbatch --gres=gpu:a100:4 --export=ALL,RESCAN_ROOT=$PWD,DATA_DIR=/path/to/data,CONFIG=config/train/distributed.yaml,NAME=ddp4 \
    code/scripts/slurm/train_eval_multi_gpu.sbatch
```

## Data loading

The training set is one endless window stream. accelerate offers two ways to hand it to several processes, chosen with `training.accelerator_config.dispatch_batches`:

- `true` (accelerate's default for an iterable dataset): rank 0 reads the windows of every rank and sends each rank its slice.
- `false`: every rank reads the whole stream through `IterableDatasetShard` and keeps only its slice.

Both give every rank different windows and no window to two ranks; a test runs two processes and checks this against a one-process run, and checks that the loss history matches it. MEASURED_DISPATCH

## DDP, ZeRO or AutoTP

| | What is split | Use when |
|---|---|---|
| DDP | The batch. Every GPU holds the whole model and optimizer state | The model fits on one GPU. The default choice |
| DeepSpeed ZeRO-1 / 2 | The batch, plus the optimizer state (1) and the gradients (2) | The optimizer state does not fit |
| DeepSpeed AutoTP | Each layer's weights. Every GPU of a group reads the same batch | One step is too slow even at a small per-GPU batch and the model is wide enough to split |

MEASURED_CHOICE

## DeepSpeed

Install the extra (Linux with CUDA; DeepSpeed does not install on macOS):

```bash
pip install 'rescan[distributed]'
```

Pass a config with `training.deepspeed`. The examples in `config/deepspeed/` are `zero1.json`, `zero2.json` and `autotp.json`:

```bash
torchrun --standalone --nproc_per_node=2 scripts/train/train.py config/train/distributed.yaml \
    --training.deepspeed=config/deepspeed/zero1.json --training.bf16=False
```

Write `False` with a capital F: the command line reads Python literals, and `false` is a string.

- **Precision.** The example configs set `"bf16": {"enabled": false}` and `"torch_autocast": {"enabled": true, "dtype": "bfloat16"}`, so `training.bf16` must be `False` (the Trainer reports a mismatch otherwise). DeepSpeed's own `bf16` mode casts the whole model to bfloat16, the static table included, and sums the sentence vector in bfloat16. Autocast keeps the weights and the table in float32 and runs the matrix products in bfloat16, as the Trainer does with `bf16: true`.
- **Optimizer and schedule stay the Trainer's.** A config with an `optimizer` or `scheduler` section is an error: DeepSpeed would build its own and ignore `optim`, `lr_scheduler_type`, `custom_lr_scheduler` and `decay_all_parameters`. Batch sizes and clipping are `"auto"`, so the Trainer fills them in.
- **Without DeepSpeed installed**, a `deepspeed` setting is an error that names the extra.
- **Pass the config with `training.deepspeed`.** Choosing DeepSpeed through accelerate (`accelerate config`, `accelerate launch --use_deepspeed`) is an error, because the Trainer then never sees the config and none of these checks run.

### AutoTP

`config/deepspeed/autotp.json` splits each Transformer block over `tensor_parallel.autotp_size` GPUs with `partition_config`:

| Parameter | Split | Effect |
|---|---|---|
| `backbone.layers.*.attn.qkv.weight` | column, `shape: [3, -1]` | Each rank gets the q, k and v rows of whole heads |
| `backbone.layers.*.attn.out.weight` | row | Partial outputs are summed over the group |
| `backbone.layers.*.mlp.0.weight` | column | Each rank gets a slice of the 4H hidden units |
| `backbone.layers.*.mlp.2.weight` | row | Partial outputs are summed over the group |

`vocab_parallel_lm_head: true` splits the output layer over the vocabulary, and the loss is computed from the vocabulary shards (DeepSpeed's distributed cross-entropy) without gathering full logits. `vocab_parallel_embedding: true` does the same for the input token embedding. Without these two flags the output layer and the embeddings stay whole on every rank. Everything else (conditioning, position embeddings, LayerNorms) stays whole.

For this, the decoder follows AutoTP's rules. The output layer is an `nn.Linear` named `lm_head`, and the loss goes through the model's `loss_function` hook, which AutoTP replaces with the vocabulary-parallel loss. The attention takes the head count from the qkv output instead of the input width. The static table is a frozen parameter rather than a buffer, because AutoTP's save (DeepSpeed 0.20.2, `_replace_module_consolidated_state_dict`) gathers parameters only and would leave the table out of the saved model. None of this changes the state dict keys or the numbers: saved models from earlier versions load as before, and `scripts/tools/check_prelim_parity.py` still matches the prototype within 1e-5.

## torch.compile

`training.torch_compile: true` is the Trainer's option: it compiles the model with `torch.compile` before training. The first steps are slower while it compiles. MEASURED_COMPILE

## Measurements

MEASURED_TABLE

## Constraints

- AutoTP gives each rank whole attention heads: `num_heads` must be divisible by `autotp_size` (an error otherwise), so 4 heads allow at most 4 ranks.
- AutoTP needs Transformer layers. The `gru` and `lstm` backbones and `num_layers: 0` are errors.
- AutoTP needs `zero_optimization.stage3_gather_16bit_weights_on_model_save: true`, without which the Trainer saves no model weights (an error otherwise). The saved `final/` model is whole and loads on one GPU.
- The Trainer's AutoTP makes one tensor-parallel group of all processes and hands every process the same batch, so AutoTP cannot be combined with data parallelism here. `autotp_size` must equal the number of processes (an error otherwise; `config/deepspeed/autotp.json` is for 2 GPUs). DeepSpeed advises against resuming a DeepSpeed checkpoint with a different `autotp_size` or number of GPUs; resume with the same layout.
- Under AutoTP, the Trainer's `num_input_tokens_seen` and `train_tokens_per_second` count each rank's copy of the batch, so they are `autotp_size` times too large. rescan's `tokens_per_second` and `samples_per_second` count it once (see [records.md](records.md)).
- The DeepSpeed tests (`tests/rescan/train/test_deepspeed.py`) need Linux, two CUDA GPUs and the extra; elsewhere they are skipped. Run them on a GPU node.

## The libraries' part and rescan's

| Part | Where |
|---|---|
| Process launch, DDP, gradient all-reduce | `torchrun` / `accelerate launch`, the Trainer |
| Splitting the window stream over ranks | accelerate (`DataLoaderDispatcher`, `IterableDatasetShard`) |
| ZeRO, AutoTP, vocabulary-parallel loss, gathering weights on save | DeepSpeed through `TrainingArguments.deepspeed` |
| Compilation | the Trainer's `torch_compile` |
| `global_batch_size` | rescan: the Trainer has no global batch setting |
| Rejecting DeepSpeed `optimizer` / `scheduler` sections, AutoTP on models it cannot split, missing DeepSpeed | rescan: these would otherwise be silently ignored or fail late |
| Throughput metrics that count AutoTP ranks once | rescan: the Trainer's token count adds every rank |
