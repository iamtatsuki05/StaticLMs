"""The grids of the scaling paper (P1) and the fit of its learning rate against model size.

    python -m staticlms_research.scaling grid lr_sweep > p1_lr.yaml        # pilot P1: 5 learning rates per size
    python -m staticlms_research.scaling grid column --budget 0.706 --lr_fit fit.json > p1_d0.706.yaml
    python -m staticlms_research.scaling fit TABLE.csv --budget 0.353 > fit.json
    python -m staticlms_research.scaling grid column --budget 0.706 --lr_fit fit.json --families trained factored \
        --seeds 0 1 2 > p1_controls.yaml                                 # control families (FAMILIES)
    python -m staticlms_research.scaling grid ablation --lr_fit fit.json --seeds 0 1 2 > p1_ablation.yaml
    python -m staticlms_research.scaling grid objective --seeds 0 1 2 > p1_objectives.yaml   # next-chunk loss, MEAP
    python -m staticlms_research.scaling grid canary --families trained tied > canary.yaml   # 300 steps at S2
    python -m staticlms_research.scaling grid flagship --lr_fit fit.json --families twin --sizes S2 --gpus 1 > flag.yaml

The rules come from the P1 design (sections 2.1-2.5), with the decisions taken since: eight bodies with head
dimension 64 and d_model / n_layer = 64, the lfm2 body (decided 2026-12-03; the Llama body is an ablation); seven data
budgets, 1/8 to 8 FineWeb files, the first blocks of the token block directories in file order, so that a smaller
budget is the start of a larger one; batch 128 x 512 (S4-S7 as 64 x 2); the schedule warmup_stable_decay with a
linear decay to 0 over the last 30% of the run's steps (`wsd:0.3`, 2026-12-03: three cosine runs, to 0 and to 10%,
were all behind it, and every exploration run used it), the warmup min(N_trainable tokens, 20% of the budget) with
the StaticLM's N_trainable for both families; the learning rate 3e-3 x (N_trainable / 12.85M)^-0.36 as the centre of
the sweep, then the power law fitted to the sweep's best rates.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from staticlms_research.scored_steps import first_step_for

VOCAB, CONTEXT, STATIC_DIM, SMALL_DIM = 29528, 512, 256, 64
BATCH = 128
FILE_STEPS = 10766
"""Steps of batch 128 x 512 in one FineWeb file (705,560,576 tokens), the 0.706B budget."""
BUDGETS = {
    '0.088': 1 / 8,
    '0.176': 1 / 4,
    '0.353': 1 / 2,
    '0.706': 1,
    '1.41': 2,
    '2.82': 4,
    '5.65': 8,
    '22.6': 32,
    '45.2': 64,
}
"""Budget label (billions of tokens) -> FineWeb files of FILE_STEPS x 128 blocks of 512 (1,378,048) each: the budget's
tokens. Which directories a run reads follows from their block counts (`train_files`), not from this number."""
LR_MULTIPLIERS = {'x0.5': 0.5, 'x0.71': 0.71, 'x1': 1.0, 'x1.41': 1.41, 'x2': 2.0}
BLOCKS = 'data/token_blocks/fineweb_{}'
"""Token block directories (`staticlms tokenize`) of the sample/10BT files, relative to the run root."""
TOKEN_BLOCKS = json.loads((Path(__file__).parents[1] / 'config' / 'grid' / 'token_blocks.json').read_text())
"""The training directories in the order a run reads them, with their blocks of 512, from the token check's manifest
(its SHA-256 recorded beside them): sample/10BT's files (007 is held out; its first blocks are the dev set), then 60
files of sample/100BT that hold none of sample/10BT's documents, then 6 with those documents removed, which are smaller.
A larger budget reads a smaller one's data and more."""
TRAIN_FILES = tuple(entry['name'] for entry in TOKEN_BLOCKS['directories'])


FLAGSHIP_BUDGETS = {'500': 7_629_396 / FILE_STEPS}
# 0.5T as a whole number of steps: 1,907,349 steps of 128 x 2,048 = 244,140,672 sequences (0.5T is 244,140,625), the
# 976,562,688 blocks of 512 of 7,629,396 steps of 128 x 512.
"""Budgets (label: files of 1,378,048 blocks, as `BUDGETS`) read from the longest run's own tokens (FineWeb's crawls weighted by size, without the held-out file's
documents, tokenised ahead into `tokens/flagship/`), listed in `FLAGSHIP_TABLE` once they are written, not from the
grid's directories."""
FLAGSHIP_TABLE = Path(__file__).parents[1] / 'config' / 'grid' / 'token_blocks_flagship.json'


@dataclass(frozen=True)
class Tokenisation:
    """The token directories of one tokenizer: their names (run-root relative, `{}` the FineWeb file's label, `007`
    the held-out file) and the table of their blocks of 512 in reading order (as `TOKEN_BLOCKS`). Runs of one
    tokenisation read only its directories, and `staticlms train` stops at a directory cut by another tokenizer."""

    blocks: str
    manifest: Path
    dev_blocks: int
    """The in-training dev set: the first blocks of 512 of the held-out file that its first 3,000 documents fill
    (`DEV_BLOCKS` for potion-base-8M), read joined at a longer context, so that both tokenisations score the same
    documents."""

    def directories(self) -> dict[str, Any]:
        """The table of the training directories.

        Raises:
            FileNotFoundError: the tokenisation's directories are not listed yet.
        """
        if not self.manifest.exists():
            raise FileNotFoundError(f'{self.manifest.name}: the token directories of {self.blocks} are not listed yet')
        return json.loads(self.manifest.read_text())


TOKENISATIONS = {
    '8m': Tokenisation(BLOCKS, Path(__file__).parents[1] / 'config' / 'grid' / 'token_blocks.json', 4033),
    # 3,866 stored blocks: 966 of 2,048 (the data worker's manifest of the 32M directories).
    '32m': Tokenisation(
        'data/token_blocks_potion32m/fineweb_{}',
        Path(__file__).parents[1] / 'config' / 'grid' / 'token_blocks_potion32m.json',
        3866,
    ),
}
"""The token directories by tokenizer: potion-base-8M's (the grid's, also the tokenizer of potion-base-2M) and
potion-base-32M's (FineWeb's files tokenised again with its 63,091 tokens)."""


def directory_table(budget: str, tokenisation: Tokenisation = TOKENISATIONS['8m']) -> dict[str, Any]:
    """The directories a budget reads from, in order, with their blocks of 512: the tokenisation's, or the longest
    run's.

    Raises:
        FileNotFoundError: a budget of the longest run before its tokens' table is written, or a tokenisation whose
            directories are not listed yet.
        ValueError: the longest run's budget in another tokenisation than potion-base-8M's.
    """
    if budget not in FLAGSHIP_BUDGETS:
        return TOKEN_BLOCKS if tokenisation == TOKENISATIONS['8m'] else tokenisation.directories()
    if tokenisation != TOKENISATIONS['8m']:
        raise ValueError(f'the longest run has tokens of potion-base-8M only, not of {tokenisation.blocks}')
    if not FLAGSHIP_TABLE.exists():
        raise FileNotFoundError(f'{FLAGSHIP_TABLE.name}: the tokens of the longest run are not listed yet')
    return json.loads(FLAGSHIP_TABLE.read_text())


def train_files(sequences: int, context: int = CONTEXT, table: dict[str, Any] = TOKEN_BLOCKS) -> tuple[str, ...]:
    """The first directories of `table` that hold `sequences` sequences of `context` tokens, counted as the reader
    counts them: a directory of n stored blocks gives n // (context / 512) sequences, none spanning two directories.

    Raises:
        ValueError: the directories hold fewer sequences: a budget never reads data twice.
    """
    per = context // CONTEXT
    held = 0
    for count, entry in enumerate(table['directories'], start=1):
        held += entry['blocks'] // per
        if held >= sequences:
            return tuple(entry['name'] for entry in table['directories'][:count])
    raise ValueError(f'{sequences} sequences of {context} tokens exceed the {held} the training directories hold')


MICRO_BATCH = {'S4': 64, 'S5': 64, 'S6': 64, 'S7': 64}
"""Sizes whose 128 x 512 step does not fit a 24 GB GPU: half batches, two accumulated, so the step is the same.
300-step pilots of the lfm2 body, StaticLM, on a 3090: S3 at 128 x 1 peaks at 18.4 GiB, S4 at 64 x 2 at 10.3, S7
at 64 x 2 at 19.4 (the Llama body's S4 ran out of memory at 128 there). So every size fits an A100, A6000 or 3090.
"""
PROCESSES_LONG = {'S7': 2}
"""The GPUs of one node a size trains on above 512 tokens under DDP (the author, 2026-12-04: S7 on two, its step split
over the processes, never over accumulation on one GPU; RWKV-7 still accumulates on each, `MICRO_BATCH_LONG`), for the main experiment's column grids
(`column_grid(..., processes=PROCESSES_LONG)`, `grid column --ddp`); its launcher starts those runs with NPROC=2."""
MICRO_BATCH_LONG = {'lfm2': {'S7': 64}, 'llama': {'S7': 64}, 'rwkv7': {f'S{i}': 32 for i in range(8)}}
"""The split above 512 tokens by the recipe's body and size (a size not listed: the whole step), fixed whatever GPU a
job gets; a job asks only for GPUs its size fits (S0-S4: 48 GB or more, S5-S7: 80 GB or more, the learned-input
model's S6: 96 GB). lfm2 and Llama, peaks of 128 x 2,048 on an RTX PRO 6000 Blackwell (96 GB) with the logits left
out of the training step (#140): S0 16.9 GiB, S4 33.6 (35.8 the learned-input model), S5 48.5 (52.5), S6 66.9 (73.2);
S7 does not fit whole (64: 45.9 and 50.6). RWKV-7 on an A100 80GB (readiness jobs 86806, and 86807 on an RTX A6000): S7 peaks at 50.6 GiB with 32 per pass and runs
out of memory at 64, so every size and both families take 32 per pass, one split for the whole ladder."""


LFM2_TYPES = ('lfm2', 'lfm2_norope', 'lfm2_sinusoidal')
"""The lfm2 body and its position variants (`staticlms_research.position_bodies`), a model config per size each."""
BODIES = ('lfm2', 'llama', 'rwkv7')
"""The bodies of the ladder. `lfm2` (the decision of 2026-12-03): LFM2's gated short convolutions (kernel 3) and full
attention, alternating from a convolution, SwiGLU FFN, its width chosen so that the body holds as many parameters as
the Llama body of that size. `llama`: RoPE attention with as many key/value heads as heads, SwiGLU of width
round(8 d / 3); the fallback and an ablation. Both: head dimension 64, no biases, RMSNorm. `rwkv7`: the round-2 body
of RWKV-7's time mix and channel mix (`ARCH2_BODIES`, its configs `ARCH2_CONFIG`), its FFN width matched to the Llama
body's count, trained with flash-linear-attention's kernel (`RECIPE_DEFAULTS`)."""

ARCH2_BODIES: dict[str, tuple[Callable[[int], list[str]], str]] = {
    'cd': (lambda layers: ['conv' if i % 2 == 0 else 'delta' for i in range(layers)], 'swiglu'),
    'rwkv7': (lambda layers: ['rwkv7'] * layers, 'rwkv'),
    'mlstm': (lambda layers: ['mlstm'] * layers, 'swiglu'),
    'hymba': (lambda layers: ['hymba'] * layers, 'swiglu'),
}
"""The bodies of the round-2 exploration (`p1-arch-exploration-2.md`), `staticlms_research.mixer_body` with these
mixers by depth and this FFN, at the Llama body's count: `cd` our own (LFM2's alternation, a gated delta rule in
place of attention), `rwkv7` RWKV-7, `mlstm` xLSTM's mLSTM block, `hymba` attention and delta-rule heads in parallel.
Bodies of families; `rwkv7` is also a recipe's (`BODIES`)."""
ARCH2_CONFIG = 'research/config/model/arch2/lm_{body}_{{size}}.json'
ARCH2_PROBE_KERNELS = {'llama-conv4': 4, 'llama-conv1': 1}
"""The probe bodies of round 2 and their kernels: the Llama body after one residual causal convolution of its inputs
(`staticlms_research.front_conv`), of kernel 4, and of kernel 1 as the control that sees no neighbour."""
ARCH3_LOOPS = 2
"""Passes of the round-3 looped body (`staticlms_research.loop_body`); `llama-deep2` is its unshared twin of equal
compute, the Llama body with `ARCH3_LOOPS` times the layers."""
ARCH3_LOOP_CONFIG = 'research/config/model/arch3/lm_llama_loop2.json'
NGRAM_ROWS = 262139
"""Rows of each N-gram table of the round-3 input (`input_variants.NgramInput`): the largest prime below 2^18,
coprime with the 29,528 tokens of potion-base-8M."""
NGRAM_WIDTH = 32


@dataclass(frozen=True)
class Size:
    """A body of width `d_model` and depth `n_layer`, head dimension 64."""

    name: str
    d_model: int
    n_layer: int

    @property
    def heads(self) -> int:
        return self.d_model // 64

    @property
    def intermediate(self) -> int:
        """The Llama body's FFN width."""
        return round(8 * self.d_model / 3)

    def layer_types(self) -> list[str]:
        """The lfm2 body's layers: a convolution first, then alternating with full attention."""
        return ['conv' if i % 2 == 0 else 'full_attention' for i in range(self.n_layer)]

    def _lfm2_body(self, intermediate: int) -> int:
        d, types = self.d_model, self.layer_types()
        conv, attention = types.count('conv'), types.count('full_attention')
        # A convolution layer: in_proj d -> 3d, the depthwise kernel of 3, out_proj; an attention layer: q, k, v, out
        # and the RMSNorms of the query and the key (head dimension each); every layer: SwiGLU and two RMSNorms.
        mixers = conv * (4 * d * d + 3 * d) + attention * (4 * d * d + 2 * 64)
        return mixers + self.n_layer * (3 * d * intermediate + 2 * d) + d

    def lfm2_intermediate(self) -> int:
        """The lfm2 FFN width whose body comes nearest the Llama body's count (the smaller width on a tie)."""
        target = self.body('llama')
        return min(range(1, 4 * self.d_model), key=lambda width: (abs(self._lfm2_body(width) - target), width))

    def body(self, body: str = 'lfm2') -> int:
        """N_body: the blocks and the final norm, no token table; no body has position weights. `lstm` is the
        recurrent body of the ablations (`staticlms_research.recurrent_body`): `lstm_layers()` pre-norm LSTM layers
        and a final LayerNorm."""
        d = self.d_model
        if body in ('llama', 'llama-loop2'):  # the looped body runs the same weights again
            return self.n_layer * (4 * d * d + 3 * d * self.intermediate + 2 * d) + d
        if body == 'llama-deep2':
            return ARCH3_LOOPS * (self.body('llama') - d) + d
        if body == 'lstm':
            return self.lstm_layers() * self._lstm_layer() + 2 * d
        if body in ARCH2_PROBE_KERNELS:
            # The Llama body and the depthwise convolution's kernel and bias (`staticlms_research.front_conv`).
            return self.body('llama') + d * ARCH2_PROBE_KERNELS[body] + d
        if body in ARCH2_BODIES:
            from staticlms.models.mixer_body import MixerBodyConfig
            from staticlms_research.mixer_body import body_parameters

            return body_parameters(MixerBodyConfig(**self.arch2_text_config(body)))
        return self._lfm2_body(self.lfm2_intermediate())

    def arch2_text_config(self, body: str) -> dict[str, Any]:
        """The `text_config` of a round-2 body (`ARCH2_BODIES`, `staticlms_research.mixer_body`) at this size: its
        mixers, and the FFN width whose body comes nearest the Llama body's count."""
        from staticlms_research.mixer_body import matched_intermediate

        mixers, ffn = ARCH2_BODIES[body]
        config = {'mixers': mixers(self.n_layer), 'hidden_size': self.d_model, 'ffn': ffn}
        return {
            'model_type': 'mixer_body',
            **config,
            'intermediate_size': matched_intermediate(config, self.body('llama')),
            'head_dim': 64,
            'conv_kernel': 3,
            'lora_rank': 32,
            'max_position_embeddings': CONTEXT,
        }

    def arch2_config(self, body: str) -> dict[str, Any]:
        """The StaticLM model config of a round-2 body at this size (StaticLM's layers; a family's flags change
        them)."""
        return {
            'model_type': 'static_lm',
            'vocab_size': VOCAB,
            'embedding_size': STATIC_DIM,
            'input_embedding': 'static_small',
            'output_embedding': 'learned',
            'text_config': self.arch2_text_config(body),
        }

    def _lstm_layer(self) -> int:
        # The LSTM's input and hidden matrices (4d x d each) and their two biases, and the LayerNorm before it.
        d = self.d_model
        return 8 * d * d + 8 * d + 2 * d

    def lstm_layers(self) -> int:
        """The LSTM layers whose body comes nearest the Llama body's count: the "same size" LSTM (6 at S2, 0.4% above
        it). At a size of an odd n_layer whole layers come no nearer than 6-11% (S1, S3)."""
        return max(1, round(self.body('llama') / self._lstm_layer()))

    def flops_per_token(
        self,
        body: str = 'lfm2',
        family: str = 'static',
        vocab: int = VOCAB,
        width: int = STATIC_DIM,
        small_width: int = SMALL_DIM,
        context: int = CONTEXT,
    ) -> int:
        """Training FLOPs per token, every matrix product counted (design 2.2): 6 x (weights of the blocks, the
        convolution kernels, the input projection and the output layer) plus the attention scores and their use over a
        `context`-token sequence, in the attention layers only. In `rwkv7`, 6 x the multiply-adds of its recurrence in the
        step form (`mixer_body.dplr_step`), the same at every context: per head and token S a, (S a) b^T, v k^T and
        S q, head_dim^2 each. The chunked kernels that train it compute that recurrence with more products (at chunks
        of 16, `dplr_chunked` adds 9 x 16 x head_dim per head and token, 56% more), not counted here, as the attention
        term counts the scores, not a kernel's work. StaticLM's projection reads the table's `width` and the
        learned `small_width` (0 for the input `static`); the output layer scores `vocab` tokens."""
        d = self.d_model
        if body not in BODIES:
            raise ValueError(f'FLOPs are counted for the bodies {BODIES}, not {body!r}')
        recurrence = 0
        if body == 'llama':
            blocks, attention = self.n_layer * (4 * d * d + 3 * d * self.intermediate), self.n_layer
        elif body == 'rwkv7':
            text = self.arch2_text_config(body)
            rank, head_dim = text['lora_rank'], text['head_dim']
            # A layer: r, k, v and the output (d x d each); the low-rank maps of the decay and the in-context rate
            # (rank r each way), of the gate (2r) and, after the first layer, of the value residual (r); the channel
            # mix's key and value.
            blocks = self.n_layer * (4 * d * d + 8 * rank * d + 2 * d * text['intermediate_size'])
            blocks += (self.n_layer - 1) * 2 * rank * d
            attention, recurrence = 0, self.n_layer * 4 * head_dim * d
        else:
            types = self.layer_types()
            conv, attention = types.count('conv'), types.count('full_attention')
            blocks = self.n_layer * (4 * d * d + 3 * d * self.lfm2_intermediate()) + conv * 3 * d
        # The twin looks its input up in a table: no projection.
        projection = (width + small_width) * d if family == 'static' else 0
        matrices = blocks + projection + d * vocab
        return 6 * matrices + 6 * attention * context * d + 6 * recurrence

    def lfm2_config(self, model_type: str = 'lfm2') -> dict[str, Any]:
        """The StaticLM model config of the lfm2 body at this size (`packing` stays off: LFM2's convolution reads
        across a packed row's document boundary), or of one of its position variants (`lfm2_norope`,
        `lfm2_sinusoidal` of `staticlms_research.position_bodies`)."""
        return {
            'model_type': 'static_lm',
            'vocab_size': VOCAB,
            'embedding_size': STATIC_DIM,
            'input_embedding': 'static_small',
            'output_embedding': 'learned',
            'text_config': {
                'model_type': model_type,
                'hidden_size': self.d_model,
                'num_hidden_layers': self.n_layer,
                'num_attention_heads': self.heads,
                'num_key_value_heads': self.heads,
                'intermediate_size': self.lfm2_intermediate(),
                'layer_types': self.layer_types(),
                'max_position_embeddings': CONTEXT,
                'conv_L_cache': 3,
                'block_auto_adjust_ff_dim': False,
                'tie_word_embeddings': False,
                'vocab_size': 1,
                'bos_token_id': None,
                'eos_token_id': None,
                'pad_token_id': None,
            },
        }


SIZES = [Size(f'S{i}', d, d // 64) for i, d in enumerate((128, 192, 256, 320, 384, 512, 640, 768))]
SIZE = {size.name: size for size in SIZES}
TOKENS_PER_STEP = BATCH * CONTEXT


@dataclass(frozen=True)
class Layer:
    """An input or output layer of a family: its `config_overrides`, its trained parameters, and the flags it needs
    besides (a static table of its own, which is potion-base-8M's or of its vocabulary)."""

    overrides: str
    params: Callable[[int, int, int], int]
    """Trained parameters at model width `d`, vocabulary `v` and static table width `w`."""
    flags: str = ''


NORMPERM_TABLE = 'data/static_tables/potion-base-8M-normperm20-s0'
"""The norm-stratified permuted table (run-root relative): potion-base-8M at `STATIC_REVISION`, its rows permuted
within 20 strata of row length with seed 0, written by `python -m staticlms_research.stratified_table`."""
STATIC_REVISION = '--static_model_revision bf8b056651a2c21b8d2565580b8569da283cab23'
"""The revision of minishlab/potion-base-8M (the table of research/config/grid/base.yaml) that every finished run
loaded. A family whose input names a table of its own, a local directory, takes none."""
POTION_2M = (
    '--output_static_model_name_or_path minishlab/potion-base-2M '
    '--output_static_model_revision 389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da'
)
"""The 64-wide output table of the output ablations, at the revision of the earlier output runs."""


@dataclass(frozen=True)
class Table:
    """A frozen static table StaticLM reads: a model2vec model at a commit, with the rows a run holds (`vocab`, one per
    token of the tokenizer it trains with) and their width, the tokenizer when it is not the model's own (the table is
    then cut to its tokens, `staticlms train --tokenizer_name_or_path`), and the tokenisation of the token directories
    the run reads (`TOKENISATIONS`)."""

    model: str
    revision: str
    vocab: int
    width: int
    tokens: str
    tokenizer: tuple[str, str] | None = None

    def flags(self) -> str:
        """The flags that read the table (base.yaml names potion-base-8M, so its flags pin the revision alone)."""
        flags = f'--static_model_revision {self.revision}'
        if self.model != BASE_STATIC_MODEL:
            flags = f'--static_model_name_or_path {self.model} {flags}'
        if self.tokenizer is not None:
            flags += f' --tokenizer_name_or_path {self.tokenizer[0]} --tokenizer_revision {self.tokenizer[1]}'
        return flags


BASE_STATIC_MODEL = 'minishlab/potion-base-8M'
"""The static model of research/config/grid/base.yaml."""
POTION_8M = (BASE_STATIC_MODEL, STATIC_REVISION.split()[-1])
TABLES = {
    '8m': Table(*POTION_8M, 29528, 256, '8m'),
    '2m': Table('minishlab/potion-base-2M', '389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da', 29528, 64, '8m'),
    '32m-cut': Table(
        'minishlab/potion-base-32M', '1e5a03f8eeb2c98b928fbbd846f22f816360919f', 29528, 512, '8m', POTION_8M
    ),
    '32m': Table('minishlab/potion-base-32M', '1e5a03f8eeb2c98b928fbbd846f22f816360919f', 63091, 512, '32m'),
}
"""StaticLM's tables in paper 1 (the author, 2026-12-05), by label: potion-base-8M (the default), potion-base-2M
(the same vocabulary, 64 wide), and potion-base-32M (512 wide) whole, with its own tokenizer of 63,091 tokens, and cut
to its first 29,528 rows, which are potion-base-8M's tokens id for id, with potion-base-8M's tokenizer and data."""
DEFAULT_TABLE = '8m'

INPUTS = {
    'static_small': Layer('input_embedding=static_small', lambda d, v, w: v * SMALL_DIM + (w + SMALL_DIM + 1) * d),
    'learned': Layer('input_embedding=learned', lambda d, v, w: v * d),
    'static_small_trained': Layer(
        'input_embedding=static_small_trained',
        lambda d, v, w: v * (w + SMALL_DIM) + (w + SMALL_DIM + 1) * d,
    ),
    'static_small_normperm': Layer(
        'input_embedding=static_small',
        lambda d, v, w: v * SMALL_DIM + (w + SMALL_DIM + 1) * d,
        f'--static_model_name_or_path {NORMPERM_TABLE}',
    ),
    'static_normperm': Layer(
        'input_embedding=static', lambda d, v, w: (w + 1) * d, f'--static_model_name_or_path {NORMPERM_TABLE}'
    ),
    'small_only': Layer('input_embedding=small_only', lambda d, v, w: v * SMALL_DIM + (SMALL_DIM + 1) * d),
    # The norm after the projection adds a gain and a bias of width d.
    'small_only_norm': Layer('input_embedding=small_only_norm', lambda d, v, w: v * SMALL_DIM + (SMALL_DIM + 3) * d),
    'static_init': Layer('input_embedding=static_init', lambda d, v, w: v * w + (w + 1) * d),
    'static': Layer('input_embedding=static', lambda d, v, w: (w + 1) * d),
    'static_unit': Layer('input_embedding=static_unit', lambda d, v, w: (w + 1) * d),
    'static_norm': Layer('input_embedding=static_norm', lambda d, v, w: (w + 3) * d),
    # The N-gram rows of the round-3 pilot B (`input_variants.NgramInput`) widen the projection by two rows of 32.
    'static_small_ngram': Layer(
        'input_embedding=static_small_ngram',
        lambda d, v, w: v * SMALL_DIM + (w + SMALL_DIM + 2 * NGRAM_WIDTH + 1) * d + 2 * NGRAM_ROWS * NGRAM_WIDTH,
    ),
    'static_small_ngram_frozen': Layer(
        'input_embedding=static_small_ngram_frozen',
        lambda d, v, w: v * SMALL_DIM + (w + SMALL_DIM + 2 * NGRAM_WIDTH + 1) * d,
    ),
}
"""Input layers by label: a mode of staticlms or `staticlms_research.input_variants`, or one with a table of its own."""

OUTPUTS = {
    'learned': Layer('output_embedding=learned', lambda d, v, w: d * v + v),
    'tied': Layer('output_embedding=tied', lambda d, v, w: v),
    'small_only64': Layer('output_embedding=small_only,output_small_size=64', lambda d, v, w: (d + 1) * 64 + 65 * v),
    'static_init_2m': Layer('output_embedding=static_init', lambda d, v, w: (d + 1) * 64 + 65 * v, POTION_2M),
    'static_small_2m': Layer(
        'output_embedding=static_small,output_small_size=64', lambda d, v, w: (d + 1) * 128 + 65 * v, POTION_2M
    ),
    'static_unit_2m': Layer(
        'output_embedding=static,output_static_unit=true', lambda d, v, w: (d + 1) * 64 + v, POTION_2M
    ),
}
"""Output layers by label; the `_2m` ones score against potion-base-2M's 64-wide rows."""


@dataclass(frozen=True)
class Family:
    """A model family of the grid: its input and output layers, the family whose fitted rate law it reads (its own
    name when it has a sweep of its own), and, for a body other than the recipe's, the body and the model config
    (relative to the recipe's checkout, `{size}` the size's name). `objective` holds the training flags of a
    training-only objective (`staticlms_research.objectives`), which leaves the saved model the family's plain model.
    `note` says how the family departs from what its name promises; the export writes it beside each of its runs.
    `rate_at` names the family whose trained count the law is read at, when not the family's own (the recipe's
    StaticLM for families that must train at StaticLM's rate). `start` holds the training flags of where the run
    starts, with `{donor}` the donor run's directory that `column_grid` fills in."""

    input: str
    output: str = 'learned'
    law: str = 'static'
    body: str | None = None
    config: str = ''
    objective: str = ''
    note: str = ''
    table: Table = TABLES[DEFAULT_TABLE]
    rate_at: str = ''
    start: str = ''

    def trainable(self, size: Size, body: str = 'lfm2') -> int:
        """Trained parameters: the body (this family's, else `body`), the input layer and the output layer, at the
        table's vocabulary and width."""
        d, v, w = size.d_model, self.table.vocab, self.table.width
        return size.body(self.body or body) + INPUTS[self.input].params(d, v, w) + OUTPUTS[self.output].params(d, v, w)

    def flags(self) -> str:
        """The family's flags: its layers, the table (or the layers' own), the objective.

        Raises:
            ValueError: A layer names a table of its own (built from potion-base-8M) beside another table.
        """
        layers = INPUTS[self.input], OUTPUTS[self.output]
        extra = ' '.join(layer.flags for layer in layers if layer.flags)
        if extra and self.table != TABLES[DEFAULT_TABLE]:
            raise ValueError(
                f'a layer of this family reads a table of potion-base-8M ({extra}), not {self.table.model}'
            )
        extra = ' '.join(part for part in (extra, self.objective, self.start) if part)
        if '--static_model_name_or_path' not in extra:
            extra = f'{self.table.flags()} {extra}'.strip()
        return f'--config_overrides {layers[0].overrides},{layers[1].overrides}' + (f' {extra}' if extra else '')


FAMILIES = {
    'static': Family('static_small', law='static'),
    'twin': Family('learned', law='twin'),
    # The controls of the round-1 review (review/round1/experiments.md of the paper).
    'trained': Family('static_small_trained', law='twin'),  # E1: StaticLM with its static rows trained
    # E2a: learned narrow rows and the projection in place of StaticLM's input, at about its trained count.
    'factored': Family(
        'small_only_norm',
        law='static',
        note='trains 254 d fewer parameters than StaticLM at width d (0.51% at S2, 0.18% at S7): the projection '
        'reads no 256 static dimensions, and the norm after it adds a gain and a bias of width d',
    ),
    'tied': Family('learned', 'tied', law='tied'),  # E2b: the twin with one table for input and output
    'normperm': Family('static_small_normperm', law='static'),  # E3: rows permuted within strata of row length
    # E3 on the `static` input: StaticLM of a `--static_input static` recipe with the permuted table.
    'static-normperm': Family('static_normperm', law='static'),
    # The ablations (E7): one part of StaticLM changed at a time.
    'static-init': Family('static_init', law='twin'),
    'small-only': Family('small_only'),
    'static-frozen': Family('static'),
    'static-unit': Family('static_unit'),
    'static-norm': Family('static_norm'),
    'out-small64': Family('static_small', 'small_only64'),
    'out-init2m': Family('static_small', 'static_init_2m'),
    'out-small2m': Family('static_small', 'static_small_2m'),
    'out-unit2m': Family('static_small', 'static_unit_2m'),
    'lfm2-nope': Family('static_small', body='lfm2', config='research/config/model/lfm2/lm_lfm2_norope_{size}.json'),
    'lfm2-sinus': Family(
        'static_small', body='lfm2', config='research/config/model/lfm2/lm_lfm2_sinusoidal_{size}.json'
    ),
    'llama': Family('static_small', body='llama', config='research/config/model/lm_llama.json'),
    'llama-nope': Family('static_small', body='llama', config='research/config/model/lm_llama_norope.json'),
    # The recurrent body at the Llama body's count, read at StaticLM's law (its preliminary best rate was 3e-3).
    'lstm': Family('static_small', body='lstm', config='research/config/model/lm_lstm6.json'),
    # The objective ablations (p1-arch-exploration rows 6 and 7): StaticLM with a training-only objective added.
    # Chunk 16 and weight 0.2 were chosen without a sweep (the middle of the design's 0.1-0.3, a chunk near the next
    # words rather than the topic of the document).
    'nextchunk': Family('static_small', objective='--next_chunk_loss_weight 0.2 --next_chunk_size 16'),
    'meap': Family('static_small', objective='--input_mask_rate 0.15'),
    # The twin of the Llama body: a reference of the round-2 pilots (the grid's controlled comparison runs on it).
    'llama-twin': Family('learned', law='twin', body='llama', config='research/config/model/lm_llama.json'),
    # The round-2 probe bodies (ARCH2_PROBE_KERNELS), each with StaticLM's input and the twin's.
    **{
        f'{body}{suffix}': Family(
            layer, law=law, body=body, config=f'research/config/model/arch2/lm_{body.replace("-", "_")}.json'
        )
        for body in ARCH2_PROBE_KERNELS
        for suffix, layer, law in (('', 'static_small', 'static'), ('-twin', 'learned', 'twin'))
    },
    # The round-2 bodies (ARCH2_BODIES), each with StaticLM's input and the twin's.
    **{
        name: Family(layer, law=law, body=body, config=ARCH2_CONFIG.format(body=body))
        for body in ARCH2_BODIES
        for name, layer, law in ((body, 'static_small', 'static'), (f'{body}-twin', 'learned', 'twin'))
    },
    # The round-3 pilots (p1-arch-exploration-3.md): B, the N-gram rows beside StaticLM's input, trained and frozen;
    # A, the Llama body looped twice, its twin, and the unshared Llama body of twice the layers (equal compute).
    'ngram-learned': Family('static_small_ngram'),
    'ngram-frozen': Family('static_small_ngram_frozen'),
    'llama-loop2': Family('static_small', body='llama-loop2', config=ARCH3_LOOP_CONFIG),
    'llama-loop2-twin': Family('learned', law='twin', body='llama-loop2', config=ARCH3_LOOP_CONFIG),
    'llama-deep2': Family('static_small', body='llama-deep2', config='research/config/model/lm_llama.json'),
    # Paper 1's added experiments (notes/p1-init-and-transplant.md), beside StaticLM with the `static` input and at
    # its rate: the table trained from the static rows or from Gaussian rows; and the donor's map and first layer,
    # frozen or trained, under layers trained from their initialisation.
    'init-table': Family('static_init', rate_at='static'),
    # The table started from Gaussian rows of median length 1, drawn by a generator of its own after the table is
    # read (and cut), so that only the table's start differs from `init-table`'s.
    'init-random': Family('static_init', rate_at='static', start='--static_table_random_seed 0'),
    'transplant-frozen': Family(
        'static',
        rate_at='static',
        start='--transplant_from {donor} --freeze_transplant true',
        note='the donor map and first layer are frozen: params_trainable of the export counts them',
    ),
    'transplant-trained': Family('static', rate_at='static', start='--transplant_from {donor}'),
    # The first layer alone from a donor of another input over the same tokens (the learned-input comparison model):
    # the map starts afresh and must bring the static rows into that layer's input space.
    'foreign-frozen': Family(
        'static',
        rate_at='static',
        start='--transplant_from {donor} --transplant_layer_only true --freeze_transplant true',
        note='the donor first layer is frozen: params_trainable of the export counts it',
    ),
    'foreign-trained': Family(
        'static', rate_at='static', start='--transplant_from {donor} --transplant_layer_only true'
    ),
}
"""The families by run-name label. `static` and `twin` are StaticLM and its learned-input twin; a family's rate is
its law's fitted rate read at its own trained count."""
GRID_FAMILIES = ('static', 'twin')
OBJECTIVE_FAMILIES = ('nextchunk', 'meap')
ARCH2_FAMILIES = tuple(name for name, family in FAMILIES.items() if family.body in ARCH2_BODIES)
ARCH2_REFERENCES = ('static', 'twin', 'llama', 'llama-twin')
"""Families the round-2 pilots may add as references: lfm2 (the recipe's body) and Llama, both input families."""
ARCH2_PROBES = tuple(name for name in FAMILIES if name.startswith('llama-conv'))
ARCH3_FAMILIES = ('ngram-learned', 'ngram-frozen', 'llama-loop2', 'llama-loop2-twin', 'llama-deep2')
INIT_FAMILIES = (
    'init-table',
    'init-random',
    'transplant-frozen',
    'transplant-trained',
    'foreign-frozen',
    'foreign-trained',
)
"""Families of a column whose StaticLM has the `static` input: they change its start, not its parts."""
ABLATION_FAMILIES = tuple(
    name
    for name in FAMILIES
    if name not in ('trained', 'tied', 'normperm', 'static-normperm', 'llama-twin')
    and name not in OBJECTIVE_FAMILIES
    and name not in ARCH2_FAMILIES
    and name not in ARCH2_PROBES
    and name not in ARCH3_FAMILIES
    and name not in INIT_FAMILIES
)
"""The ablation table (E7): StaticLM, the twin, and every family that changes one part of StaticLM."""


def lr_centre(
    size: Size,
    body: str = 'lfm2',
    centre: float = 3e-3,
    exponent: float = -0.36,
    static: Family = FAMILIES['static'],
) -> float:
    """The centre of a size's sweep: `centre` at 12.85M trained parameters (3e-3, the best rate measured at S2, GPT-2
    body), scaled by N^`exponent` of StaticLM's count (`static`, the recipe's StaticLM: `Recipe.static`; Porian et
    al.'s -0.36), for every family. Only a centre: the sweep spans x0.5 to x2 around it and the fit replaces it. The
    lfm2 sweep found the best rate nearly flat in size, so a later sweep may take exponent 0."""
    return centre * (static.trainable(size, body) / 12.85e6) ** exponent


def steps(budget: str) -> int:
    return round(FILE_STEPS * (BUDGETS | FLAGSHIP_BUDGETS)[budget])


WARMUP_RULE = 'tokens'
"""The recipe's default warmup (`warmup_steps`); a recipe may give a multiple of its tokens (`tokens:<K>`) or a number
of optimizer steps instead (`Recipe.warmup`, `grid --warmup`)."""


def warmup_steps(
    size: Size, total_steps: int, body: str = 'lfm2', static: Family = FAMILIES['static'], multiple: int = 1
) -> int:
    """min(`multiple` x StaticLM's N_trainable tokens, 20% of the run) in steps of 128 x 512, for every family;
    `static` is the recipe's StaticLM (`Recipe.static`)."""
    trainable = static.trainable(size, body)
    return max(1, round(min(multiple * trainable, 0.2 * total_steps * TOKENS_PER_STEP) / TOKENS_PER_STEP))


LLAMA_OVERRIDES = (
    'hidden_size={d},num_hidden_layers={layers},num_attention_heads={heads},num_key_value_heads={heads},'
    'intermediate_size={ffn}'
)
BODY_DEFAULTS = {
    'lfm2': ('code/research/config/model/lfm2/lm_lfm2_{size}.json', ''),
    'llama': ('code/research/config/model/lm_llama.json', LLAMA_OVERRIDES),
    'lstm': ('code/research/config/model/lm_lstm6.json', 'hidden_size={d},num_hidden_layers={lstm_layers}'),
    **{body: (f'code/{ARCH2_CONFIG.format(body=body)}', '') for body in ARCH2_BODIES},
    **{
        body: (f'code/research/config/model/arch2/lm_{body.replace("-", "_")}.json', LLAMA_OVERRIDES)
        for body in ARCH2_PROBE_KERNELS
    },
    'llama-loop2': (f'code/{ARCH3_LOOP_CONFIG}', LLAMA_OVERRIDES),
    'llama-deep2': ('code/research/config/model/lm_llama.json', LLAMA_OVERRIDES.replace('{layers}', '{deep_layers}')),
}
"""Per body: the model config (run-root relative; `{size}` is the size's name) and the `text_config_overrides` of a
size (`{d}`, `{layers}`, `{heads}`, `{ffn}` = round(8d/3), `{lstm_layers}`, `{deep_layers}` = `ARCH3_LOOPS` x
layers); `lstm` is a family's body only, not a recipe's; the lfm2 sizes have a config file each
(`python -m staticlms_research.scaling configs`)."""
RECIPE_DEFAULTS = {body: BODY_DEFAULTS[body] for body in BODIES} | {
    'rwkv7': (BODY_DEFAULTS['rwkv7'][0], 'rwkv7_kernel=fla')
}
"""A recipe's model config and size overrides by body (`BODIES`): the bodies' own, but RWKV-7 trains with
flash-linear-attention's kernel, its overrides and so its tag apart from the round-2 family `rwkv7`'s (the plain
PyTorch `dplr_chunked`, whose runs keep their names)."""


OPTIMISATION_DEFAULTS = {
    'batch': BATCH,
    'adam_beta1': 0.9,
    'adam_beta2': 0.95,
    'weight_decay': 0.01,
    'max_grad_norm': 1.0,
    'lr_centre': 3e-3,
    'lr_exponent': -0.36,
    'context': CONTEXT,
}
"""The optimisation settings of the first tagged sweep (p1lr_d0.353_r78fb0b, lfm2, wsd:0.3), the sweep's centre
included: a run named x1 is that centre, so another centre is another recipe."""
STATIC_INPUTS = ('static_small', 'static', 'static_norm')
"""The input layers (`INPUTS`) StaticLM, the family `static`, may take in a recipe (`Recipe.static_input`): the frozen
rows of the recipe's table with learned 64-wide rows beside them (the first sweep's), alone, or alone with a norm after
the projection."""
STATIC_INPUT_GRIDS = ('lr_sweep', 'column', 'flagship', 'canary', 'rates')
"""The grids a recipe with another StaticLM input may write. The others (the ablations, the objectives, the round-2 and
round-3 pilots, P3's) hold StaticLM against families that each change one part of `static_small`; with `static`
alone replaced, those comparisons would break without a word (in the ablations, `static` would be `static-norm`'s
run)."""


@dataclass(frozen=True)
class Recipe:
    """What a sweep and its grid are run with: the body (one of `BODIES`, which also sets the parameter counts the
    learning rate and the warmup are read from), its model config and overrides when not the body's own, and the
    schedule: `cosine:<floor>`, a cosine to that share of the peak, or `wsd:<share>`, warmup_stable_decay with a linear
    decay to 0 over that share of the run's steps. `static_input` is StaticLM's input layer (one of `STATIC_INPUTS`):
    the family `static` of the recipe's grids, and the count its warmup and sweep centre are read from for every
    family. `warmup` is `WARMUP_RULE`, `tokens:<K>` (K times its tokens, under the same cap) or a number of optimizer
    steps for every run, refused when as long as the run or longer, and, when not `WARMUP_RULE`, under `wsd:<share>`
    when it runs into the decay. `static_input_lr` multiplies the rate of the input layer of the family `static` only
    (`--input_lr_multiplier`; with the `static` input, its projection, the frozen rows being no parameters)."""

    body: str = 'lfm2'
    model_config: str = ''
    size_overrides: str | None = None
    schedule: str = 'wsd:0.3'
    batch: int = BATCH
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    lr_centre: float = 3e-3
    lr_exponent: float = -0.36
    context: int = CONTEXT
    static_input: str = STATIC_INPUTS[0]
    table: str = DEFAULT_TABLE
    warmup: str | int = WARMUP_RULE
    static_input_lr: float = 1.0

    def __post_init__(self) -> None:
        if self.body not in BODIES:
            raise ValueError(f'body {self.body!r} is not one of {BODIES}')
        if self.static_input not in STATIC_INPUTS:
            raise ValueError(f"static_input {self.static_input!r} is not one of StaticLM's inputs {STATIC_INPUTS}")
        if self.table not in TABLES:
            raise ValueError(f'table {self.table!r} is not one of {sorted(TABLES)}')
        config, overrides = RECIPE_DEFAULTS[self.body]
        object.__setattr__(self, 'model_config', self.model_config or config)
        object.__setattr__(self, 'size_overrides', overrides if self.size_overrides is None else self.size_overrides)
        path = Path(self.model_config)
        if path.is_absolute() or self.model_config.startswith('~') or '..' in path.parts:
            # A grid file goes to W&B and may be committed: it names files inside the run root only.
            raise ValueError(f'model_config must be a path inside the run root: {self.model_config}')
        if path.parts[1:3] != ('research', 'config'):
            # The checkout, the first part, also gives the train config and the families' own model configs.
            raise ValueError(f'model_config must lie in a checkout: <checkout>/research/config/..., not {path}')
        if self.context < CONTEXT or self.context % CONTEXT:
            raise ValueError(f'context must be a multiple of the stored blocks of {CONTEXT}, not {self.context}')
        if self.batch < 1:
            raise ValueError(f'batch must be at least 1 sequence per step, not {self.batch}')
        if isinstance(self.warmup, bool):
            raise TypeError(f'warmup must not be a bool, got {self.warmup!r}')
        if isinstance(self.warmup, int):
            if self.warmup <= 0:
                raise ValueError(f'warmup must be a positive number of optimizer steps, not {self.warmup}')
            object.__setattr__(self, 'warmup', str(self.warmup))
        elif not isinstance(self.warmup, str):
            raise TypeError(
                f'warmup must be {WARMUP_RULE!r}, {WARMUP_RULE}:<K> for a positive integer K, or a positive number of '
                f'optimizer steps, not {self.warmup!r}'
            )
        elif self.warmup != WARMUP_RULE:
            prefix = f'{WARMUP_RULE}:'
            count = self.warmup.removeprefix(prefix)
            if not (count.isdecimal() and count.isascii() and int(count) > 0):
                raise ValueError(
                    f'warmup must be {WARMUP_RULE!r}, {prefix}<K> for a positive integer K, or a positive number of '
                    f'optimizer steps, not {self.warmup!r}'
                )
            # The tag hashes the text: 0200 written for 200, or tokens:1 for tokens, would name the same sweep twice.
            text = f'{prefix}{int(count)}' if self.warmup.startswith(prefix) else str(int(count))
            object.__setattr__(self, 'warmup', WARMUP_RULE if text == f'{prefix}1' else text)
        object.__setattr__(self, 'static_input_lr', float(self.static_input_lr) + 0)
        if not (math.isfinite(self.static_input_lr) and self.static_input_lr > 0):
            raise ValueError(f'static_input_lr must be a positive number, not {self.static_input_lr}')
        for name, first in OPTIMISATION_DEFAULTS.items():
            # The tag hashes the printed value: 0 and -0.0 written for 0.0 would name the same sweep twice.
            object.__setattr__(self, name, type(first)(getattr(self, name)) + 0)

    @property
    def tag(self) -> str:
        """Six hex digits of the recipe, in every run name, so that runs of another body or schedule never take
        the place of these."""
        fields = [self.body, self.model_config, self.size_overrides, self.schedule]
        # The optimisation settings enter only where they differ from those of the first tagged sweep, so that its
        # tag (and its finished runs) stay valid; a change of any of them gives other names.
        changed: dict[str, Any] = {
            name: getattr(self, name) for name, first in OPTIMISATION_DEFAULTS.items() if getattr(self, name) != first
        }
        if self.static_input != STATIC_INPUTS[0]:
            changed['static_input'] = self.static_input
        if self.table != DEFAULT_TABLE:
            changed['table'] = self.table
        if self.warmup != WARMUP_RULE:
            changed['warmup'] = self.warmup
        if self.static_input_lr != 1:
            changed['static_input_lr'] = self.static_input_lr
        text = json.dumps([*fields, changed] if changed else fields)
        return 'r' + hashlib.sha256(text.encode()).hexdigest()[:6]

    @property
    def warmup_multiple(self) -> int | None:
        """K of the token rule (1 for `tokens`), or None when the warmup is a number of optimizer steps."""
        warmup = str(self.warmup)
        if warmup == WARMUP_RULE:
            return 1
        prefix = f'{WARMUP_RULE}:'
        return int(warmup.removeprefix(prefix)) if warmup.startswith(prefix) else None

    @property
    def static(self) -> Family:
        """StaticLM with the recipe's input and table."""
        return replace(FAMILIES['static'], input=self.static_input, table=TABLES[self.table])

    @property
    def families(self) -> dict[str, Family]:
        """`FAMILIES` on the recipe's table, with the recipe's StaticLM as `static`."""
        table = TABLES[self.table]
        return {name: replace(family, table=table) for name, family in FAMILIES.items()} | {'static': self.static}

    @property
    def tokenisation_name(self) -> str:
        return TABLES[self.table].tokens

    @property
    def tokenisation(self) -> Tokenisation:
        """The token directories the recipe's table reads."""
        return TOKENISATIONS[self.tokenisation_name]

    def require_default_input(self, grid: str) -> None:
        """Refuse the recipe for `grid`, one outside `STATIC_INPUT_GRIDS`, unless StaticLM has the default input,
        table and input rate.

        Raises:
            ValueError: StaticLM's input, table or input rate is not the default.
        """
        if self.static_input != STATIC_INPUTS[0]:
            raise ValueError(
                f'{grid} compares StaticLM with families built on {STATIC_INPUTS[0]}: an input other than '
                f'{STATIC_INPUTS[0]} (here {self.static_input}) is for {", ".join(STATIC_INPUT_GRIDS)}'
            )
        if self.table != DEFAULT_TABLE:
            raise ValueError(
                f'{grid} compares StaticLM with families built on potion-base-8M: another table (here {self.table}) '
                f'is for {", ".join(STATIC_INPUT_GRIDS)}'
            )
        if self.static_input_lr != 1:
            raise ValueError(
                f"{grid} compares StaticLM with families at the body's rate: another input rate (here "
                f'{self.static_input_lr:g}) is for {", ".join(STATIC_INPUT_GRIDS)}'
            )

    def optimisation_flags(self) -> str:
        return (
            f'--adam_beta1 {self.adam_beta1} --adam_beta2 {self.adam_beta2} --weight_decay {self.weight_decay} '
            f'--max_grad_norm {self.max_grad_norm}'
        )

    @property
    def checkout(self) -> str:
        """The checkout in the run root that the model config lies in, from which a run also reads its train config
        and a family its own model config."""
        return Path(self.model_config).parts[0]

    def config(self, size: Size, family: Family = FAMILIES['static']) -> str:
        if family.config:
            return f'{self.checkout}/{family.config.format(size=size.name)}'
        return self.model_config.format(size=size.name)

    def overrides(self, size: Size, family: Family = FAMILIES['static']) -> str:
        template = BODY_DEFAULTS[family.body][1] if family.config and family.body else self.size_overrides
        assert template is not None  # set by __post_init__
        text = template.format(
            d=size.d_model,
            layers=size.n_layer,
            heads=size.heads,
            ffn=size.intermediate,
            lstm_layers=size.lstm_layers(),
            deep_layers=ARCH3_LOOPS * size.n_layer,
        )
        if self.context == CONTEXT:
            return text
        return ','.join(part for part in (text, f'max_position_embeddings={self.context}') if part)

    def schedule_flags(self, total_steps: int) -> str:
        return schedule_flags(self.schedule, total_steps)

    def flops_per_token(self, size: Size, family: str = 'static') -> int:
        chosen = TABLES[self.table]
        small = SMALL_DIM if self.static_input == 'static_small' else 0
        return size.flops_per_token(self.body, family, chosen.vocab, chosen.width, small, context=self.context)


def schedule_flags(schedule: str, total_steps: int) -> str:
    """CLI scheduler flags for `cosine:<floor>` or `wsd:<share>` over `total_steps` steps."""
    kind, sep, value = schedule.partition(':')
    if not sep or not value:
        raise ValueError(f'schedule {schedule!r} is neither cosine:<floor> nor wsd:<share>')
    share = float(value)
    if kind == 'cosine':
        return f'--lr_scheduler_type cosine_with_min_lr --lr_scheduler_kwargs {{"min_lr_rate":{share}}}'
    if kind == 'wsd':
        decay = round(share * total_steps)
        kwargs = f'{{"num_decay_steps":{decay},"decay_type":"linear","min_lr_ratio":0.0}}'
        return f'--lr_scheduler_type warmup_stable_decay --lr_scheduler_kwargs {kwargs}'
    raise ValueError(f'schedule {schedule!r} is neither cosine:<floor> nor wsd:<share>')


DOWNSTREAM = '--downstream_eval_suite training_wide'


def by_log_width(measured: Mapping[str, float]) -> dict[str, float]:
    """`measured` (sizes in order of width) at every size: a size between two measured ones on the straight line
    through them in log value against log d_model, a power law of the width between neighbours."""
    widths = np.log([SIZE[name].d_model for name in measured])
    values = np.interp(np.log([size.d_model for size in SIZES]), widths, np.log(list(measured.values())))
    return {size.name: float(np.exp(value)) for size, value in zip(SIZES, values, strict=True)}


@dataclass(frozen=True)
class A100Speed:
    """A body's costs on an A100 80GB, by size, which set how many in-training downstream points a run can afford
    (`first_step_for`): steady training throughput, the seconds of one `training_wide` point, and the seconds spent
    once (lm_eval's task index, the first loading of the datasets)."""

    tokens_per_second: dict[str, float]
    point_seconds: dict[str, float]
    setup_seconds: float


LFM2_SPEED = A100Speed(
    {
        'S0': 1.234e6,
        'S1': 979e3,
        'S2': 820e3,
        'S3': 616e3,
        'S4': 496e3,
        'S5': 346e3,
        'S6': 224e3,
        'S7': 151e3,
    },
    {f'S{i}': 21.0 for i in range(8)},
    40.0,
)
"""Medians of the scored lfm2 sweep runs (the Llama body's throughput measured within 6%); the point at S2 (job 83226:
20.9-22.1 s a point, the first 62 s)."""
A100_SPEED = {
    'lfm2': LFM2_SPEED,
    'llama': LFM2_SPEED,
    'rwkv7': A100Speed(
        {
            name: 128 * 2048 / seconds
            for name, seconds in by_log_width(
                {'S0': 0.181, 'S2': 0.391, 'S4': 0.743, 'S5': 1.268, 'S7': 2.973}
            ).items()
        },
        by_log_width({'S0': 22.7, 'S2': 24.1, 'S4': 32.5, 'S7': 35.4}),
        80.0,
    ),
}
"""The recipe's body -> its costs (`A100Speed`). RWKV-7's: compiled steps of 128 x 2,048 as 4 x 32 (readiness jobs
86806 and 86807), at every context, and the points of its runs' in-training `training_wide` evaluations, the first
of which took 97-103 s with its setup (its rate study at 1.41B, jobs 86796-87109); the sizes not measured lie between the measured ones (`by_log_width`)."""
DEV_BLOCKS = TOKENISATIONS['8m'].dev_blocks
"""The dev set: the first 4,033 blocks of 512 of the held-out file; at a longer context, as many of its joined blocks
as these hold whole (1,008 of 2,048, the first 4,032 stored blocks), so that every context scores the same tokens."""


def eval_batch(dev: int, context: int) -> int:
    """The dev evaluation's batch: 64 at 512 (4,033 blocks, which no batch near 64 divides, leave a last batch of
    one); at a longer context the largest batch up to 64 that divides the dev set, so that every batch has one shape
    and `torch_compile` compiles the evaluation once (1,008 at 2,048: 63)."""
    if context == CONTEXT:
        return 64
    return max(b for b in range(1, 65) if dev % b == 0)


def common_flags(context: int = CONTEXT, tokenisation: Tokenisation = TOKENISATIONS['8m']) -> str:
    """The flags every run of a context and tokenisation shares; above 512 the stored blocks are read joined
    (`join_token_blocks`)."""
    if context % CONTEXT:
        raise ValueError(f'context {context} is not a multiple of the stored blocks of {CONTEXT}')
    joined = ' --join_token_blocks true' if context != CONTEXT else ''
    dev = tokenisation.dev_blocks * CONTEXT // context
    return (
        f'--validation_blocks {tokenisation.blocks.format("007")} --block_size {context}{joined} --num_train_epochs 1 '
        '--dataloader_drop_last true --bf16 true --torch_compile true '
        f'--eval_strategy steps --max_eval_samples {dev} --per_device_eval_batch_size {eval_batch(dev, context)} '
        f'{DOWNSTREAM} --logging_steps 32 --dataloader_num_workers 2 --max_train_hours 3.25 --checkpoint_hours 1'
    )


COMMON = common_flags()


def run_flags(
    size: Size,
    budget: str,
    lr: float,
    recipe: Recipe = Recipe(),
    family: Family | None = None,
    max_steps: int | None = None,
    downstream: bool = True,
    processes: int = 1,
) -> str:
    """Flags of one run on `processes` GPUs (DDP, the step's sequences split evenly over them): the family's layers, body, data budget (the first blocks of the training file, one epoch),
    warmup, rate, and the evaluations: dev CE 20 times, and the `training_wide` downstream suite at steps evenly
    spaced in log tokens, as many as cost under 3% of the run on an A100 and at least two (not without
    `downstream`). `max_steps` (of 128 x 512) shortens the run to its first blocks, schedule and
    warmup included (canaries). Without `family`, the recipe's StaticLM.

    A run names only the block directories its budget reaches, so that it checks no more blocks than it reads.
    """
    family = recipe.static if family is None else family
    if family.table.tokens != recipe.tokenisation_name:
        raise ValueError(
            f'the family reads {family.table.model}, the recipe the tokens of {TABLES[recipe.table].model}'
        )
    stored = (steps(budget) if max_steps is None else max_steps) * BATCH  # the budget's blocks of 512
    samples = stored * CONTEXT // recipe.context  # the budget's sequences of the recipe's context, whatever the batch
    total = samples // recipe.batch
    text = recipe.overrides(size, family)
    overrides = f'--text_config_overrides {text} ' if text else ''
    files = train_files(samples, recipe.context, directory_table(budget, recipe.tokenisation))
    eval_steps = max(1, math.ceil(total / 20))
    if recipe.context == CONTEXT:
        micro = min(MICRO_BATCH.get(size.name, recipe.batch), recipe.batch // processes)
    else:  # at most the 128 sequences measured per pass, whatever the batch
        micro = min(MICRO_BATCH_LONG[recipe.body].get(size.name, BATCH), recipe.batch // processes)
    if recipe.batch % (micro * processes):
        raise ValueError(
            f'a batch of {recipe.batch} is not a whole number of micro-batches of {micro} on {processes} GPUs at '
            f'{size.name}'
        )
    batch = (
        f' --per_device_train_batch_size {micro} --gradient_accumulation_steps {recipe.batch // (micro * processes)}'
    )
    multiple = recipe.warmup_multiple
    if multiple is not None:  # a number of tokens, the same at every batch and context
        warmup_tokens = warmup_steps(size, stored // BATCH, recipe.body, recipe.static, multiple) * TOKENS_PER_STEP
        warmup = max(1, warmup_tokens // (recipe.batch * recipe.context))
    else:
        warmup = int(recipe.warmup)
    if warmup >= total:
        raise ValueError(f'a warmup of {warmup} steps does not end within the {total} steps of the run at {size.name}')
    kind, _, share = recipe.schedule.partition(':')
    if recipe.warmup != WARMUP_RULE and kind == 'wsd' and warmup + round(float(share) * total) > total:
        raise ValueError(
            f'a warmup of {warmup} steps runs into the decay of {recipe.schedule} over the {total} steps of the run '
            f'at {size.name}'
        )
    speed = A100_SPEED[recipe.body]
    first = first_step_for(
        total,
        samples * recipe.context / speed.tokens_per_second[size.name],
        point_seconds=speed.point_seconds[size.name],
        setup_seconds=speed.setup_seconds,
    )
    return (
        f'{family.flags()} '
        f'--train_blocks {" ".join(recipe.tokenisation.blocks.format(file) for file in files)} '
        f'--config_name {recipe.config(size, family)} {overrides}{recipe.schedule_flags(total)} '
        f'--max_train_samples {samples} --warmup_steps {warmup} '
        f'{recipe.optimisation_flags()} '
        f'--learning_rate {lr:.3e} '
        f'--eval_steps {eval_steps}' + (f' --downstream_eval_first_step {first}' if downstream else '') + batch
    )


def _cell_grid(
    name: str,
    group: str,
    budget: str,
    families: Sequence[str],
    sizes: Sequence[Size],
    rate: Callable[[Size, str], float],
    recipe: Recipe,
    seeds: Sequence[int] = (0,),
    lr_multipliers: Mapping[str, float] | None = None,
    input_lr_multipliers: Sequence[float] = (),
    data_seeds: Sequence[int] = (),
    max_steps: int | None = None,
    registry: Mapping[str, Family] | None = None,
    downstream: bool = True,
    processes: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """A grid of `families` (names in `registry`) x `sizes` at one budget, each run at `rate(size, family)`, with the
    axes that are given: rates `lr_multipliers` (label: factor) times that (`lr`), the input layer's rate a multiple of
    the rest (`inlr`), data orders (`data`), and seeds (`seed`: the initialisation, and the data order where no data axis is given). An axis that is not given is left out,
    so that the names of the runs without it stay as they were. Without `downstream`, no downstream suite. Without
    `registry`, the recipe's (`Recipe.families`)."""
    registry = recipe.families if registry is None else registry
    unknown = sorted(set(families) - set(registry))
    if unknown:
        raise ValueError(f'unknown families {unknown}; choose from {sorted(registry)}')
    without_donor = [name for name in families if '{donor}' in registry[name].start]
    if without_donor:
        raise ValueError(f'{without_donor} start from a donor run: write them with grid column --donor')
    if recipe.static_input != 'static' and set(families) & set(INIT_FAMILIES):
        raise ValueError(f'{INIT_FAMILIES} change the start of StaticLM with the static input: --static_input static')
    if recipe.static_input != 'static' and 'static-normperm' in families:
        raise ValueError('static-normperm permutes the table of StaticLM with the static input: --static_input static')
    if recipe.static_input_lr != 1:
        if 'static' not in families:
            # The option would rename the runs without changing one of them.
            raise ValueError(f'static_input_lr sets the input rate of static, which the grid lacks: {list(families)}')
        if input_lr_multipliers:
            raise ValueError(
                f'the recipe sets the input rate of static ({recipe.static_input_lr:g}): an inlr axis would give its '
                'runs a second one'
            )
        if set(families) & set(INIT_FAMILIES):
            # They are StaticLM with another start, held against it: at the body's input rate they would differ twice.
            raise ValueError(f'{INIT_FAMILIES} are compared with static: not with another input rate of static')
        if 'static-normperm' in families:
            # It differs from static by its table alone; the input rate goes to static only.
            raise ValueError('static-normperm is compared with static: not with another input rate of static')
    multipliers: list[tuple[str | None, float]] = list((lr_multipliers or {}).items())
    multipliers = multipliers or [(None, 1.0)]
    rules: list[dict[str, Any]] = []
    # The rate of a cell depends on its size and family, so the flags of each come from a rule.
    for size in sizes:
        for family in families:
            for label, multiplier in multipliers:
                when = {'size': [size.name], 'family': [family]} | ({'lr': [label]} if label else {})
                lr = rate(size, family) * multiplier
                gpus = (processes or {}).get(size.name, 1)
                flags = run_flags(size, budget, lr, recipe, registry[family], max_steps, downstream, gpus)
                if family == 'static' and recipe.static_input_lr != 1:
                    flags += f' --input_lr_multiplier {recipe.static_input_lr}'
                rules.append({'when': when, 'flags': flags})
    axes: dict[str, dict[str, str]] = {'family': dict.fromkeys(families, ''), 'size': {s.name: '' for s in sizes}}
    if lr_multipliers:
        axes['lr'] = dict.fromkeys(lr_multipliers, '')
    if input_lr_multipliers:
        axes['inlr'] = {f'in{m:g}': f'--input_lr_multiplier {m:g}' for m in input_lr_multipliers}
    if data_seeds:
        axes['data'] = {f'd{seed}': f'--data_seed {seed}' for seed in data_seeds}
    # A run's seed sets its initialisation and, unless a data axis gives its own, its data order: say both.
    data = '' if data_seeds else ' --data_seed {seed}'
    axes['seed'] = {f's{seed}': f'--seed {seed}' + data.format(seed=seed) for seed in seeds}
    if any(size.name == 'S7' for size in sizes):
        # The largest body is the last tier: launched once everything else is in.
        rules.append({'when': {'size': ['S7']}, 'tier': 1})
    return {
        'name': name,
        'group': group,
        'entry': 'research',
        'evals': str(recipe.context),
        'train_config': f'{recipe.checkout}/research/config/grid/base.yaml',
        'flags': common_flags(recipe.context, recipe.tokenisation)
        if downstream
        else common_flags(recipe.context, recipe.tokenisation).replace(f' {DOWNSTREAM}', ''),
        'axes': axes,
        'rules': rules,
    }


def extension_steps(extend: tuple[str, ...]) -> dict[str, float]:
    """The rates beyond the sweep's ends that `extend` asks for (`<family>:<size>:<high|low>`, repeated for a further
    step), as labels and multipliers: each step a factor of sqrt(2) past the last, `x2.83`, `x4`, ... or `x0.35`,
    `x0.25`, ...; the labels of `LR_MULTIPLIERS` keep their runs' names."""
    steps: dict[str, float] = {}
    for side in ('high', 'low'):
        most = max((extend.count(item) for item in extend if item.endswith(f':{side}')), default=0)
        for step in range(1, most + 1):
            multiplier = (2.0 if side == 'high' else 0.5) * (2**0.5 if side == 'high' else 2**-0.5) ** step
            steps[f'x{multiplier:.3g}'] = multiplier
    return steps


def lr_sweep_grid(
    budget: str = '0.353',
    recipe: Recipe = Recipe(),
    families: Sequence[str] = GRID_FAMILIES,
    extend: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Pilot P1: every size, the families, five rates a factor of about sqrt(2) apart around the size's centre, and
    the steps past either end that `extend` asks for (`<family>:<size>:<high|low>` once per step), where a size's best
    rate sat at an end of its sweep.

    Raises:
        ValueError: An `extend` item names a family not in the sweep, an unknown size or side.
    """
    for item in extend:
        family, size_name, side = (item.split(':') + ['', '', ''])[:3]
        if family not in families or size_name not in SIZE or side not in ('high', 'low'):
            raise ValueError(f'extend item {item!r} is not <family>:<size>:<high|low> of a family of the sweep')
    extra = extension_steps(extend)
    grid = _cell_grid(
        f'p1lr_d{budget}_{recipe.tag}',
        'p1-pilot',
        budget,
        families,
        SIZES,
        lambda size, family: lr_centre(size, recipe.body, recipe.lr_centre, recipe.lr_exponent, recipe.static),
        recipe,
        lr_multipliers=LR_MULTIPLIERS | extra,
    )
    # An extension step runs only for the family and size that asked for it, as far as it asked.
    for family in families:
        for size in SIZES:
            for side in ('high', 'low'):
                wanted = extend.count(f'{family}:{size.name}:{side}')
                side_labels = [label for label, m in extra.items() if (m > 2) == (side == 'high')]
                ordered = sorted(side_labels, key=lambda label: abs(math.log(extra[label])))
                skipped = ordered[wanted:]
                if skipped:
                    grid['rules'].append(
                        {'when': {'family': [family], 'size': [size.name], 'lr': skipped}, 'skip': True}
                    )
    return grid


def _fitted_rate(
    fit: dict[str, Any], recipe: Recipe, registry: Mapping[str, Family] | None = None
) -> Callable[[Size, str], float]:
    """A family's rate (a name in `registry`, by default the recipe's) from its law's fit, read at the family's own
    trained count, or at that of the family its `rate_at` names.

    Raises:
        ValueError: `fit` was fitted on a sweep of another recipe.
    """
    registry = recipe.families if registry is None else registry
    if fit.get('recipe_tag') not in (None, recipe.tag):
        raise ValueError(
            f'the rate law was fitted on the sweep of recipe {fit["recipe_tag"]}, not {recipe.tag}; give the '
            "sweep's recipe options too (body, model_config, size_overrides, schedule, lr_centre, lr_exponent, "
            'context, batch, static_input, table, warmup, static_input_lr)'
        )

    def rate(size: Size, name: str) -> float:
        family = registry[name]
        if family.law not in fit:
            raise ValueError(
                f'{name} reads the rate law of {family.law}, which the fit lacks: sweep {family.law} first'
            )
        counted = registry[family.rate_at] if family.rate_at else family
        return fitted_lr(fit[family.law], counted.trainable(size, recipe.body))

    return rate


def fit_tag(
    fit: dict[str, Any], families: Sequence[str] = GRID_FAMILIES, registry: Mapping[str, Family] = FAMILIES
) -> str:
    """Six hex digits of the rate laws that `families` (names in `registry`) read (each law's slope and intercept), in the name of every run
    of a grid at fitted rates: a refit of those laws gives other names, so runs at the old rates are never taken as runs
    of the new; a law the grid does not read (one swept later for another family) leaves the names as they were."""
    read = {registry[name].law for name in families if name in registry}  # an unknown name: _cell_grid refuses it
    laws = {
        law: {key: float(value[key]) for key in ('slope', 'intercept')}
        for law, value in sorted(fit.items())
        if law in read and isinstance(value, dict) and 'slope' in value
    }
    return 'f' + hashlib.sha256(json.dumps(laws, sort_keys=True).encode()).hexdigest()[:6]


def column_grid(
    budget: str,
    fit: dict[str, Any],
    seeds: tuple[int, ...] = (0,),
    recipe: Recipe = Recipe(),
    families: Sequence[str] = GRID_FAMILIES,
    sizes: Sequence[Size] = SIZES,
    lr_multipliers: Sequence[str] = (),
    input_lr_multipliers: Sequence[float] = (),
    data_seeds: Sequence[int] = (),
    processes: Mapping[str, int] | None = None,
    donor: str | None = None,
) -> dict[str, Any]:
    """One data budget of the grid, each family at its law's fitted rate (sizes in `processes` on that many GPUs); the optional axes of `_cell_grid` add the
    checks of the rate (`lr_multipliers`, `input_lr_multipliers`) and of the data order (`data_seeds`). `donor` is the
    directory (in the run root) of the saved run that the families with a `start` start from.

    Raises:
        ValueError: `fit` was fitted on a sweep of another recipe, or lacks the law a family reads; or `donor` is given
            without a family that reads it, or is not a path inside the run root.
    """
    registry, name = recipe.families, f'p1_d{budget}_{recipe.tag}_{fit_tag(fit, families)}'
    if donor is not None:
        path = Path(donor)
        if path.is_absolute() or donor.startswith('~') or '..' in path.parts:
            # A grid file goes to W&B and may be committed: it names files inside the run root only.
            raise ValueError(f'donor must be a path inside the run root: {donor}')
        if re.search(r'[\s{}]', donor):
            raise ValueError(f'donor must be one word without braces: {donor!r}')
        others = [family for family in families if family in registry and '{donor}' not in registry[family].start]
        if others or not families:
            # The donor's hash renames every run of the grid: the others would train again under new names.
            raise ValueError(
                f'a grid with a donor takes only families that start from one (transplant-*, foreign-*), not {others}'
            )
        kinds = {'--transplant_layer_only' in registry[family].start for family in families if family in registry}
        if len(kinds) > 1:
            # Each kind needs its own donor: a StaticLM for transplant-*, a model of another input for foreign-*.
            raise ValueError(
                f'transplant-* and foreign-* start from different donors: write them apart, not {families}'
            )
        if len(sizes) != 1:
            # A donor has one size; a receiver of another would fail as soon as it starts.
            raise ValueError(f'a donor run has one size: give one with --sizes, not {[s.name for s in sizes]}')
        registry = {label: replace(f, start=f.start.format(donor=donor)) for label, f in registry.items()}
        # Another donor gives other run names, so that a finished run of one is never taken for a run of another.
        name += '_from' + hashlib.sha256(donor.encode()).hexdigest()[:6]
    return _cell_grid(
        name,
        'p1-grid',
        budget,
        families,
        sizes,
        _fitted_rate(fit, recipe, registry),
        recipe,
        seeds,
        {label: LR_MULTIPLIERS[label] for label in lr_multipliers},
        input_lr_multipliers,
        data_seeds,
        processes=processes,
        registry=registry,
    )


def rate_grid(
    budget: str,
    rates: Mapping[str, float],
    recipe: Recipe = Recipe(),
    families: Sequence[str] = ('static',),
    lr_multipliers: Sequence[str] = (),
    processes: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """One budget at rates given by size (`rates`: size name -> learning rate) rather than read from a fit, for every
    family, with multiples of those rates (`lr_multipliers`, labels of `LR_MULTIPLIERS`) as an axis; sizes in
    `processes` on that many GPUs. The first look at another table runs it at the best rates measured for
    potion-base-8M. The grid's name carries a hash of the rates, so that runs at other rates never take their place.

    Raises:
        ValueError: A size is unknown or a rate is not positive.
    """
    unknown = sorted(set(rates) - set(SIZE))
    if unknown or any(rate <= 0 for rate in rates.values()):
        raise ValueError(f'rates need known sizes and positive rates, got {dict(rates)}')
    text = json.dumps({name: float(rate) for name, rate in sorted(rates.items())})
    return _cell_grid(
        f'p1rate_d{budget}_{recipe.tag}_q{hashlib.sha256(text.encode()).hexdigest()[:6]}',
        'p1-rates',
        budget,
        families,
        [SIZE[name] for name in SIZE if name in rates],
        lambda size, family: rates[size.name],
        recipe,
        lr_multipliers={label: LR_MULTIPLIERS[label] for label in lr_multipliers},
        processes=processes,
    )


SNAPSHOT_FRACTIONS = (0.0226, 0.0452, 0.0904, 0.181, 0.362, 0.723)
"""Where the longest run keeps its weights: six points a factor 2 apart in tokens, 11.3B to 362B of 0.5T, the second
and third at the grid's two largest budgets (22.6B and 45.2B); its final weights are the run's own."""


def flagship_grid(
    fit: dict[str, Any],
    recipe: Recipe = Recipe(),
    families: Sequence[str] = ('static',),
    size: str = 'S3',
    gpus: int = 2,
) -> dict[str, Any]:
    """The longest run: `size` at 0.5T tokens of its own data at the fitted rate, on `gpus` GPUs under DDP, in jobs of
    the week's partition (195 hours each, a checkpoint every hour), keeping weights at `SNAPSHOT_FRACTIONS` and the full
    state at 90% of the run (from which a later run branches), and scoring the in-training downstream suite from step 64
    on (31 points, as `first_step_for` chooses).

    Raises:
        FileNotFoundError: the longest run's tokens are not listed yet (`FLAGSHIP_TABLE`).
    """
    grid = _cell_grid(
        f'p1flag_d500_{recipe.tag}_{fit_tag(fit, families)}',
        'p1-flagship',
        '500',
        families,
        [SIZE[size]],
        _fitted_rate(fit, recipe),
        recipe,
        processes={size: gpus},
    )
    fractions = ' '.join(f'{f:g}' for f in SNAPSHOT_FRACTIONS)
    grid['flags'] = grid['flags'].replace('--max_train_hours 3.25', '--max_train_hours 195') + (
        f' --weight_snapshot_fractions {fractions} --kept_checkpoint_fractions 0.9'
    )
    return grid


def ablation_grid(
    fit: dict[str, Any], seeds: tuple[int, ...] = (0, 1, 2), recipe: Recipe = Recipe()
) -> dict[str, Any]:
    """The ablation table (E7) under the grid's protocol: `ABLATION_FAMILIES` at S2, 0.706B, at fitted rates.

    Raises:
        ValueError: The recipe gives StaticLM another input (`Recipe.require_default_input`).
    """
    recipe.require_default_input('ablation')
    return _cell_grid(
        f'p1abl_d0.706_{recipe.tag}_{fit_tag(fit, ABLATION_FAMILIES)}',
        'p1-ablation',
        '0.706',
        ABLATION_FAMILIES,
        [SIZE['S2']],
        _fitted_rate(fit, recipe),
        recipe,
        seeds,
    )


def objective_grid(seeds: tuple[int, ...] = (0, 1, 2), recipe: Recipe = Recipe()) -> dict[str, Any]:
    """The objective ablations against their control, read before the grid launches: StaticLM (`static`) and
    `OBJECTIVE_FAMILIES` at S2, 0.706B, all at the sweep's centre rate, so that the runs differ only by the
    objective.

    Raises:
        ValueError: The recipe gives StaticLM another input (`Recipe.require_default_input`).
    """
    recipe.require_default_input('objective')
    return _cell_grid(
        f'p1obj_d0.706_{recipe.tag}',
        'p1-objectives',
        '0.706',
        ('static', *OBJECTIVE_FAMILIES),
        [SIZE['S2']],
        lambda size, family: lr_centre(size, recipe.body, recipe.lr_centre, recipe.lr_exponent, recipe.static),
        recipe,
        seeds,
    )


def canary_grid(
    families: Sequence[str],
    max_steps: int = 300,
    recipe: Recipe = Recipe(),
    input_lr_multipliers: Sequence[float] = (),
    data_seeds: Sequence[int] = (),
) -> dict[str, Any]:
    """Short runs at S2 that check that each family trains and is scored end to end: the first `max_steps` steps of
    the 0.706B budget, its schedule shortened to them, at the sweep's centre rate (no fit needed)."""
    return _cell_grid(
        f'p1canary{max_steps}_{recipe.tag}',
        'p1-controls-canary',
        '0.706',
        families,
        [SIZE['S2']],
        lambda size, family: lr_centre(size, recipe.body, recipe.lr_centre, recipe.lr_exponent, recipe.static),
        recipe,
        input_lr_multipliers=input_lr_multipliers,
        data_seeds=data_seeds,
        max_steps=max_steps,
    )


ARCH2_RATES = {
    'x0.354': 0.5 * 2**-0.5,
    'x0.5': LR_MULTIPLIERS['x0.5'],
    'x0.71': LR_MULTIPLIERS['x0.71'],
    'x1': 1.0,
    'x1.41': LR_MULTIPLIERS['x1.41'],
    'x2': 2.0,
    'x2.83': 2.0 * 2**0.5,
    'x4': 4.0,
    'x5.66': 4.0 * 2**0.5,
}
"""The rates of the round-2 pilots, as multiples of the sweep's centre; the labels and values of the sweep's own runs
(`LR_MULTIPLIERS`, `extension_steps`), so that a pilot's rate is one of the references'. The steps below x0.71 are
for bodies whose best rate sits at the low end of their three (the Llama body's StaticLM)."""
ARCH2_DEFAULT_RATES = {'static': ('x1', 'x2', 'x4'), 'twin': ('x0.71', 'x1.41', 'x2.83')}
"""Three rates a factor of 2 apart, spanning the best rate of the lfm2 sweep at S2 (StaticLM x2.83, between x2 and
x4, where the sweep's loss is within 0.008; twin x1.41, at the middle), on rates the sweep ran so that its runs
are the references at the same three rates (StaticLM x1, x2, x4 all ran; the twin's x2.83 is one pilot run)."""


def arch2_grid(
    families: Sequence[str],
    budget: str = '0.353',
    sizes: Sequence[Size] = (SIZE['S2'],),
    rates: Mapping[str, Sequence[str]] = ARCH2_DEFAULT_RATES,
    seeds: tuple[int, ...] = (0,),
    recipe: Recipe = Recipe(),
) -> dict[str, Any]:
    """The round-2 pilots (`p1-arch-exploration-2.md` section 7): round-2 families at the sweep's recipe and budget,
    each family at the rates its law's entry of `rates` names (multiples of the sweep's centre, `ARCH2_RATES`).

    Raises:
        ValueError: A family is not a round-2 family, or a rate label is unknown, or the recipe gives StaticLM another
            input (`Recipe.require_default_input`).
    """
    recipe.require_default_input('arch2')
    allowed = (*ARCH2_FAMILIES, *ARCH2_REFERENCES, *ARCH2_PROBES)
    return _pilot_grid('p1arch2', 'p1-arch2', allowed, families, budget, sizes, rates, seeds, recipe)


ARCH3_DEFAULT_RATES = {'static': ('x0.5', 'x0.71'), 'twin': ('x0.71',)}
"""The rates of the round-3 pilots under the cosine Llama sweep's recipe (centre 4e-3 at every size): StaticLM at
2.00e-3 and 2.84e-3, the sweep's two rates nearest the assessment's 2.14e-3 and 3.01e-3 (x0.71 and x1 of round 2's
centre), where the sweep's Llama StaticLM is best (x0.5) and second best (x0.71); the twin at the sweep's best twin
rate, x0.71. The sweep's own runs at these rates are the Llama references."""


def arch3_grid(
    families: Sequence[str],
    rates: Mapping[str, Sequence[str]] = ARCH3_DEFAULT_RATES,
    seeds: tuple[int, ...] = (0,),
    recipe: Recipe = Recipe(),
) -> dict[str, Any]:
    """The round-3 pilots (`p1-arch-exploration-3.md` section 6) at S2 and 0.353B: `ARCH3_FAMILIES`, and `static`
    and `twin` (the recipe's body) as references, each at the rates its law's entry of `rates` names.

    Raises:
        ValueError: A family is not a round-3 family or a reference, or a rate label is unknown, or the recipe gives
            StaticLM another input (`Recipe.require_default_input`).
    """
    recipe.require_default_input('arch3')
    allowed = (*ARCH3_FAMILIES, 'static', 'twin')
    return _pilot_grid('p1arch3', 'p1-arch3', allowed, families, '0.353', (SIZE['S2'],), rates, seeds, recipe)


def _pilot_grid(
    prefix: str,
    group: str,
    allowed: Sequence[str],
    families: Sequence[str],
    budget: str,
    sizes: Sequence[Size],
    rates: Mapping[str, Sequence[str]],
    seeds: tuple[int, ...],
    recipe: Recipe,
) -> dict[str, Any]:
    """Pilots of `families` (of `allowed`) at the sweep's recipe and centre, each at the `ARCH2_RATES` labels its
    law's entry of `rates` names."""
    unknown = sorted(set(families) - set(allowed))
    labels = {label for chosen in rates.values() for label in chosen}
    if unknown or labels - set(ARCH2_RATES):
        raise ValueError(f'families {unknown} or rates {sorted(labels - set(ARCH2_RATES))} are not of {group}')
    grid = _cell_grid(
        f'{prefix}_d{budget}_{recipe.tag}',
        group,
        budget,
        families,
        sizes,
        lambda size, family: lr_centre(size, recipe.body, recipe.lr_centre, recipe.lr_exponent, recipe.static),
        recipe,
        seeds,
        lr_multipliers={label: ARCH2_RATES[label] for label in ARCH2_RATES if label in labels},
    )
    for family in families:
        skipped = sorted(labels - set(rates[FAMILIES[family].law]))
        if skipped:
            grid['rules'].append({'when': {'family': [family], 'lr': skipped}, 'skip': True})
    return grid


def fitted_lr(fit: dict[str, float], trainable: int) -> float:
    return math.exp(fit['intercept'] + fit['slope'] * math.log(trainable))


def best_lr(points: list[tuple[float, float]]) -> tuple[float, bool]:
    """The rate at the minimum of a parabola fitted to (log rate, loss) (the swept argmin when the parabola has no
    minimum inside the range), and whether the swept argmin is an end of the range: then the sweep needs a step
    further out before its fit is read."""
    x = np.log([lr for lr, _ in points])
    y = np.array([loss for _, loss in points])
    argmin = int(np.argmin(y))
    at_edge = argmin in (0, len(y) - 1)
    a, b, _ = np.polyfit(x, y, 2)
    if a > 0 and x.min() <= -b / (2 * a) <= x.max():
        return float(math.exp(-b / (2 * a))), at_edge
    return float(math.exp(x[argmin])), at_edge


SWEEP_RUN = re.compile(r'^p1lr_d(?P<budget>[0-9.]+)_(?P<tag>r[0-9a-f]{6})_(?P<family>[a-z0-9-]+)_(?P<size>S[0-9]+)_')
RECIPE_COLUMNS = (
    'config_name',
    'lr_scheduler_type',
    'lr_scheduler_kwargs',
    'data',
    'adam_beta1',
    'adam_beta2',
    'weight_decay',
    'max_grad_norm',
    'max_train_samples',
)
"""Columns of the export that every row of a sweep must have, and that must agree within one family (the model
config with its size's name taken out: the lfm2 body has one file per size)."""


def recipe_values(row: dict[str, str]) -> tuple[str, ...]:
    values = {column: row.get(column) or '' for column in RECIPE_COLUMNS}
    values['config_name'] = re.sub(r'S[0-9]+', '{size}', values['config_name'])
    batch = int(row.get('per_device_train_batch_size') or 0) * int(row.get('gradient_accumulation_steps') or 1)
    return (*values.values(), str(batch))


def fit_family_lr(
    family: str, points: Mapping[str, list[tuple[float, float]]], params: Mapping[str, int]
) -> dict[str, Any]:
    """Fit `log LR* = intercept + slope log N_trainable` across complete size sweeps of `family`."""
    missing = sorted(size for size, p in points.items() if len(p) < len(LR_MULTIPLIERS))
    complete = {size: p for size, p in points.items() if size not in missing}
    if len(complete) < 3:
        raise ValueError(
            f'{family}: {len(complete)} sizes have a complete sweep, the fit needs at least 3; incomplete: {missing}'
        )
    best = {size: best_lr(sorted(p)) for size, p in complete.items()}
    n = [params[size] for size in sorted(best)]
    lr = [best[size][0] for size in sorted(best)]
    slope, intercept = np.polyfit(np.log(n), np.log(lr), 1)
    return {
        'slope': float(slope),
        'intercept': float(intercept),
        'incomplete_sizes': missing,
        'best': {
            size: {'lr': lr_, 'at_edge': edge, 'params_trainable': params[size]} for size, (lr_, edge) in best.items()
        },
    }


def fit_lr(rows: list[dict[str, str]], budget: str = '0.353') -> dict[str, Any]:
    """Per family, the best rate of each size's sweep and the line `log LR* = intercept + slope log N_trainable`
    through them, from the rows of `staticlms_research.export` (`run`, `learning_rate`, `dev_ce`,
    `params_trainable` and the recipe columns) of the runs of one `lr_sweep_grid(budget, recipe)`.

    Raises:
        ValueError: The rows hold sweeps of several recipes (run name tags), or rows of one sweep disagree on the
            model config, the schedule or the data path; or a family has fewer than 3 complete sizes.
    """
    sweep = [(match, row) for row in rows if (match := SWEEP_RUN.match(row['run'])) and match['budget'] == budget]
    tags = sorted({match['tag'] for match, _ in sweep})
    if len(tags) > 1:
        raise ValueError(
            f'the table holds sweeps of {len(tags)} recipes ({tags}); export one: --runs "p1lr_d{budget}_<tag>_*"'
        )
    result: dict[str, Any] = {'recipe_tag': tags[0] if tags else None}
    for match, row in sweep:
        missing_columns = [column for column in RECIPE_COLUMNS if not row.get(column)]
        if missing_columns:
            raise ValueError(f'{row["run"]} has no {missing_columns}: export it again with this code')
    for family in sorted({match['family'] for match, _ in sweep}):
        mine = [(match, row) for match, row in sweep if match['family'] == family]
        recipes = sorted({recipe_values(row) for _, row in mine})
        if len(recipes) > 1:
            differing = [
                name
                for index, name in enumerate([*RECIPE_COLUMNS, 'batch'])
                if len({recipe[index] for recipe in recipes}) > 1
            ]
            raise ValueError(f'{family}: the sweep mixes values of {differing}')
        points: dict[str, list[tuple[float, float]]] = {}
        params: dict[str, int] = {}
        for match, row in mine:
            points.setdefault(match['size'], []).append((float(row['learning_rate']), float(row['dev_ce'])))
            params[match['size']] = int(row['params_trainable'])
        if not points:
            continue
        result[family] = fit_family_lr(family, points, params)
    return result


KIND_OPTIONS = {
    'lr_sweep': {'budget', 'families', 'extend'},
    'column': {
        'budget',
        'lr_fit',
        'seeds',
        'families',
        'sizes',
        'lr_multipliers',
        'input_lr_multipliers',
        'data_seeds',
        'ddp',
        'donor',
    },
    'ablation': {'lr_fit', 'seeds'},
    'flagship': {'lr_fit', 'families', 'sizes', 'gpus'},
    'objective': {'seeds'},
    'canary': {'families', 'input_lr_multipliers', 'data_seeds', 'steps'},
    'arch2': {'budget', 'families', 'sizes', 'seeds', 'static_rates', 'twin_rates'},
    'arch3': {'families', 'seeds', 'static_rates', 'twin_rates'},
    'rates': {'budget', 'rates', 'families', 'lr_multipliers', 'ddp'},
}
"""The options of `grid` that each kind takes (the recipe's options apply to every kind)."""


def _size_rate(text: str) -> tuple[str, float]:
    size, _, rate = text.partition('=')
    try:
        return size, float(rate)
    except ValueError:
        raise argparse.ArgumentTypeError(f'{text!r} is not <size>=<learning rate>') from None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    grid = commands.add_parser('grid', help='Print a grid file.')
    grid.add_argument(
        'kind',
        choices=('lr_sweep', 'column', 'ablation', 'flagship', 'canary', 'objective', 'arch2', 'arch3', 'rates'),
    )
    grid.add_argument('--budget', choices=sorted(BUDGETS), default='0.353')
    grid.add_argument('--lr_fit', type=Path, help='The output of `fit`, for a column or the ablations.')
    grid.add_argument(
        '--seeds',
        type=int,
        nargs='+',
        help='Seeds of the initialisation and, without --data_seeds, of the data order (default: 0; the ablations 0 1 2).',
    )
    grid.add_argument('--families', nargs='+', choices=sorted(FAMILIES), help=f'Default: {" ".join(GRID_FAMILIES)}.')
    grid.add_argument('--sizes', nargs='+', choices=sorted(SIZE), help='A column at these sizes only.')
    grid.add_argument('--lr_multipliers', nargs='+', choices=list(LR_MULTIPLIERS), default=[], help='Column.')
    grid.add_argument(
        '--input_lr_multipliers', type=float, nargs='+', default=[], help="The input layer's rate over the rest."
    )
    grid.add_argument('--data_seeds', type=int, nargs='+', default=[], help='Data orders (--data_seed).')
    grid.add_argument(
        '--ddp', action='store_true', help='Column: the sizes of PROCESSES_LONG on that many GPUs (above 512 tokens).'
    )
    grid.add_argument('--steps', type=int, default=300, help='Steps of a canary.')
    grid.add_argument(
        '--gpus',
        type=int,
        choices=(1, 2),
        help='Flagship: GPUs of one node under DDP, the step split over them (default 2).',
    )
    grid.add_argument(
        '--rates', nargs='+', type=_size_rate, help='rates: <size>=<learning rate>, one per size (S0=3.5e-3 ...).'
    )
    grid.add_argument(
        '--donor',
        help='Column: the saved run (run-root relative) that the transplant-* and foreign-* families start from.',
    )
    for law, chosen in ARCH2_DEFAULT_RATES.items():
        grid.add_argument(
            f'--{law}_rates',
            nargs='+',
            choices=list(ARCH2_RATES),
            help=f'arch2, arch3: {law} rates (arch2: {" ".join(chosen)}; arch3: '
            f'{" ".join(ARCH3_DEFAULT_RATES[law])}).',
        )
    grid.add_argument('--body', choices=BODIES, default=Recipe.body)
    grid.add_argument('--model_config', default='', help="A model config other than the body's ({size}: S0-S7).")
    grid.add_argument('--size_overrides', help="text_config_overrides of a size other than the body's.")
    grid.add_argument('--schedule', default=Recipe.schedule, help='cosine:<floor> or wsd:<decay share>.')
    grid.add_argument('--lr_centre', type=float, default=Recipe.lr_centre, help="The sweep's centre at 12.85M.")
    grid.add_argument('--lr_exponent', type=float, default=Recipe.lr_exponent, help='The centre scales as N^this.')
    grid.add_argument(
        '--context', type=int, default=Recipe.context, help='Tokens per sequence (stored blocks joined).'
    )
    grid.add_argument('--batch', type=int, default=Recipe.batch, help='Sequences per optimizer step.')
    grid.add_argument(
        '--static_input', choices=STATIC_INPUTS, default=Recipe.static_input, help="StaticLM's input layer (INPUTS)."
    )
    grid.add_argument(
        '--table', choices=sorted(TABLES), default=Recipe.table, help="StaticLM's static table (TABLES)."
    )
    grid.add_argument(
        '--warmup',
        default=Recipe.warmup,
        help="tokens (min(StaticLM's trained tokens, 20%% of the run)), tokens:K (K times those tokens, the same "
        'cap) or a number of optimizer steps.',
    )
    grid.add_argument(
        '--static_input_lr',
        type=float,
        default=Recipe.static_input_lr,
        help='The rate of the input layer of the family static over the rest (--input_lr_multiplier; 1: no flag).',
    )
    grid.add_argument(
        '--extend', nargs='+', default=[], help='Sweep steps past an end: <family>:<size>:<high|low>, once per step.'
    )
    table = commands.add_parser('table', help='Print the ladder: parameters and FLOPs per token of each size.')
    table.add_argument('--body', choices=BODIES, default=Recipe.body)
    table.add_argument('--static_input', choices=STATIC_INPUTS, default=Recipe.static_input)
    table.add_argument('--table', choices=sorted(TABLES), default=Recipe.table)
    table.add_argument('--context', type=int, default=Recipe.context)
    configs = commands.add_parser('configs', help='Write the model config of every size of the lfm2 body.')
    configs.add_argument('output_dir', type=Path)
    arch2_configs = commands.add_parser('arch2-configs', help='Write the model configs of the round-2 bodies.')
    arch2_configs.add_argument('output_dir', type=Path)
    fit = commands.add_parser('fit', help='Fit the learning rate to size from an exported table of the LR sweep.')
    fit.add_argument('table', type=Path)
    fit.add_argument('--budget', choices=sorted(BUDGETS), default='0.353')
    args = parser.parse_args(argv)
    if args.command == 'table':
        body = args.body
        ladder = Recipe(args.body, static_input=args.static_input, table=args.table, context=args.context)
        static, twin = ladder.static, ladder.families['twin']
        print('size\td_model\tn_layer\theads\tffn\tN_body\ttrainable_static\ttrainable_twin\tMFLOP_per_token')
        for size in SIZES:
            if body == 'rwkv7':
                ffn = size.arch2_text_config(body)['intermediate_size']
            else:
                ffn = size.intermediate if body == 'llama' else size.lfm2_intermediate()
            flops = ladder.flops_per_token(size, 'static')
            print(
                f'{size.name}\t{size.d_model}\t{size.n_layer}\t{size.heads}\t{ffn}\t{size.body(body)}\t'
                f'{static.trainable(size, body)}\t{twin.trainable(size, body)}\t{flops / 1e6:.1f}'
            )
        return
    if args.command == 'configs':
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for size in SIZES:
            for model_type in LFM2_TYPES:
                name = model_type.replace('lfm2', 'lm_lfm2', 1)
                path = args.output_dir / f'{name}_{size.name}.json'
                path.write_text(json.dumps(size.lfm2_config(model_type), indent=2) + '\n')
                print(path)
        return
    if args.command == 'arch2-configs':
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for body in ARCH2_BODIES:
            for size in SIZES:
                path = args.output_dir / Path(ARCH2_CONFIG.format(body=body).format(size=size.name)).name
                path.write_text(json.dumps(size.arch2_config(body), indent=2) + '\n')
                print(path)
        return
    if args.command == 'fit':
        rows = list(csv.DictReader(args.table.open()))
        json.dump(fit_lr(rows, args.budget), sys.stdout, indent=2)
        print()
        return
    try:
        recipe = Recipe(
            args.body,
            args.model_config,
            args.size_overrides,
            args.schedule,
            lr_centre=args.lr_centre,
            lr_exponent=args.lr_exponent,
            context=args.context,
            batch=args.batch,
            static_input=args.static_input,
            table=args.table,
            warmup=args.warmup,
            static_input_lr=args.static_input_lr,
        )
        recipe.schedule_flags(1)  # fails here on a malformed schedule
        if args.kind not in STATIC_INPUT_GRIDS:
            recipe.require_default_input(args.kind)
    except ValueError as error:
        parser.error(str(error))
    families = tuple(args.families or GRID_FAMILIES)
    # An option the kind does not take is refused rather than ignored.
    ignored = sorted(
        name
        for name in set().union(*KIND_OPTIONS.values()) - KIND_OPTIONS[args.kind]
        if getattr(args, name) != grid.get_default(name)
    )
    if ignored:
        parser.error(f'grid {args.kind} does not take {", ".join("--" + name for name in ignored)}')
    gpus = args.gpus or 2  # the flagship's
    if args.kind == 'lr_sweep':
        out = lr_sweep_grid(args.budget, recipe, families, tuple(args.extend))
    elif args.kind == 'canary':
        if args.families is None:
            parser.error('a canary needs --families')
        out = canary_grid(families, args.steps, recipe, args.input_lr_multipliers, args.data_seeds)
    elif args.kind == 'objective':
        out = objective_grid(tuple(args.seeds or (0, 1, 2)), recipe)
    elif args.kind == 'arch2':
        if args.families is None:
            parser.error(f'arch2 needs --families (of {" ".join(ARCH2_FAMILIES + ARCH2_REFERENCES + ARCH2_PROBES)})')
        sizes = [SIZE[name] for name in args.sizes] if args.sizes else [SIZE['S2']]
        rates = {law: getattr(args, f'{law}_rates') or chosen for law, chosen in ARCH2_DEFAULT_RATES.items()}
        out = arch2_grid(families, args.budget, sizes, rates, tuple(args.seeds or (0,)), recipe)
    elif args.kind == 'arch3':
        if args.families is None:
            parser.error(f'arch3 needs --families (of {" ".join(ARCH3_FAMILIES)} static twin)')
        rates = {law: getattr(args, f'{law}_rates') or chosen for law, chosen in ARCH3_DEFAULT_RATES.items()}
        out = arch3_grid(families, rates, tuple(args.seeds or (0,)), recipe)
    elif args.kind == 'rates':
        if not args.rates:
            parser.error('rates needs --rates')
        if len(dict(args.rates)) != len(args.rates):
            parser.error('rates gives a size twice')
        out = rate_grid(
            args.budget,
            dict(args.rates),
            recipe,
            tuple(args.families or ('static',)),
            args.lr_multipliers,
            PROCESSES_LONG if args.ddp else None,
        )
    else:
        if args.lr_fit is None:
            parser.error(f'{args.kind} needs --lr_fit')
        fit = json.loads(args.lr_fit.read_text())
        if args.kind == 'ablation':
            out = ablation_grid(fit, tuple(args.seeds or (0, 1, 2)), recipe)
        elif args.kind == 'flagship':
            if args.sizes and len(args.sizes) > 1:
                parser.error(f'flagship runs one size, not {args.sizes}')
            out = flagship_grid(fit, recipe, tuple(args.families or ('static',)), (args.sizes or ['S3'])[0], gpus)
        else:
            sizes = [SIZE[name] for name in args.sizes] if args.sizes else SIZES
            out = column_grid(
                args.budget,
                fit,
                tuple(args.seeds or (0,)),
                recipe,
                families,
                sizes,
                args.lr_multipliers,
                args.input_lr_multipliers,
                args.data_seeds,
                PROCESSES_LONG if args.ddp else None,
                args.donor,
            )
    # The arguments, not the command line: --lr_fit names a file of the machine.
    budget = '' if args.kind in ('canary', 'ablation', 'objective', 'flagship') else f' --budget {args.budget}'
    donor = f' --donor {args.donor}' if args.donor else ''
    split = f' --gpus {gpus}' if args.kind == 'flagship' else ''
    print(f'# Written by python -m staticlms_research.scaling grid {args.kind}{budget}{donor}{split} {recipe}')
    print(f'# families {" ".join(out["axes"]["family"])}')
    print(yaml.safe_dump(out, sort_keys=False, width=1000), end='')


if __name__ == '__main__':
    main()
