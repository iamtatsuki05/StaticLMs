"""Text generation with selectable inference backends: `StaticLMGenerator`, the `GENERATION_BACKENDS` registry, and
`StaticLMTextGenerator` for string-in/string-out generation with optional pre- and post-processing hooks."""

import itertools
from collections.abc import Callable
from typing import Any, Protocol, Self

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedConfig,
    PreTrainedTokenizerBase,
)

from staticlms.backend import onnx_family
from staticlms.backend.onnx import OnnxBackend
from staticlms.models.static_lm import StaticLMForCausalLM
from staticlms.special_tokens import prompt_start_ids


def _make_model_cache(model: StaticLMForCausalLM) -> Any:
    """Build a fresh cache for `model` (`DynamicCache`, `MixerCache`, or `None` when the backbone is uncacheable)."""
    return model.model.make_cache()


class GenerationBackend(Protocol):
    """What `StaticLMGenerator` needs from a backend: the next-token scores of a batch, keeping the keys and values of
    the tokens it has seen.

    `staticlms serve` runs concurrent requests on shallow copies (`copy.copy`) of one loaded backend, never run
    itself, so a backend must keep the model shared and its cache per copy: `reset` binds a new cache rather than
    changing a shared one in place."""

    @property
    def num_threads(self) -> int:
        """Intra-op thread count the backend runs with."""
        ...

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> Self:
        """`from_pretrained(model_name_or_path, *, revision=None, token=None, **model_kwargs)`: load the backend from
        a local directory or a Hugging Face Hub repository. `model_kwargs` are those given to
        `StaticLMGenerator.from_pretrained`; a backend names the ones it takes, so a misspelled one is a
        `TypeError`."""
        ...

    def logits(self, input_ids: np.ndarray, position_ids: np.ndarray) -> np.ndarray:
        """`(B, V)` float32 scores of the token after the last of `input_ids` `(B, T)` int64, at positions
        `position_ids` `(B, T)` int64, given the tokens seen since the last `reset`."""
        ...

    def reset(self) -> None:
        """Forget the tokens seen, before a new batch."""
        ...


class TorchBackend:
    """The model in PyTorch (`StaticLMForCausalLM.from_pretrained`), run through its own forward with a cache: the
    Transformer's keys and values, or the state of the RWKV-7 body (`MixerCache`).

    Args:
        model: The model, in evaluation mode.
    """

    def __init__(self, model: StaticLMForCausalLM) -> None:
        self.model = model
        self._cache: Any = None
        self._batch_size: int | None = None

    @property
    def num_threads(self) -> int:
        """Intra-op thread count configured in PyTorch."""
        return int(torch.get_num_threads())

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        revision: str | None = None,
        token: str | bool | None = None,
        **model_kwargs: Any,
    ) -> Self:
        """`model_kwargs` are passed to `StaticLMForCausalLM.from_pretrained`, for example `dtype`."""
        model = StaticLMForCausalLM.from_pretrained(model_name_or_path, revision=revision, token=token, **model_kwargs)
        return cls(model.eval())

    def logits(self, input_ids: np.ndarray, position_ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(input_ids, dtype=np.int64)
        positions = np.asarray(position_ids, dtype=np.int64)
        if ids.ndim != 2 or ids.shape[0] == 0 or ids.shape[1] == 0:
            raise ValueError(f'input_ids must be a non-empty (batch, length) array, got shape {ids.shape}')
        if positions.shape != ids.shape:
            raise ValueError(f'position_ids shape {positions.shape} must match input_ids shape {ids.shape}')
        if self._cache is None:
            cache = _make_model_cache(self.model)
            if cache is None:
                raise ValueError(
                    f'{type(self.model.model.text_model).__name__} ({self.model.config.get_text_config().model_type}) '
                    'has no decoding cache StaticLMGenerator can build; use model.generate(..., use_cache=False)'
                )
            self._cache = cache
            self._batch_size = len(ids)
        elif len(ids) != self._batch_size:
            raise ValueError(
                f'batch size {len(ids)} differs from cached batch size {self._batch_size}; call reset() before '
                'changing batch size'
            )
        with torch.inference_mode():
            hidden = self.model.model(
                torch.from_numpy(ids).to(self.model.device),
                position_ids=torch.from_numpy(positions).to(self.model.device),
                cache=self._cache,
                use_cache=True,
            ).last_hidden_state
            # Only the last position is read; the output layer over a whole prompt is a large share of the call.
            logits = self.model.lm_head(hidden[:, -1:], self.model.output_table)
        return logits[:, -1].float().cpu().numpy()

    def reset(self) -> None:
        self._cache = None
        self._batch_size = None


GENERATION_BACKENDS: dict[str, type[GenerationBackend]] = {'torch': TorchBackend, 'onnx': OnnxBackend}
"""Registry mapping backend names (`'torch'`, `'onnx'`) to `GenerationBackend` classes for `StaticLMGenerator`."""

SAMPLING_DEFAULTS = {'do_sample': False, 'temperature': 1.0, 'top_k': 50, 'top_p': 1.0}
"""What `StaticLMForCausalLM.generate` uses for a sampling setting that neither the call nor the checkpoint's
generation config sets (transformers' `GenerationConfig._get_default_generation_params`)."""

UNSUPPORTED_GENERATION_SETTINGS: dict[str, Any] = {
    # Logits processors that transformers' `generate` builds from the generation config.
    'repetition_penalty': 1.0,
    'encoder_repetition_penalty': 1.0,
    'no_repeat_ngram_size': 0,
    'encoder_no_repeat_ngram_size': 0,
    'bad_words_ids': None,
    'sequence_bias': None,
    'min_length': 0,
    'min_new_tokens': None,
    'forced_bos_token_id': None,
    'forced_eos_token_id': None,
    'suppress_tokens': None,
    'begin_suppress_tokens': None,
    'exponential_decay_length_penalty': None,
    'remove_invalid_values': False,
    'guidance_scale': None,
    'watermarking_config': None,
    'min_p': None,
    'top_h': None,
    'typical_p': 1.0,
    'epsilon_cutoff': 0.0,
    'eta_cutoff': 0.0,
    # Other decoding modes.
    'num_beams': 1,
    'num_beam_groups': 1,
    'num_return_sequences': 1,
    'penalty_alpha': None,
    'dola_layers': None,
    'constraints': None,
    'force_words_ids': None,
    # Stopping criteria besides the length and the end tokens.
    'max_time': None,
    'stop_strings': None,
}
"""The generation config settings that change what `StaticLMForCausalLM.generate` returns and that the generator does
not apply, each with the value at which `generate` leaves the output alone. A checkpoint that sets one otherwise is
refused rather than generated from differently."""


class StaticLMGenerator:
    """Generate token sequences from a `StaticLMForCausalLM` checkpoint using a selectable inference backend.

    Delegates next-token logit computation to `backend` and performs greedy or top-k/top-p sampling in NumPy so token
    selection is identical across backends for equal logits. Instantiate via `from_pretrained`.

    Args:
        backend (`GenerationBackend`):
            Inference backend computing next-token logits.
        generation_config (`GenerationConfig`):
            Model generation configuration providing `eos_token_id`, `pad_token_id`, and default sampling parameters.
        max_positions (`int` or `None`):
            Backbone `max_position_embeddings`, or `None` when unbounded.
        config (`PreTrainedConfig`, *optional*):
            Model configuration read by `StaticLMTextGenerator` for `text_start_token_id`.
    """

    def __init__(
        self,
        backend: GenerationBackend,
        generation_config: GenerationConfig,
        max_positions: int | None,
        config: PreTrainedConfig | None = None,
    ) -> None:
        self.backend = backend
        self.generation_config = generation_config
        self.max_positions = max_positions
        self.config = config

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        backend: str = 'torch',
        model_kwargs: dict[str, Any] | None = None,
        revision: str | None = None,
        token: str | bool | None = None,
    ) -> Self:
        """Load a saved `StaticLMForCausalLM` checkpoint from a local directory or Hugging Face Hub repository.

        Args:
            model_name_or_path (`str`):
                Local directory written by `save_pretrained`, or Hub repository ID.
            backend (`str`, *optional*, defaults to `'torch'`):
                Key in `GENERATION_BACKENDS`: `'torch'` runs PyTorch eager inference, and `'onnx'` runs ONNX Runtime
                (`pip install 'staticlms[onnx]'`).
            model_kwargs (`dict[str, Any]`, *optional*):
                Keyword arguments forwarded to the backend's `from_pretrained`. For `'torch'`, accepts
                `StaticLMForCausalLM.from_pretrained` kwargs; for `'onnx'`, accepts `file_name`, `quantize`
                (`'output'` or `'linear'`), `provider`, `provider_options`, `session_options`, `export`, and
                `num_threads` (defaults to `min(4, usable_cpus)`; `0` uses ONNX Runtime default threading, and passing
                `session_options` uses those options verbatim). RWKV-7 (`mixer_body`) checkpoints automatically load
                via `RecurrentOnnxBackend`, which accepts the same options except `file_name` and restricts `quantize`
                to `'output'`.
            revision (`str`, *optional*):
                Hub branch, tag, or commit hash.
            token (`str` or `bool`, *optional*):
                Hub authentication token.

        Raises:
            ValueError: If `backend` is unknown, or if the checkpoint's `generation_config.json` enables unsupported
                decoding options (`UNSUPPORTED_GENERATION_SETTINGS`, such as `repetition_penalty` or `num_beams`).
        """
        if backend not in GENERATION_BACKENDS:
            raise ValueError(f'backend must be one of {sorted(GENERATION_BACKENDS)}, got {backend!r}')
        config = AutoConfig.from_pretrained(model_name_or_path, revision=revision, token=token)
        try:
            generation_config = GenerationConfig.from_pretrained(
                model_name_or_path, revision=revision or 'main', token=token
            )
        except OSError:
            # What PreTrainedModel.from_pretrained, and so `generate`, uses for a checkpoint without one.
            generation_config = GenerationConfig.from_model_config(config)
        unsupported = {
            name: getattr(generation_config, name, neutral)
            for name, neutral in UNSUPPORTED_GENERATION_SETTINGS.items()
            if getattr(generation_config, name, neutral) not in (None, neutral)
        }
        if unsupported:
            raise ValueError(
                f'the generation config of {model_name_or_path!r} sets {unsupported}, which StaticLMGenerator does '
                'not apply: remove them from generation_config.json, or use StaticLMForCausalLM.generate'
            )
        backend_class = GENERATION_BACKENDS[backend]
        if backend_class is OnnxBackend:
            backend_class = onnx_family(config).backend_cls
        loaded = backend_class.from_pretrained(
            model_name_or_path, revision=revision, token=token, **(model_kwargs or {})
        )
        return cls(
            loaded, generation_config, getattr(config.get_text_config(), 'max_position_embeddings', None), config
        )

    def _setting(self, name: str, value: Any) -> Any:
        """`value`, else the checkpoint's generation config's, else transformers' default."""
        for candidate in (value, getattr(self.generation_config, name), SAMPLING_DEFAULTS[name]):
            if candidate is not None:
                return candidate

    def generate(
        self,
        input_ids: Any,
        *,
        max_new_tokens: int,
        do_sample: bool | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | list[int] | None = None,
        seed: int | None = None,
        attention_mask: Any = None,
    ) -> np.ndarray:
        """Append up to `max_new_tokens` generated tokens to each sequence in `input_ids`.

        Unset sampling parameters fall back to `self.generation_config` and then `SAMPLING_DEFAULTS`
        (`do_sample=False`, `temperature=1.0`, `top_k=50`, `top_p=1.0`). When `do_sample=True`, logits are scaled by
        `temperature`, filtered to the top `top_k` values (`0` keeps all; ties at the boundary are retained) and
        nucleus `top_p` cumulative probability (ties at the boundary are retained), and sampled with a NumPy RNG
        seeded by `seed`. Sampled sequences differ from `StaticLMForCausalLM.generate`, which samples with PyTorch.

        Args:
            input_ids (`np.ndarray`):
                `(B, T)` unpadded token IDs of uniform length (accepts any array-like convertible via `np.asarray`).
            max_new_tokens (`int`):
                Maximum number of tokens to generate (`>= 1`).
            do_sample (`bool`, *optional*):
                Sample from the filtered distribution instead of greedy argmax decoding.
            temperature (`float`, *optional*):
                Softmax temperature divisor (`> 0` when sampling).
            top_k (`int`, *optional*):
                Keep this many highest-scoring tokens before sampling (`0` disables top-k filtering).
            top_p (`float`, *optional*):
                Keep the smallest set of top tokens whose cumulative probability reaches `top_p` (`1.0` keeps all).
            eos_token_id (`int` or `list[int]`, *optional*):
                End-of-sequence token ID(s); defaults to `self.generation_config.eos_token_id`.
            seed (`int`, *optional*):
                Seed for the NumPy sampling generator.
            attention_mask (`np.ndarray`, *optional*):
                `(B, T)` mask verified to contain all ones (padded batches are rejected).

        Returns:
            `np.ndarray`: `(B, T + n)` int64 array containing `input_ids` followed by `n <= max_new_tokens` generated
            tokens. Sequences that hit an EOS token early are padded with `pad_token_id` (or the first EOS ID) until
            all sequences finish or `max_new_tokens` is reached.

        Raises:
            ValueError: If `input_ids` is not a non-empty 2D array, `attention_mask` contains zeros, `max_new_tokens`
                is less than 1, sampling parameters are out of range, or `T + max_new_tokens - 1` exceeds
                `self.max_positions`.
        """
        ids = np.asarray(input_ids, dtype=np.int64)
        if ids.ndim != 2 or ids.size == 0:
            raise ValueError(f'input_ids must be a non-empty (batch, length) array, got shape {ids.shape}')
        if attention_mask is not None and not np.all(np.asarray(attention_mask) == 1):
            raise ValueError(
                'padded batches are not supported: the rows of input_ids must have the same length, without padding'
            )
        decoding = self.decoding(
            len(ids),
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=eos_token_id,
            seed=seed,
        )
        length = ids.shape[1]
        # The final generated token requires no extra forward pass, so max_positions covers length + max_new_tokens - 1.
        if self.max_positions is not None and length + max_new_tokens - 1 > self.max_positions:
            raise ValueError(
                f'{length} prompt tokens and {max_new_tokens} new tokens need {length + max_new_tokens - 1} '
                f'positions, but the Transformer has max_position_embeddings={self.max_positions}'
            )
        self.backend.reset()
        scores = self.backend.logits(ids, np.broadcast_to(np.arange(length, dtype=np.int64), ids.shape).copy())
        for step in itertools.count():
            tokens = decoding.pick(scores)
            if decoding.finished:
                break
            scores = self.backend.logits(tokens[:, None], np.full((len(ids), 1), length + step, dtype=np.int64))
        return np.concatenate([ids, decoding.tokens()], axis=1)

    def decoding(
        self,
        rows: int,
        *,
        max_new_tokens: int,
        do_sample: bool | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | list[int] | None = None,
        seed: int | None = None,
    ) -> 'Decoding':
        """Create a `Decoding` state machine for `rows` sequences using the same sampling rules as `generate`.

        Decouples token selection from logit computation so external batch schedulers (such as continuous batching in
        `staticlms serve`) produce identical token choices.

        Raises:
            ValueError: If `max_new_tokens < 1` or any sampling parameter is out of range.
        """
        if max_new_tokens < 1:
            raise ValueError(f'max_new_tokens must be at least 1, got {max_new_tokens}')
        sample: bool = self._setting('do_sample', do_sample)
        temperature = self._setting('temperature', temperature)
        top_k = self._setting('top_k', top_k)
        top_p = self._setting('top_p', top_p)
        if sample and not (temperature > 0 and top_k >= 0 and 0 < top_p <= 1):
            raise ValueError(
                f'sampling needs temperature > 0, top_k >= 0 and 0 < top_p <= 1, got {temperature}, '
                f'{top_k} and {top_p}'
            )
        eos_ids = self.end_ids(eos_token_id)
        pad = self.generation_config.pad_token_id
        pad = int(eos_ids[0]) if pad is None and eos_ids.size else pad
        warpers = (temperature, top_k, top_p) if sample else None
        return Decoding(rows, max_new_tokens, warpers, eos_ids, pad, np.random.default_rng(seed))

    def end_ids(self, eos_token_id: int | list[int] | None = None) -> np.ndarray:
        """Resolve stopping token IDs as a 1D int64 array from `eos_token_id` or `self.generation_config`."""
        eos = self.generation_config.eos_token_id if eos_token_id is None else eos_token_id
        return np.array([] if eos is None else np.atleast_1d(eos), dtype=np.int64)

    def continuations(self, rows: list[list[int]], *, max_new_tokens: int, **generate_kwargs: Any) -> list[np.ndarray]:
        """Generate continuation token IDs for variable-length `rows`, truncated through each sequence's first EOS ID.

        Groups prompts of equal token length into single `generate` batches so seeded sampling is shared within each
        length group. Forwards `generate_kwargs` to `generate`.
        """
        ends = self.end_ids(generate_kwargs.get('eos_token_id'))
        new: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * len(rows)
        for length, indices in by_length(rows).items():
            out = self.generate(
                np.array([rows[i] for i in indices], dtype=np.int64), max_new_tokens=max_new_tokens, **generate_kwargs
            )
            for index, tokens in zip(indices, out[:, length:]):
                new[index] = until_end(tokens, ends)
        return new


def by_length(rows: list[list[int]]) -> dict[int, list[int]]:
    """The indices of `rows` by row length, in order: the rows that `generate`, which takes rows of one length, can
    take as one batch."""
    indices: dict[int, list[int]] = {}
    for index, row in enumerate(rows):
        indices.setdefault(len(row), []).append(index)
    return indices


def until_end(tokens: np.ndarray, end_ids: np.ndarray) -> np.ndarray:
    """`tokens` up to and including the first of `end_ids`, if any."""
    ends = np.flatnonzero(np.isin(tokens, end_ids))
    return tokens[: ends[0] + 1] if ends.size else tokens


Preprocess = Callable[[str], str]
"""Turns a prompt into the text that is tokenized."""

Postprocess = Callable[[str, str], str]
"""Turns `(prompt, completion)` into the completion returned: `prompt` as given, before any `Preprocess`, and
`completion` the text the new tokens add to the decoded prompt."""


class StaticLMTextGenerator:
    """High-level string-to-string generator pairing `StaticLMGenerator` with its tokenizer and optional text hooks.

    Applies `preprocess` to each prompt, tokenizes without trailing end tokens (prepending `start_ids` when trained
    with a start-of-text token), generates continuations, decodes only the newly generated suffix relative to the
    prompt (handling subword prefix spacing such as WordPiece `##`), and passes `(raw_prompt, completion)` through
    `postprocess`. Powers completion requests in `staticlms serve`.

    Args:
        generator (`StaticLMGenerator`):
            Loaded token-level generator.
        tokenizer (`PreTrainedTokenizerBase`):
            Tokenizer matching `generator`.
        preprocess (`Callable[[str], str]`, *optional*):
            Transforms each input prompt string prior to tokenization.
        postprocess (`Callable[[str, str], str]`, *optional*):
            Called as `postprocess(prompt, completion)` with the original un-preprocessed prompt and decoded
            continuation string; returns the final completion string.
        add_start_token (`bool`, *optional*):
            Prepend the tokenizer's start-of-text token (such as `[CLS]` for potion tokenizers) to every prompt. When
            `None`, reads `text_start_token_id` from `generator.config` (recorded by `staticlms train`); checkpoints
            without that field require passing `True` (if trained with `add_special_tokens=True`) or `False`.

    Raises:
        ValueError: If `add_start_token` is `None` and `generator.config` lacks `text_start_token_id`, or if
            `add_start_token=True` and the tokenizer defines no start token.
    """

    def __init__(
        self,
        generator: StaticLMGenerator,
        tokenizer: PreTrainedTokenizerBase,
        *,
        preprocess: Preprocess | None = None,
        postprocess: Postprocess | None = None,
        add_start_token: bool | None = None,
    ) -> None:
        self.generator, self.tokenizer = generator, tokenizer
        self.preprocess, self.postprocess = preprocess, postprocess
        self.start_ids = prompt_start_ids(generator.config, tokenizer, add_start_token)
        """Leading token IDs prepended to every prompt by `encode` (for example `[CLS]`, or `[]` when none)."""

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        backend: str = 'torch',
        model_kwargs: dict[str, Any] | None = None,
        revision: str | None = None,
        token: str | bool | None = None,
        preprocess: Preprocess | None = None,
        postprocess: Postprocess | None = None,
        add_start_token: bool | None = None,
    ) -> Self:
        """Load both `StaticLMGenerator` and `AutoTokenizer` from `model_name_or_path`."""
        generator = StaticLMGenerator.from_pretrained(
            model_name_or_path, backend=backend, model_kwargs=model_kwargs, revision=revision, token=token
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, revision=revision, token=token)
        return cls(
            generator, tokenizer, preprocess=preprocess, postprocess=postprocess, add_start_token=add_start_token
        )

    def encode(self, prompts: list[str]) -> list[list[int]]:
        """Preprocess and tokenize `prompts`, prepending `self.start_ids` without appending end-of-text tokens.

        Raises:
            TypeError: If `preprocess` returns a non-`str` value.
        """
        if not prompts:
            return []
        if self.preprocess is not None:
            prompts = [_checked(self.preprocess, 'preprocess', self.preprocess(prompt)) for prompt in prompts]
        ids: list[list[int]] = self.tokenizer(prompts, add_special_tokens=False)['input_ids']
        return [[*self.start_ids, *row] for row in ids]

    def decode(self, prompt: str, prompt_ids: list[int], new_ids: list[int]) -> str:
        """Decode `new_ids` (excluding any stopping EOS token) as a continuation of `prompt_ids` and run `postprocess`.

        Raises:
            TypeError: If `postprocess` returns a non-`str` value.
        """
        # Decoded alone, a WordPiece continuation loses the space before it and keeps the ## of a word piece.
        before, whole, alone = self.tokenizer.batch_decode(
            [prompt_ids, prompt_ids + new_ids, new_ids], skip_special_tokens=True
        )
        # A tokenizer whose decoding of the prompt changes with what follows gets the new tokens decoded alone.
        text = whole[len(before) :] if whole.startswith(before) else alone
        if self.postprocess is None:
            return text
        return _checked(self.postprocess, 'postprocess', self.postprocess(prompt, text))

    def __call__(self, prompts: str | list[str], *, max_new_tokens: int, **generate_kwargs: Any) -> list[str]:
        """Generate decoded continuation strings (excluding the prompt text) for `prompts`.

        Args:
            prompts (`str` or `list[str]`):
                Single prompt string or list of prompt strings.
            max_new_tokens (`int`):
                Maximum number of tokens to generate per prompt.
            generate_kwargs:
                Sampling and stopping keyword arguments forwarded to `StaticLMGenerator.generate` (`do_sample`,
                `temperature`, `top_k`, `top_p`, `eos_token_id`, `seed`). Prompts with equal token counts are batched
                together.

        Returns:
            `list[str]`: One decoded continuation per input prompt, in input order.
        """
        prompts = [prompts] if isinstance(prompts, str) else prompts
        if not prompts:
            return []
        rows = self.encode(prompts)
        ends = self.generator.end_ids(generate_kwargs.get('eos_token_id'))
        new = self.generator.continuations(rows, max_new_tokens=max_new_tokens, **generate_kwargs)
        return [
            self.decode(prompt, row, (tokens[:-1] if tokens.size and np.isin(tokens[-1], ends) else tokens).tolist())
            for prompt, row, tokens in zip(prompts, rows, new)
        ]


def _checked(processor: Callable[..., Any], hook: str, text: Any) -> str:
    if not isinstance(text, str):
        name = getattr(processor, '__qualname__', repr(processor))
        raise TypeError(f'{hook} {name} returned {type(text).__name__}; it must return the text as a str')
    return text


class Decoding:
    """The tokens picked so far for a batch of rows, and how the next ones are picked: greedy or sampled with one
    seeded generator, an ended row filled with the pad token, until every row has ended or `max_new_tokens` are
    picked. Build it with `StaticLMGenerator.decoding`."""

    def __init__(
        self,
        rows: int,
        max_new_tokens: int,
        warpers: tuple[float, int, float] | None,
        eos_ids: np.ndarray,
        pad: int | None,
        rng: np.random.Generator,
    ) -> None:
        self.max_new_tokens, self.warpers, self.eos_ids, self.pad, self.rng = (
            max_new_tokens,
            warpers,
            eos_ids,
            pad,
            rng,
        )
        self.ended = np.zeros(rows, dtype=bool)
        self.new: list[np.ndarray] = []

    def pick(self, scores: np.ndarray) -> np.ndarray:
        """Pick the next token of every row from its `(rows, V)` scores, and return them."""
        tokens = scores.argmax(axis=-1) if self.warpers is None else _sample(scores, *self.warpers, self.rng)
        if self.eos_ids.size:
            assert self.pad is not None  # the first end token when the config has no pad token
            tokens = np.where(self.ended, self.pad, tokens)
            self.ended |= np.isin(tokens, self.eos_ids)
        self.new.append(tokens)
        return tokens

    @property
    def finished(self) -> bool:
        """Whether every row has ended or `max_new_tokens` are picked."""
        return bool(self.ended.all()) or len(self.new) == self.max_new_tokens

    def tokens(self) -> np.ndarray:
        """`(rows, n)` int64: the tokens picked so far."""
        return np.stack(self.new, axis=1)


def _sample(scores: np.ndarray, temperature: float, top_k: int, top_p: float, rng: np.random.Generator) -> np.ndarray:
    """One token per row of `(B, V)` scores, after the warpers in the order transformers applies them: temperature,
    top-k, top-p; row `i` draws with the `i`-th number of `rng.random(B)`.

    A row that top-k cuts to `top_k` tokens is computed over those tokens in float64. A row that keeps the whole
    vocabulary (`top_k` 0 or at least `V`), or more than `top_k` tokens because of a tie at the cut, is computed in
    float32 over the whole vocabulary, the precision transformers' warpers sample in: float64 there costs as much as
    the step that scored the row.
    """
    # torch.from_numpy takes neither a negative stride nor, without a warning, a read-only array.
    scores = np.require(scores, requirements=['C', 'W'])
    draws = rng.random(len(scores))
    tokens = np.empty(len(scores), dtype=np.int64)
    whole, rest = np.ones(len(scores), dtype=bool), scores
    if 0 < top_k < scores.shape[1]:
        # Dividing by a positive temperature keeps the order, so the scores pick the same top-k.
        top = torch.topk(torch.from_numpy(scores), top_k + 1)
        values, indices = top.values.numpy(), top.indices.numpy()
        whole = values[:, top_k] == values[:, top_k - 1]
        candidates = np.sort(indices[~whole, :top_k], axis=1)
        logits = np.take_along_axis(scores[~whole], candidates, axis=1).astype(np.float64) / temperature
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        tokens[~whole] = np.take_along_axis(candidates, _drawn(probs, top_p, draws[~whole])[:, None], axis=1)[:, 0]
        rest = np.where(scores[whole] >= values[whole, top_k - 1 : top_k], scores[whole], -np.inf)
    if len(rest):
        tokens[whole] = _drawn(_float32_probabilities(rest, temperature), top_p, draws[whole])
    return tokens


def _float32_probabilities(scores: np.ndarray, temperature: float) -> np.ndarray:
    """`(B, V)` float64 softmax of `scores / temperature`, computed in float32."""
    return torch.softmax(torch.from_numpy(scores).float() / temperature, dim=-1).double().numpy()


def _drawn(probs: np.ndarray, top_p: float, draws: np.ndarray) -> np.ndarray:
    """The column each row of `(B, W)` float64 probabilities draws, after top-p, with its number of `draws` in
    `[0, 1)`: the first column kept whose cumulative probability exceeds the draw times the kept total."""
    last = np.full(len(probs), probs.shape[1] - 1)
    if top_p < 1.0:
        keep = probs >= np.array([_nucleus_floor(row, top_p) for row in probs])[:, None]
        # Zeros add exactly, so the cumulative sums at the kept columns are those of the kept columns alone.
        probs = np.where(keep, probs, 0.0)
        last -= np.argmax(keep[:, ::-1], axis=1)
    # torch adds in the order numpy does, in a third of the time.
    cumulative = torch.cumsum(torch.from_numpy(probs), dim=1).numpy()
    return np.minimum((cumulative <= (draws * cumulative[:, -1])[:, None]).sum(axis=1), last)


def _nucleus_floor(probs: np.ndarray, top_p: float) -> float:
    """The probability of the last of the fewest tokens, by decreasing probability, whose probabilities sum to at least
    `top_p`."""
    # Sorting the whole vocabulary costs more than the rest of the sampling. Only the tokens down to the power of two
    # at which the probabilities first sum to top_p can be in the nucleus, so rank those, then the largest
    # probability below them (0 if none), which settles whether the nucleus ends among them. If rounding leaves them
    # short of top_p, rank all. bins[b] is the probability in [2**-b, 2**(1 - b)).
    bins = np.bincount(1 - np.frexp(probs)[1], weights=probs)
    in_head = probs >= np.ldexp(1.0, -int(np.searchsorted(np.cumsum(bins), top_p, side='left')))
    ranked = np.append(np.sort(probs[in_head])[::-1], probs.max(initial=0.0, where=~in_head))
    kept = _nucleus_size(ranked, top_p)
    if kept == len(ranked):
        ranked = np.sort(probs)[::-1]
        kept = _nucleus_size(ranked, top_p)
    return float(ranked[kept - 1])


def _nucleus_size(ranked: np.ndarray, top_p: float) -> int:
    """How many of the probabilities `ranked`, in decreasing order, top-p keeps before ties."""
    # A token stays while the tokens ranked above it sum to less than top_p, so the top token always stays.
    return int(np.searchsorted(np.cumsum(ranked) - ranked, top_p, side='left'))
