"""Text generation with a selectable inference backend: `StaticLMGenerator` and the `GENERATION_BACKENDS` registry."""

import itertools
from typing import Any, Protocol, Self

import numpy as np
import torch
from transformers import AutoConfig, DynamicCache, GenerationConfig

from staticlm.backend.onnx import OnnxBackend
from staticlm.models.static_lm import StaticLMForCausalLM


class GenerationBackend(Protocol):
    """What `StaticLMGenerator` needs from a backend: the next-token scores of a batch, keeping the keys and values of
    the tokens it has seen.

    `staticlm serve` runs concurrent requests on shallow copies (`copy.copy`) of one loaded backend, never run
    itself, so a backend must keep the model shared and its cache per copy: `reset` binds a new cache rather than
    changing a shared one in place."""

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
    """The model in PyTorch (`StaticLMForCausalLM.from_pretrained`), run through its own forward with a cache.

    Args:
        model: The model, in evaluation mode.
    """

    def __init__(self, model: StaticLMForCausalLM) -> None:
        self.model = model
        self._cache: DynamicCache | None = None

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
        if self._cache is None:
            self._cache = DynamicCache(config=self.model.config)
        with torch.inference_mode():
            hidden = self.model.model(
                torch.from_numpy(input_ids).to(self.model.device),
                position_ids=torch.from_numpy(position_ids).to(self.model.device),
                cache=self._cache,
                use_cache=True,
            ).last_hidden_state
            # Only the last position is read; the output layer over a whole prompt is a large share of the call.
            logits = self.model.lm_head(hidden[:, -1:], self.model.output_table)
        return logits[:, -1].float().cpu().numpy()

    def reset(self) -> None:
        self._cache = None


GENERATION_BACKENDS: dict[str, type[GenerationBackend]] = {'torch': TorchBackend, 'onnx': OnnxBackend}
"""The backends `StaticLMGenerator.from_pretrained` accepts, by the name `backend` gives. Adding one is one entry."""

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
    """Generates text with a `StaticLMForCausalLM` checkpoint on a backend picked by name.

    The backend computes the next-token scores; the generator picks the tokens with numpy, so every backend picks
    the same way for the same scores. Build it with `from_pretrained`.

    Args:
        backend (`GenerationBackend`):
            The backend that scores the next token.
        generation_config (`GenerationConfig`):
            The checkpoint's generation config, for its `eos_token_id`, `pad_token_id` and sampling settings.
        max_positions (`int`, *optional*):
            The Transformer's `max_position_embeddings`; `None` for a Transformer without one, which has no limit.
    """

    def __init__(
        self, backend: GenerationBackend, generation_config: GenerationConfig, max_positions: int | None
    ) -> None:
        self.backend = backend
        self.generation_config = generation_config
        self.max_positions = max_positions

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
        """Load a saved `StaticLMForCausalLM` from a local directory or a Hugging Face Hub repository.

        Args:
            model_name_or_path (`str`):
                A directory written by `save_pretrained`, or a Hub repository id.
            backend (`str`, *optional*, defaults to `'torch'`):
                A key of `GENERATION_BACKENDS`: `torch` (the default) runs the model in PyTorch, `onnx` runs the model
                exported to ONNX in ONNX Runtime (`pip install 'staticlm[onnx]'`).
            model_kwargs (`dict[str, Any]`, *optional*):
                Keyword arguments of the backend's `from_pretrained`. For `torch`, those of
                `StaticLMForCausalLM.from_pretrained`; for `onnx`, `file_name`, `quantize`, `provider`,
                `provider_options`, `session_options`, `export` and `num_threads` (see `OnnxBackend.from_pretrained`).
                `quantize` (`'output'` or `'linear'`) runs the int8 graph of `export_dynamic_quantized_onnx_model`,
                quantizing in memory when the file is missing. `num_threads` defaults to the smaller of 4 and the CPUs
                the process may use; `0` takes ONNX Runtime's default. `session_options`, an
                `onnxruntime.SessionOptions`, are used as given, in place of `num_threads` and its default.
            revision (`str`, *optional*):
                The Hub revision (branch, tag or commit).
            token (`str` or `bool`, *optional*):
                The Hub token.

        Raises:
            ValueError: `backend` is not a key of `GENERATION_BACKENDS`, or the checkpoint's generation config sets
                something the generator does not apply (`UNSUPPORTED_GENERATION_SETTINGS`), such as
                `repetition_penalty`.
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
        loaded = GENERATION_BACKENDS[backend].from_pretrained(
            model_name_or_path, revision=revision, token=token, **(model_kwargs or {})
        )
        return cls(loaded, generation_config, getattr(config.get_text_config(), 'max_position_embeddings', None))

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
        """Continue each row of `input_ids` by up to `max_new_tokens` tokens.

        A sampling setting left `None` comes from the checkpoint's generation config, else from transformers'
        default (`SAMPLING_DEFAULTS`), as in `StaticLMForCausalLM.generate`: greedy unless `do_sample`, and
        `top_k=50` when sampling. With `do_sample`, the scores are divided by `temperature`, cut to the `top_k` highest
        (0 keeps all; ties with the `top_k`-th are kept) and to the fewest whose probabilities sum to at least `top_p`
        (ties with the last one kept are kept too), then sampled with numpy's generator seeded by `seed`. The
        samples differ from those of `generate`, which draws with torch.

        Args:
            input_ids (`np.ndarray`):
                `(B, T)` token ids, a numpy array or anything `np.asarray` takes (a CPU tensor, a list). The rows of a
                batch must have the same length, without padding.
            max_new_tokens (`int`):
                Number of tokens to add, at least 1.
            do_sample (`bool`, *optional*):
                Sample instead of taking the highest score.
            temperature (`float`, *optional*):
                Divides the scores before sampling.
            top_k (`int`, *optional*):
                Sample among this many highest scores; 0 for all.
            top_p (`float`, *optional*):
                Sample among the fewest tokens whose probabilities sum to at least this; 1 for all.
            eos_token_id (`int` or `list[int]`, *optional*):
                Token(s) that end a row. Defaults to the checkpoint's generation config.
            seed (`int`, *optional*):
                Seed of the sampling generator.
            attention_mask (`np.ndarray`, *optional*):
                `(B, T)` mask from the tokenizer, checked to be all ones.

        Returns:
            `np.ndarray`: `(B, T + n)` int64, `input_ids` and the `n <= max_new_tokens` new tokens. A row that ended
            with an end token is filled with the pad token (or the first end token) until every row has ended or `n`
            reaches `max_new_tokens`, as `generate` does.

        Raises:
            ValueError: `input_ids` is not a non-empty 2-D array, `attention_mask` has a 0 (a padded batch),
                `max_new_tokens` is below 1, a sampling setting is out of range, or the prompt and the new tokens need
                more positions than the Transformer's `max_position_embeddings` (if it has one).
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
        # The last new token is returned, not fed back, so it takes no position.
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
        """The token picking of `generate` for a batch of `rows` rows, apart from the backend that scores them, so
        that a caller that scores the rows otherwise (`staticlm serve` with continuous batching) picks the same
        tokens. The arguments are those of `generate`.

        Raises:
            ValueError: `max_new_tokens` is below 1, or a sampling setting is out of range.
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
        eos = self.generation_config.eos_token_id if eos_token_id is None else eos_token_id
        eos_ids = np.array([] if eos is None else np.atleast_1d(eos), dtype=np.int64)
        pad = self.generation_config.pad_token_id
        pad = int(eos_ids[0]) if pad is None and eos_ids.size else pad
        warpers = (temperature, top_k, top_p) if sample else None
        return Decoding(rows, max_new_tokens, warpers, eos_ids, pad, np.random.default_rng(seed))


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
