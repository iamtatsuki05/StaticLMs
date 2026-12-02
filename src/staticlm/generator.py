"""Text generation with a selectable inference backend: `StaticLMGenerator` and the `GENERATION_BACKENDS` registry."""

from typing import Any, Protocol, Self

import numpy as np
import torch
from transformers import AutoConfig, DynamicCache, GenerationConfig

from staticlm.backend.onnx import OnnxBackend
from staticlm.models.static_lm import StaticLMForCausalLM


class GenerationBackend(Protocol):
    """What `StaticLMGenerator` needs from a backend: the next-token scores of a batch, keeping the keys and values of
    the tokens it has seen."""

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> Self:
        """`from_pretrained(model_name_or_path, *, revision=None, token=None, **model_kwargs)`: load the backend from
        a local directory or a Hugging Face Hub repository. `model_kwargs` are those given to
        `StaticLMGenerator.from_pretrained`; a backend names the ones it takes, so a misspelled one is a `TypeError`."""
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
            out = self.model(
                torch.from_numpy(input_ids).to(self.model.device),
                position_ids=torch.from_numpy(position_ids).to(self.model.device),
                cache=self._cache,
                use_cache=True,
            )
        return out.logits[:, -1].float().cpu().numpy()

    def reset(self) -> None:
        self._cache = None


GENERATION_BACKENDS: dict[str, type[GenerationBackend]] = {'torch': TorchBackend, 'onnx': OnnxBackend}
"""The backends `StaticLMGenerator.from_pretrained` accepts, by the name `backend` gives. Adding one is one entry."""


class StaticLMGenerator:
    """Generates text with a `StaticLMForCausalLM` checkpoint on a backend picked by name.

    The backend computes the next-token scores; the generator picks the tokens with numpy, so every backend picks
    the same way for the same scores. Build it with `from_pretrained`.

    Args:
        backend: The backend that scores the next token.
        generation_config: The checkpoint's generation config, for its `eos_token_id` and `pad_token_id`.
        max_positions: The Transformer's `max_position_embeddings`.
    """

    def __init__(self, backend: GenerationBackend, generation_config: GenerationConfig, max_positions: int) -> None:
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
            model_name_or_path: A directory written by `save_pretrained`, or a Hub repository id.
            backend: A key of `GENERATION_BACKENDS`: `torch` (the default) runs the model in PyTorch, `onnx` runs
                the model exported to ONNX in ONNX Runtime (`pip install 'staticlm[onnx]'`).
            model_kwargs: Keyword arguments of the backend's `from_pretrained`. For `torch`, those of
                `StaticLMForCausalLM.from_pretrained`; for `onnx`, `file_name`, `provider`, `export` and
                `num_threads` (see `OnnxBackend.from_pretrained`).
            revision: The Hub revision (branch, tag or commit).
            token: The Hub token.

        Raises:
            ValueError: `backend` is not a key of `GENERATION_BACKENDS`.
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
        loaded = GENERATION_BACKENDS[backend].from_pretrained(
            model_name_or_path, revision=revision, token=token, **(model_kwargs or {})
        )
        return cls(loaded, generation_config, config.get_text_config().max_position_embeddings)

    def generate(
        self,
        input_ids: Any,
        *,
        max_new_tokens: int,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: int | list[int] | None = None,
        seed: int | None = None,
        attention_mask: Any = None,
    ) -> np.ndarray:
        """Continue each row of `input_ids` by up to `max_new_tokens` tokens.

        Greedy by default, as `StaticLMForCausalLM.generate`. With `do_sample`, the scores are divided by
        `temperature`, cut to the `top_k` highest (0 keeps all) and to the fewest whose probabilities sum to at
        least `top_p`, then sampled with numpy's generator seeded by `seed`. The samples differ from those of
        `generate`, which draws with torch.

        Args:
            input_ids: `(B, T)` token ids, a numpy array or anything `np.asarray` takes (a CPU tensor, a list).
                The rows of a batch must have the same length, without padding.
            max_new_tokens: Number of tokens to add, at least 1.
            do_sample: Sample instead of taking the highest score.
            temperature: Divides the scores before sampling.
            top_k: Sample among this many highest scores; 0 for all.
            top_p: Sample among the fewest tokens whose probabilities sum to at least this.
            eos_token_id: Token(s) that end a row. Defaults to the checkpoint's generation config.
            seed: Seed of the sampling generator.
            attention_mask: `(B, T)` mask from the tokenizer, checked to be all ones.

        Returns:
            `(B, T + n)` int64: `input_ids` and the `n <= max_new_tokens` new tokens. A row that ended with an end
            token is filled with the pad token (or the first end token) until every row has ended or `n` reaches
            `max_new_tokens`, as `generate` does.

        Raises:
            ValueError: `input_ids` is not a non-empty 2-D array, `attention_mask` has a 0 (a padded batch),
                `max_new_tokens` is below 1, a sampling setting is out of range, or the prompt and the new tokens need
                more positions than the Transformer's `max_position_embeddings`.
        """
        ids = np.asarray(input_ids, dtype=np.int64)
        if ids.ndim != 2 or ids.size == 0:
            raise ValueError(f'input_ids must be a non-empty (batch, length) array, got shape {ids.shape}')
        if attention_mask is not None and not np.all(np.asarray(attention_mask) == 1):
            raise ValueError(
                'padded batches are not supported: the rows of input_ids must have the same length, without padding'
            )
        if max_new_tokens < 1:
            raise ValueError(f'max_new_tokens must be at least 1, got {max_new_tokens}')
        if do_sample and not (temperature > 0 and top_k >= 0 and 0 < top_p <= 1):
            raise ValueError(
                f'sampling needs temperature > 0, top_k >= 0 and 0 < top_p <= 1, got {temperature}, '
                f'{top_k} and {top_p}'
            )
        batch, length = ids.shape
        # The last new token is returned, not fed back, so it takes no position.
        if length + max_new_tokens - 1 > self.max_positions:
            raise ValueError(
                f'{length} prompt tokens and {max_new_tokens} new tokens need {length + max_new_tokens - 1} positions, '
                f'but the Transformer has max_position_embeddings={self.max_positions}'
            )
        eos = self.generation_config.eos_token_id if eos_token_id is None else eos_token_id
        eos_ids = np.array([] if eos is None else np.atleast_1d(eos), dtype=np.int64)
        pad = self.generation_config.pad_token_id
        pad = int(eos_ids[0]) if pad is None and eos_ids.size else pad
        rng = np.random.default_rng(seed)

        self.backend.reset()
        scores = self.backend.logits(ids, np.broadcast_to(np.arange(length, dtype=np.int64), ids.shape).copy())
        ended = np.zeros(batch, dtype=bool)
        new: list[np.ndarray] = []
        for step in range(max_new_tokens):
            if do_sample:
                tokens = _sample(scores, temperature, top_k, top_p, rng)
            else:
                tokens = scores.argmax(axis=-1)
            if eos_ids.size:
                tokens = np.where(ended, pad, tokens)
                ended |= np.isin(tokens, eos_ids)
            new.append(tokens)
            if ended.all() or step == max_new_tokens - 1:
                break
            scores = self.backend.logits(tokens[:, None], np.full((batch, 1), length + step, dtype=np.int64))
        return np.concatenate([ids, np.stack(new, axis=1)], axis=1)


def _sample(scores: np.ndarray, temperature: float, top_k: int, top_p: float, rng: np.random.Generator) -> np.ndarray:
    """One token per row of `(B, V)` scores, in the order transformers applies the warpers: temperature, top-k,
    top-p."""
    scores = scores.astype(np.float64) / temperature
    if 0 < top_k < scores.shape[-1]:
        kth = np.partition(scores, -top_k, axis=-1)[:, -top_k, None]
        scores = np.where(scores < kth, -np.inf, scores)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    if top_p < 1.0:
        order = np.argsort(-probs, axis=-1, kind='stable')
        sorted_probs = np.take_along_axis(probs, order, axis=-1)
        # Keep a token while the tokens ranked above it sum to less than top_p, so the top token always stays.
        keep_sorted = np.cumsum(sorted_probs, axis=-1) - sorted_probs < top_p
        keep = np.zeros_like(keep_sorted)
        np.put_along_axis(keep, order, keep_sorted, axis=-1)
        probs = np.where(keep, probs, 0.0)
        probs /= probs.sum(axis=-1, keepdims=True)
    return np.array([rng.choice(probs.shape[-1], p=row) for row in probs], dtype=np.int64)
