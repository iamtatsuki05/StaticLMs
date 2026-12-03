"""`staticlm serve`: an OpenAI-compatible completions API over one causal language model, run with `StaticLMGenerator`.

`build_app` builds the FastAPI app and `serve` runs it with Uvicorn. FastAPI and Uvicorn come with
`pip install 'staticlm[serve]'`.
"""

import asyncio
import copy
import ipaddress
import socket
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from staticlm.cli.arguments import ServeArguments
from staticlm.generator import StaticLMGenerator

UNSUPPORTED_FIELDS: dict[str, Any] = {
    'best_of': 1,
    'echo': False,
    'frequency_penalty': 0,
    'logit_bias': {},
    'logprobs': None,
    'presence_penalty': 0,
    'stop': [],
    'stream': False,
    'stream_options': None,
    'suffix': None,
    'user': None,
}
"""The fields of OpenAI's completions request that the server does not implement, each with the value at which it
changes nothing. A request that sets one to another value is refused with 400."""


JSON = 'application/json'

MIN_TEMPERATURE = 0.01
"""The lowest `temperature` that samples. A smaller positive one is refused rather than taken for greedy."""


class CompletionRequest(BaseModel):
    """The body of `POST /v1/completions`: the fields of OpenAI's completions API that apply to a base language
    model, and `top_k`. Any other field is refused, as is a field of `UNSUPPORTED_FIELDS` set to change the output."""

    model_config = ConfigDict(extra='forbid')

    model: str | None = Field(None, description='The id of the served model, as GET /v1/models lists it.')
    prompt: str | list[str] = Field(
        description='The text to continue, or a list of texts, each tokenized without special tokens.'
    )
    max_tokens: int = Field(16, ge=1, description='The most tokens to add to each prompt.')
    temperature: float | None = Field(
        None,
        ge=0,
        le=2,
        description=f'Sample at this temperature, {MIN_TEMPERATURE} to 2; 0 is greedy. Unset, with top_p and top_k '
        "unset too, the checkpoint's generation config decides, which is greedy unless it sets do_sample.",
    )
    top_p: float | None = Field(
        None, gt=0, le=1, description='Sample among the fewest tokens whose probabilities sum to at least this.'
    )
    top_k: int | None = Field(None, ge=0, description='Sample among this many highest scores; 0 for all.')
    seed: int | None = Field(None, ge=0, description='Seed of the sampling, for the same tokens again.')
    n: int = Field(1, ge=1, description='Completions per prompt.')

    @field_validator('prompt', mode='before')
    @classmethod
    def _texts(cls, prompt: Any) -> Any:
        texts = [prompt] if isinstance(prompt, str) else prompt
        if not (isinstance(texts, list) and texts and all(isinstance(text, str) and text for text in texts)):
            raise ValueError('must be a non-empty string or a non-empty list of them; token ids are not supported')
        return prompt

    @field_validator('temperature')
    @classmethod
    def _greedy_or_sampled(cls, temperature: float | None) -> float | None:
        if temperature is not None and 0 < temperature < MIN_TEMPERATURE:
            raise ValueError(f'must be 0 (greedy) or at least {MIN_TEMPERATURE}')
        return temperature

    @model_validator(mode='before')
    @classmethod
    def _refuse_unsupported(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        refused = [
            name for name, neutral in UNSUPPORTED_FIELDS.items() if data.get(name, neutral) not in (None, neutral)
        ]
        if refused:
            raise ValueError(f'{", ".join(refused)}: not supported by staticlm serve')
        return {name: value for name, value in data.items() if name not in UNSUPPORTED_FIELDS}

    def do_sample(self) -> bool | None:
        """Whether to sample: with `temperature` above 0, or with `top_p` or `top_k` and no `temperature`. `None`
        leaves it to the checkpoint's generation config."""
        if self.temperature is not None:
            return self.temperature > 0
        return True if self.top_p is not None or self.top_k is not None else None


class CompletionChoice(BaseModel):
    index: int = Field(description='The prompt number times n, plus the completion number of that prompt.')
    text: str = Field(description='The new tokens decoded, without the end token.')
    finish_reason: Literal['stop', 'length'] = Field(description='stop at the end token; length at max_tokens.')
    logprobs: None = None


class CompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int = Field(description='The new tokens of all the choices, the end tokens included.')
    total_tokens: int


class Completion(BaseModel):
    id: str
    object: Literal['text_completion'] = 'text_completion'
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: CompletionUsage


class ModelCard(BaseModel):
    id: str
    object: Literal['model'] = 'model'
    created: int
    owned_by: str = 'staticlm'


class ModelList(BaseModel):
    object: Literal['list'] = 'list'
    data: list[ModelCard]


@dataclass(frozen=True)
class Generation:
    """What the endpoint hands the engine: the rows of token ids to continue, and the request's settings."""

    rows: list[list[int]]
    max_new_tokens: int
    do_sample: bool | None
    temperature: float | None
    top_k: int | None
    top_p: float | None
    seed: int | None


class Overloaded(Exception):
    """The engine holds `max_concurrent_requests` requests already."""


class Engine:
    """Schedules the generations: each request runs as `StaticLMGenerator.generate` calls, at most
    `max_running_requests` requests at once, each on its own thread with its own copy of the generator, which shares
    the loaded model and keeps its own cache. Requests wait in arrival order; `submit` raises `Overloaded` for one
    more than `max_concurrent_requests`, running and waiting.

    Args:
        generator (`StaticLMGenerator`):
            The loaded model, never run itself: each thread runs a copy.
        max_running_requests (`int`):
            Requests generated at once.
        max_concurrent_requests (`int`):
            Requests held at once, running or waiting.
    """

    def __init__(self, generator: StaticLMGenerator, max_running_requests: int, max_concurrent_requests: int) -> None:
        self.generator = generator
        self.max_concurrent_requests = max_concurrent_requests
        self._executor = ThreadPoolExecutor(max_running_requests, thread_name_prefix='staticlm-generate')
        self._local = threading.local()
        eos = generator.generation_config.eos_token_id
        self._eos_ids = np.array([] if eos is None else np.atleast_1d(eos), dtype=np.int64)
        self._held = 0  # changed only on the event loop's thread

    async def submit(self, generation: Generation) -> list[np.ndarray]:
        """The new tokens of each row of `generation`, ending at its end token if it reached one."""
        if self._held >= self.max_concurrent_requests:
            raise Overloaded(f'the server holds {self._held} requests, its max_concurrent_requests')
        self._held += 1
        try:
            return await asyncio.wrap_future(self._executor.submit(self._run, generation))
        finally:
            self._held -= 1

    def _run(self, generation: Generation) -> list[np.ndarray]:
        generator = getattr(self._local, 'generator', None)
        if generator is None:
            # A shallow copy of the backend shares the weights (the torch module, the ONNX Runtime session, whose
            # run is thread-safe) and keeps its own cache, which the backend replaces at each reset.
            loaded = self.generator
            generator = StaticLMGenerator(copy.copy(loaded.backend), loaded.generation_config, loaded.max_positions)
            self._local.generator = generator
        # The generator takes rows of one length, so the rows of each length go as one batch.
        by_length: dict[int, list[int]] = {}
        for index, row in enumerate(generation.rows):
            by_length.setdefault(len(row), []).append(index)
        new: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * len(generation.rows)
        for length, indices in by_length.items():
            out = generator.generate(
                np.array([generation.rows[i] for i in indices], dtype=np.int64),
                max_new_tokens=generation.max_new_tokens,
                do_sample=generation.do_sample,
                temperature=generation.temperature,
                top_k=generation.top_k,
                top_p=generation.top_p,
                seed=generation.seed,
            )
            for index, tokens in zip(indices, out[:, length:]):
                ends = np.flatnonzero(np.isin(tokens, self._eos_ids))
                new[index] = tokens[: ends[0] + 1] if ends.size else tokens
        return new

    def ends(self, tokens: np.ndarray) -> bool:
        """Whether `tokens`, as `submit` returns them, end with an end token."""
        return bool(tokens.size and np.isin(tokens[-1], self._eos_ids))


class _RequestError(HTTPException):
    # An HTTPException, which FastAPI passes on as it is when reading the body raises it.
    def __init__(self, status: int, message: str) -> None:
        super().__init__(status, message)


def _error(status: int, message: str, error_type: str) -> JSONResponse:
    """An error in the shape of OpenAI's API, which its clients read."""
    return JSONResponse({'error': {'message': message, 'type': error_type, 'param': None, 'code': None}}, status)


def _problem(detail: dict[str, Any]) -> str:
    """One validation error, named by the field: `loc` starts with `body`."""
    where = '.'.join(str(part) for part in detail['loc'][1:]) or 'body'
    # A validator's own message, without pydantic's 'Value error, ' before it.
    return f'{where}: {detail.get("ctx", {}).get("error", detail["msg"])}'


def _continuation(tokenizer: PreTrainedTokenizerBase, prompt: list[int], new: list[int]) -> str:
    """The text that `new` adds to `prompt`, so that the prompt's text and it join into the whole."""
    # Decoded alone, a WordPiece continuation loses the space before it and keeps the ## of a word piece.
    before, whole, alone = tokenizer.batch_decode([prompt, prompt + new, new], skip_special_tokens=True)
    # A tokenizer whose decoding of the prompt changes with what follows gets the new tokens decoded alone.
    return whole[len(before) :] if whole.startswith(before) else alone


def _listens_on_loopback(host: str) -> bool:
    """Whether every address the listen address `host` resolves to is a loopback address, as the socket binds
    them: `127.1` and `LOCALHOST` are loopback too."""
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except OSError:
        return False
    # getaddrinfo gives a link-local IPv6 address with its zone id, which ip_address does not take on every version.
    return bool(addresses) and all(ipaddress.ip_address(str(a).partition('%')[0]).is_loopback for a in addresses)


def _names_loopback(header: str) -> bool:
    """Whether a Host header names `localhost` or a loopback address, with or without a port: `localhost:8000`,
    `127.0.0.1`, `[::1]:8000`. The name is compared as text and never resolved: a client chooses it."""
    name, _, port = header.rpartition(':') if not header.endswith(']') else (header, '', '')
    host = (name if name and port.isascii() and port.isdigit() else header).lower().strip('[]')
    try:
        return host == 'localhost' or ('%' not in host and ipaddress.ip_address(host).is_loopback)
    except ValueError:
        return False


class _Guard:
    """ASGI middleware in front of the app. A body of more than `payload_limit` bytes is a 413 before it is parsed:
    by its Content-Length, else as soon as more arrives. With `loopback`, a Host header that names another host is a
    400, so that a web page cannot reach a server on a loopback address through DNS rebinding. A POST whose body is
    not declared as JSON is a 415: a web page can send such a body to another site without asking, and a JSON one
    only after a preflight that this server does not answer."""

    def __init__(self, app: ASGIApp, payload_limit: int, loopback: bool) -> None:
        self.app, self.payload_limit, self.loopback = app, payload_limit, loopback

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        host = headers.get('host', '')
        if self.loopback and not _names_loopback(host):
            message = f'Host {host!r} is not a loopback host name, as the server listens on loopback'
            await _error(400, message, 'invalid_request_error')(scope, receive, send)
            return
        if scope['method'] == 'POST' and headers.get('content-type', '').partition(';')[0].strip().lower() != JSON:
            await _error(415, f'the request body must be {JSON}', 'invalid_request_error')(scope, receive, send)
            return
        too_large = f'the request body is larger than payload_limit={self.payload_limit} bytes'
        length = headers.get('content-length', '')
        if length.isascii() and length.isdigit() and int(length) > self.payload_limit:
            await _error(413, too_large, 'invalid_request_error')(scope, receive, send)
            return
        received = 0

        async def limited() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get('body', b''))
            if received > self.payload_limit:
                raise _RequestError(413, too_large)
            return message

        await self.app(scope, limited, send)


def build_app(generator: StaticLMGenerator, tokenizer: PreTrainedTokenizerBase, args: ServeArguments) -> FastAPI:
    """The FastAPI app of `staticlm serve`: `POST /v1/completions`, `GET /v1/models` and `GET /health`.

    Args:
        generator (`StaticLMGenerator`):
            The loaded model.
        tokenizer (`PreTrainedTokenizerBase`):
            Its tokenizer.
        args (`ServeArguments`):
            The arguments of `staticlm serve`. `/v1/models` lists `model_name_or_path` as the model's id, which a
            request's `model` must equal when it is set.
    """
    model_id = args.model_name_or_path
    max_client_batch_size = args.max_client_batch_size
    engine = Engine(generator, args.max_running_requests, args.max_concurrent_requests)
    created = int(time.time())
    app = FastAPI(
        title='staticlm serve',
        description=f'OpenAI-compatible completions with {model_id}. No authentication.',
    )
    app.add_middleware(_Guard, payload_limit=args.payload_limit, loopback=_listens_on_loopback(args.host))

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, error: RequestValidationError) -> JSONResponse:
        return _error(400, '; '.join(_problem(detail) for detail in error.errors()), 'invalid_request_error')

    @app.exception_handler(_RequestError)
    async def _refused(request: Request, error: _RequestError) -> JSONResponse:
        return _error(error.status_code, error.detail, 'invalid_request_error')

    @app.exception_handler(Overloaded)
    async def _overloaded(request: Request, error: Overloaded) -> JSONResponse:
        return _error(503, f'{error}; try again later', 'server_overloaded')

    @app.get('/health')
    async def health() -> dict[str, str]:
        return {'status': 'ok'}

    @app.get('/v1/models')
    async def models() -> ModelList:
        return ModelList(data=[ModelCard(id=model_id, created=created)])

    @app.post('/v1/completions')
    async def completions(request: CompletionRequest) -> Completion:
        if request.model is not None and request.model != model_id:
            raise _RequestError(404, f'model {request.model!r} is not served; this server serves {model_id!r}')
        prompts = [request.prompt] if isinstance(request.prompt, str) else request.prompt
        if len(prompts) * request.n > max_client_batch_size:
            raise _RequestError(
                400,
                f'{len(prompts)} prompts times n={request.n} ask for {len(prompts) * request.n} completions, '
                f'more than max_client_batch_size={max_client_batch_size}',
            )
        # In a worker thread, so that a long prompt does not hold up the other requests.
        encoded = await asyncio.to_thread(tokenizer, prompts, add_special_tokens=False)
        ids: list[list[int]] = encoded['input_ids']
        for number, row in enumerate(ids):
            if not row:
                raise _RequestError(400, f'prompt {number} has no tokens')
            # The last new token is returned, not fed back, so it takes no position.
            limit = generator.max_positions
            if limit is not None and len(row) + request.max_tokens - 1 > limit:
                raise _RequestError(
                    400,
                    f'prompt {number} has {len(row)} tokens; with max_tokens={request.max_tokens} they need '
                    f'{len(row) + request.max_tokens - 1} positions, but the model has {limit}',
                )
        rows = [row for row in ids for _ in range(request.n)]
        new = await engine.submit(
            Generation(
                rows=rows,
                max_new_tokens=request.max_tokens,
                do_sample=request.do_sample(),
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                seed=request.seed,
            )
        )
        stops = [engine.ends(tokens) for tokens in new]
        texts = [
            _continuation(tokenizer, row, (tokens[:-1] if stop else tokens).tolist())
            for row, tokens, stop in zip(rows, new, stops)
        ]
        choices = [
            CompletionChoice(index=index, text=text, finish_reason='stop' if stop else 'length')
            for index, (text, stop) in enumerate(zip(texts, stops))
        ]
        prompt_tokens = sum(len(row) for row in ids)
        completion_tokens = sum(len(tokens) for tokens in new)
        return Completion(
            id=f'cmpl-{uuid.uuid4().hex}',
            created=int(time.time()),
            model=model_id,
            choices=choices,
            usage=CompletionUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    return app


def serve(args: ServeArguments) -> None:
    """Load the model and its tokenizer and serve them with Uvicorn until the process is stopped."""
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    generator = StaticLMGenerator.from_pretrained(
        args.model_name_or_path, backend=args.backend, model_kwargs=args.backend_settings()
    )
    uvicorn.run(build_app(generator, tokenizer, args), host=args.host, port=args.port)
