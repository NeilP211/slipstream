"""OpenAI-compatible HTTP server (starlette plus uvicorn) over one engine.

Threads: `EngineWorker` runs one engine thread that builds the model and the engine (every MLX
object lives on that thread) and then steps the engine while it has work. HTTP handlers run on
the asyncio loop. They tokenize, build a `Request`, check it against the scheduler config (so
an oversized request is a 400 before any byte is streamed) and submit it through the engine's
inbox. The engine thread hands each token and finish event back to the handler's
`asyncio.Queue` with `loop.call_soon_threadsafe`.

Text: the handler turns tokens into text with `IncrementalDetokenizer` (special tokens
skipped; an EOS that ends the request is not shown) and cuts it at stop strings with
`StopMatcher`. A stop string ends the response at once with `finish_reason: "stop"` and cancels
the request in the engine; `usage.completion_tokens` counts the tokens generated up to and
including the one that completed the stop string.

Disconnects: a streaming response cancels its request when the response ends for any reason
other than a normal finish (the client went away, the task was cancelled, a send failed). A
non-streaming handler polls `is_disconnected` while it waits and cancels on a disconnect.
Cancelled requests release their blocks at the engine's next step.

Endpoints: `POST /v1/completions`, `POST /v1/chat/completions` (SSE when `stream`),
`GET /v1/models`, `GET /health`, `GET /metrics` (JSON counters from the engine thread).
Unsupported parameters (`n > 1`, `logprobs`, tools, penalties, ...) are refused with HTTP 400.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import threading
import time
import traceback
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request as HTTPRequest
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from slipstream.core.scheduler import Request, RequestRejected
from slipstream.engine import Engine
from slipstream.tokenizer import ChatTemplateError, IncrementalDetokenizer, StopMatcher, Tokenizer

# ---------------------------------------------------------------------------------------------
# request parsing (pure Python)


class APIError(Exception):
    def __init__(self, message: str, param: str | None = None, status: int = 400,
                 kind: str = "invalid_request_error"):  # fmt: skip
        super().__init__(message)
        self.message, self.param, self.status, self.kind = message, param, status, kind

    def response(self) -> JSONResponse:
        body = {"message": self.message, "type": self.kind, "param": self.param, "code": None}
        return JSONResponse({"error": body}, status_code=self.status)


def _is(v: Any, *vals: Any) -> bool:
    return any(v is x or (type(v) is type(x) and v == x) for x in vals)


# Each entry says when a value asks for something this server does not do.
_UNSUPPORTED: dict[str, Callable[[Any], bool]] = {
    "n": lambda v: not _is(v, None, 1),
    "best_of": lambda v: not _is(v, None, 1),
    "logprobs": lambda v: not _is(v, None, False, 0),
    "top_logprobs": lambda v: not _is(v, None, 0),
    "echo": lambda v: not _is(v, None, False),
    "suffix": lambda v: not _is(v, None, ""),
    "tools": lambda v: v not in (None, []),
    "tool_choice": lambda v: not _is(v, None, "none"),
    "functions": lambda v: v not in (None, []),
    "function_call": lambda v: not _is(v, None, "none"),
    "logit_bias": lambda v: v not in (None, {}),
    "presence_penalty": lambda v: v not in (None, 0),
    "frequency_penalty": lambda v: v not in (None, 0),
    "repetition_penalty": lambda v: v not in (None, 1),
    "response_format": lambda v: v is not None and v != {"type": "text"},
}

U64 = 2**64


@dataclass
class GenParams:
    chat: bool
    max_tokens: int
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None
    stop: tuple[str, ...] = ()
    stream: bool = False
    include_usage: bool = False
    ignore_eos: bool = False
    prompt: str | list[int] | None = None  # completions
    messages: list[dict] | None = None  # chat
    template_kwargs: dict = field(default_factory=dict)


def _number(
    body: dict, key: str, default: float | None, *, integer: bool = False,
    lo: float | None = None, hi: float | None = None, lo_open: bool = False,
) -> Any:  # fmt: skip
    v = body.get(key)
    if v is None:
        return default
    ok_type = int if integer else (int, float)
    if isinstance(v, bool) or not isinstance(v, ok_type):
        raise APIError(f"'{key}' must be {'an integer' if integer else 'a number'}", key)
    if lo is not None and (v <= lo if lo_open else v < lo):
        raise APIError(f"'{key}' must be {'>' if lo_open else '>='} {lo}, got {v}", key)
    if hi is not None and v > hi:
        raise APIError(f"'{key}' must be <= {hi}, got {v}", key)
    return v


def _bool(body: dict, key: str) -> bool:
    v = body.get(key)
    if v is None:
        return False
    if not isinstance(v, bool):
        raise APIError(f"'{key}' must be a boolean", key)
    return v


def _text_content(content: Any, i: int) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text":
                raise APIError("only text content parts are supported", f"messages[{i}].content")
            if not isinstance(part.get("text"), str):
                raise APIError("a text part needs a string 'text'", f"messages[{i}].content")
            parts.append(part["text"])
        return "\n".join(parts)
    raise APIError("message content must be a string or a list of text parts",
                   f"messages[{i}].content")  # fmt: skip


def _messages(v: Any) -> list[dict]:
    if not isinstance(v, list) or not v:
        raise APIError("'messages' must be a non-empty list", "messages")
    out = []
    for i, m in enumerate(v):
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise APIError("each message needs a string 'role'", f"messages[{i}]")
        out.append({"role": m["role"], "content": _text_content(m.get("content"), i)})
    return out


def _prompt(v: Any) -> str | list[int]:
    if isinstance(v, list) and len(v) == 1 and isinstance(v[0], (str, list)):
        v = v[0]  # a batch of one
    if isinstance(v, str):
        return v
    if isinstance(v, list) and v and all(type(t) is int and t >= 0 for t in v):
        return v
    if isinstance(v, list) and v and all(isinstance(t, (str, list)) for t in v):
        raise APIError("batched prompts are not supported: send one prompt per request", "prompt")
    raise APIError("'prompt' must be a string or a non-empty list of token ids", "prompt")


def parse_request(body: Any, *, chat: bool, model_name: str, default_max_tokens: int) -> GenParams:
    if not isinstance(body, dict):
        raise APIError("the request body must be a JSON object")
    for key, unsupported in _UNSUPPORTED.items():
        if key in body and unsupported(body[key]):
            raise APIError(f"'{key}' is not supported by this server (value {body[key]!r})", key)
    model = body.get("model")
    if model is not None and model != model_name:
        raise APIError(f"model '{model}' is not served here (this server runs '{model_name}')",
                       "model", status=404, kind="not_found_error")  # fmt: skip
    if chat:
        key = "max_completion_tokens" if body.get("max_completion_tokens") is not None else None
        max_tokens = _number(body, key or "max_tokens", default_max_tokens, integer=True, lo=1)
    else:
        max_tokens = _number(body, "max_tokens", 16, integer=True, lo=1)
    top_k = _number(body, "top_k", 0, integer=True, lo=-1)
    stop = body.get("stop")
    if stop is None:
        stop = ()
    elif isinstance(stop, str):
        stop = (stop,)
    elif isinstance(stop, list) and all(isinstance(s, str) for s in stop):
        stop = tuple(stop)
    else:
        raise APIError("'stop' must be a string or a list of strings", "stop")
    opts = body.get("stream_options")
    if opts is not None and not isinstance(opts, dict):
        raise APIError("'stream_options' must be an object", "stream_options")
    tkw = body.get("chat_template_kwargs")
    if tkw is not None and not isinstance(tkw, dict):
        raise APIError("'chat_template_kwargs' must be an object", "chat_template_kwargs")
    gp = GenParams(
        chat=chat,
        max_tokens=max_tokens,
        temperature=float(_number(body, "temperature", 1.0, lo=0)),
        top_p=float(_number(body, "top_p", 1.0, lo=0, hi=1, lo_open=True)),
        top_k=max(0, top_k),  # 0 and -1 both mean no top-k filter
        seed=_number(body, "seed", None, integer=True, lo=0, hi=U64 - 1),
        stop=stop,
        stream=_bool(body, "stream"),
        include_usage=bool(opts and _bool(opts, "include_usage")),
        ignore_eos=_bool(body, "ignore_eos"),
        template_kwargs=dict(tkw or {}),
    )
    if chat:
        if "messages" not in body:
            raise APIError("'messages' is required", "messages")
        gp.messages = _messages(body["messages"])
    else:
        if "prompt" not in body:
            raise APIError("'prompt' is required", "prompt")
        gp.prompt = _prompt(body["prompt"])
    return gp


# ---------------------------------------------------------------------------------------------
# engine thread


Sink = Callable[[tuple], None]


class EngineWorker:
    """Owns the engine on one thread. `build` runs on that thread and returns the engine and the
    tokenizer. Sink items: `("token", id, cached_tokens)`, `("done", reason, usage)` and
    `("error", message)`."""

    def __init__(self, build: Callable[[], tuple[Engine, Tokenizer]]):
        self._build = build
        self.engine: Engine | None = None
        self.tokenizer: Tokenizer | None = None
        self.failure: str | None = None
        self.stats: dict[str, Any] = {}
        self._sinks: dict[int, Sink] = {}
        self._ids = itertools.count()
        self._ids_lock = threading.Lock()
        self._wake = threading.Event()
        self._ready = threading.Event()
        self._stopping = False
        self._finished: Counter[str] = Counter()
        self._totals = Counter()
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)

    # lifecycle
    def start(self, timeout: float | None = None) -> None:
        self._thread.start()
        if not self._ready.wait(timeout):
            raise TimeoutError("the engine did not finish loading")
        if self.failure is not None:
            raise RuntimeError(f"engine failed to start: {self.failure}")

    def stop(self) -> None:
        self._stopping = True
        self._wake.set()
        self._thread.join(timeout=10)

    @property
    def alive(self) -> bool:
        return self._ready.is_set() and self.failure is None and self._thread.is_alive()

    # requests (any thread)
    def new_request(self, prompt: list[int], gp: GenParams) -> Request:
        with self._ids_lock:
            rid = next(self._ids)
        try:
            req = Request(
                rid, prompt, gp.max_tokens, temperature=gp.temperature, top_p=gp.top_p,
                top_k=gp.top_k, seed=gp.seed, eos_ids=frozenset(self.tokenizer.eos_ids),
                ignore_eos=gp.ignore_eos,
            )  # fmt: skip
            self.engine.scheduler.check(req)
        except (ValueError, RequestRejected) as e:
            raise APIError(str(e)) from e
        return req

    def submit(self, req: Request, sink: Sink) -> None:
        if not self.alive:
            raise APIError(f"engine is down: {self.failure}", status=503, kind="server_error")
        self._sinks[req.req_id] = sink
        self._totals["submitted"] += 1
        self.engine.submit(req)
        self._wake.set()

    def cancel(self, req_id: int) -> None:
        if self.engine is not None:
            self.engine.cancel(req_id)
            self._wake.set()

    # engine thread
    def _run(self) -> None:
        try:
            self.engine, self.tokenizer = self._build()
        except BaseException as e:  # noqa: BLE001 - reported to the caller of start()
            self.failure = f"{type(e).__name__}: {e}"
            traceback.print_exc()
            self._ready.set()
            return
        self._update_stats()
        self._ready.set()
        engine = self.engine
        try:
            while not self._stopping:
                self._wake.clear()
                if not engine.has_work():
                    self._wake.wait(0.5)
                    continue
                self._dispatch(engine.step())
                self._update_stats()
        except BaseException as e:  # noqa: BLE001 - every waiting client gets the reason
            self.failure = f"{type(e).__name__}: {e}"
            traceback.print_exc()
            for sink in list(self._sinks.values()):
                sink(("error", f"engine failed: {self.failure}"))
            self._sinks.clear()

    def _dispatch(self, events) -> None:
        engine = self.engine
        for ev in events:
            sink = self._sinks.get(ev.req_id)
            if ev.token is not None:
                self._totals["tokens"] += 1
                if sink is not None:
                    sink(("token", ev.token, engine.seq(ev.req_id).cached_tokens))
            if ev.finish_reason is None:
                continue
            self._finished[ev.finish_reason] += 1
            if ev.finish_reason == "error":
                msg = engine.errors.pop(ev.req_id, "request rejected")
                if sink is not None:
                    sink(("error", msg))
            else:
                seq = engine.seq(ev.req_id)
                n_prompt, n_out = len(seq.req.prompt), len(seq.generated)
                self._totals["prompt_tokens"] += n_prompt
                self._totals["cached_tokens"] += seq.cached_tokens
                if sink is not None:
                    sink(("done", ev.finish_reason, _usage(n_prompt, n_out, seq.cached_tokens)))
            self._sinks.pop(ev.req_id, None)
            engine.scheduler.seqs.pop(ev.req_id, None)  # finished: nothing refers to it again

    def _update_stats(self) -> None:
        e = self.engine
        s = e.scheduler
        self.stats = {
            "steps": e.steps,
            "running": len(s.running),
            "waiting": len(s.waiting),
            "in_flight": len(self._sinks),
            "num_blocks": s.alloc.num_blocks,
            "block_size": s.bs,
            "live_blocks": s.alloc.live_count(),
            "cached_blocks": s.index.cached_count(),
            "peak_live_blocks": s.alloc.peak_live_blocks,
            "preemptions": s.preemptions,
            "requests_submitted": self._totals["submitted"],
            "requests_finished": dict(self._finished),
            "tokens_generated": self._totals["tokens"],
            "prompt_tokens": self._totals["prompt_tokens"],
            "cached_tokens": self._totals["cached_tokens"],
            "step_time": e.timing(),  # totals in seconds: plan, build, eval, commit, host
            "last_step_time": e.last_timing,
            "lookahead_steps": e.lookahead_steps,
        }


def _usage(n_prompt: int, n_out: int, cached: int) -> dict:
    return {
        "prompt_tokens": n_prompt,
        "completion_tokens": n_out,
        "total_tokens": n_prompt + n_out,
        "prompt_tokens_details": {"cached_tokens": cached},
    }


# ---------------------------------------------------------------------------------------------
# generation as seen by one HTTP request


class EngineError(RuntimeError):
    pass


class Generation:
    """One submitted request: yields `("text", delta)` items and ends with
    `("end", finish_reason, usage)`."""

    def __init__(self, worker: EngineWorker, req: Request, gp: GenParams):
        self.worker, self.req, self.gp = worker, req, gp
        self.done = False
        self.queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        worker.submit(req, lambda item: loop.call_soon_threadsafe(self.queue.put_nowait, item))

    def cancel(self) -> None:
        if not self.done:
            self.done = True
            self.worker.cancel(self.req.req_id)

    async def items(self) -> AsyncIterator[tuple]:
        tok = self.worker.tokenizer
        eos = set(tok.eos_ids)
        detok = IncrementalDetokenizer(tok, skip_special_tokens=True)
        stops = StopMatcher(self.gp.stop)
        n_out = cached = 0
        n_prompt = len(self.req.prompt)
        while True:
            item = await self.queue.get()
            if item[0] == "token":
                _, tid, cached = item
                n_out += 1
                if tid in eos and not self.gp.ignore_eos:
                    continue  # the EOS that ends the request is not text
                emit, hit = stops.feed(detok.push(tid))
                if emit:
                    yield ("text", emit)
                if hit:
                    self.cancel()
                    yield ("end", "stop", _usage(n_prompt, n_out, cached))
                    return
            elif item[0] == "done":
                _, reason, usage = item
                emit, hit = stops.feed(detok.flush())
                if not hit:
                    emit += stops.flush()
                self.done = True
                if emit:
                    yield ("text", emit)
                if reason not in ("stop", "length"):
                    raise EngineError(f"request ended with reason {reason!r}")
                yield ("end", "stop" if hit else reason, usage)
                return
            else:
                self.done = True
                raise EngineError(item[1])


class _SSEResponse(StreamingResponse):
    """Cancels the request whenever the response ends before the generation finished."""

    def __init__(self, content, gen: Generation):
        super().__init__(
            content, media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )  # fmt: skip
        self.gen = gen

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.gen.cancel()


def _sse(obj: Any) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


# ---------------------------------------------------------------------------------------------
# app


@dataclass
class ServerConfig:
    model_name: str
    default_max_tokens: int = 256
    disconnect_poll_s: float = 0.25


def create_app(worker: EngineWorker, cfg: ServerConfig) -> Starlette:
    created = int(time.time())
    counters: Counter[str] = Counter()

    def tokenize(gp: GenParams) -> list[int]:
        tok = worker.tokenizer
        if gp.chat:
            try:
                return tok.apply_chat_template(gp.messages, True, **gp.template_kwargs)
            except ChatTemplateError as e:
                raise APIError(str(e), "messages") from e
        if isinstance(gp.prompt, str):
            return tok.encode(gp.prompt)
        bad = [t for t in gp.prompt if t >= tok.vocab_size]
        if bad:
            raise APIError(f"token id {bad[0]} is outside the vocabulary ({tok.vocab_size})",
                           "prompt")  # fmt: skip
        return list(gp.prompt)

    async def handle(request: HTTPRequest, chat: bool) -> Response:
        counters["requests"] += 1
        try:
            try:
                body = json.loads(await request.body())
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise APIError(f"the request body is not valid JSON: {e}") from e
            gp = parse_request(body, chat=chat, model_name=cfg.model_name,
                               default_max_tokens=cfg.default_max_tokens)  # fmt: skip
            req = worker.new_request(tokenize(gp), gp)
            gen = Generation(worker, req, gp)
        except APIError as e:
            counters[f"http_{e.status}"] += 1
            return e.response()
        rid = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex}"
        if gp.stream:
            return _SSEResponse(_stream_body(gen, gp, rid), gen)
        return await _complete(request, gen, gp, rid)

    async def _complete(request: HTTPRequest, gen: Generation, gp: GenParams,
                        rid: str) -> Response:  # fmt: skip
        async def collect() -> tuple[str, str, dict]:
            text = []
            async for item in gen.items():
                if item[0] == "text":
                    text.append(item[1])
                else:
                    return "".join(text), item[1], item[2]
            raise EngineError("generation ended without a finish")

        task = asyncio.ensure_future(collect())
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=cfg.disconnect_poll_s)
                if done:
                    break
                if await request.is_disconnected():
                    counters["disconnects"] += 1
                    task.cancel()
                    gen.cancel()
                    return Response(status_code=499)
            text, reason, usage = task.result()
        except EngineError as e:
            return APIError(str(e), status=500, kind="server_error").response()
        finally:
            gen.cancel()
        if gp.chat:
            choice = {"index": 0, "message": {"role": "assistant", "content": text},
                      "logprobs": None, "finish_reason": reason}  # fmt: skip
            obj = "chat.completion"
        else:
            choice = {"index": 0, "text": text, "logprobs": None, "finish_reason": reason}
            obj = "text_completion"
        return JSONResponse({
            "id": rid, "object": obj, "created": int(time.time()), "model": cfg.model_name,
            "choices": [choice], "usage": usage,
        })  # fmt: skip

    async def _stream_body(gen: Generation, gp: GenParams, rid: str) -> AsyncIterator[str]:
        t = int(time.time())
        obj = "chat.completion.chunk" if gp.chat else "text_completion"

        def chunk(choice: dict | None, usage: dict | None = None) -> str:
            c = {"id": rid, "object": obj, "created": t, "model": cfg.model_name,
                 "choices": [choice] if choice is not None else []}  # fmt: skip
            if gp.include_usage:
                c["usage"] = usage
            return _sse(c)

        def choice(text: str | None, reason: str | None, role: bool = False) -> dict:
            if not gp.chat:
                return {"index": 0, "text": text or "", "logprobs": None, "finish_reason": reason}
            delta: dict = {"role": "assistant"} if role else {}
            if text is not None:
                delta["content"] = text
            return {"index": 0, "delta": delta, "logprobs": None, "finish_reason": reason}

        if gp.chat:
            yield chunk(choice("", None, role=True))
        try:
            async for item in gen.items():
                if item[0] == "text":
                    yield chunk(choice(item[1], None))
                else:
                    _, reason, usage = item
                    yield chunk(choice(None, reason))
                    if gp.include_usage:
                        yield chunk(None, usage)
        except EngineError as e:
            err = {"message": str(e), "type": "server_error", "param": None, "code": None}
            yield _sse({"error": err})
        yield "data: [DONE]\n\n"

    async def completions(request: HTTPRequest) -> Response:
        return await handle(request, chat=False)

    async def chat_completions(request: HTTPRequest) -> Response:
        return await handle(request, chat=True)

    async def models(request: HTTPRequest) -> Response:
        card = {"id": cfg.model_name, "object": "model", "created": created,
                "owned_by": "slipstream"}  # fmt: skip
        return JSONResponse({"object": "list", "data": [card]})

    async def health(request: HTTPRequest) -> Response:
        if worker.alive:
            return JSONResponse({"status": "ok", "model": cfg.model_name})
        return JSONResponse({"status": "down", "reason": worker.failure}, status_code=503)

    async def metrics(request: HTTPRequest) -> Response:
        return JSONResponse({"model": cfg.model_name, "alive": worker.alive, **worker.stats,
                             "http": dict(counters)})  # fmt: skip

    routes = [
        Route("/v1/completions", completions, methods=["POST"]),
        Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        Route("/v1/models", models, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/metrics", metrics, methods=["GET"]),
    ]
    return Starlette(routes=routes)


def serve(app: Starlette, host: str, port: int, log_level: str = "warning") -> None:
    import uvicorn

    config = uvicorn.Config(app, host=host, port=port, log_level=log_level, access_log=False)
    uvicorn.Server(config).run()
