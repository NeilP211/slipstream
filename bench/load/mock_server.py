"""Scripted OpenAI-style completions server, used to validate the load client (oracle O12).

`POST /v1/completions` streams `max_tokens` one-token SSE chunks: the first is written
`ttft` seconds after the request arrived (measured from arrival, so the injected value is
exact up to timer accuracy), then one every `tpot` seconds, then a `finish_reason` chunk, a
usage chunk and `data: [DONE]`. Request `k` (the `x-request-index` header the client sends)
takes `ttft[k % len(ttft)]`, fails with HTTP 500 when `k % fail_every == fail_every - 1`, and
never answers when `k % hang_every == hang_every - 1`. A request without the header (the
client's warm-up) is unscripted: `ttft[0]`, no failure, logged with index null.
`GET /log` returns, per request, its index, arrival time and first-chunk write time
(`time.perf_counter`, which is a system-wide monotonic clock on macOS and Linux, so the client
can compare it with its own timestamps).

    uv run python bench/load/mock_server.py --port 8099 --ttft 0.05,0.2 --tpot 0.01
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route


def _sse(obj) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode()


def create_app(
    ttft: list[float], tpot: float, fail_every: int = 0, hang_every: int = 0
) -> Starlette:
    log: list[dict] = []

    async def completions(request: Request):
        recv = time.perf_counter()
        hdr = request.headers.get("x-request-index")
        idx = int(hdr) if hdr is not None else None
        entry = {"i": idx, "recv": recv, "first": None}
        log.append(entry)
        body = await request.json()
        n = int(body.get("max_tokens") or 16)
        if idx is not None and fail_every and idx % fail_every == fail_every - 1:
            return JSONResponse({"error": {"message": "scripted failure"}}, status_code=500)
        if idx is not None and hang_every and idx % hang_every == hang_every - 1:
            await asyncio.sleep(3600)
        due = recv + ttft[(idx or 0) % len(ttft)]

        async def stream():
            nonlocal due
            for k in range(n):
                await asyncio.sleep(max(0.0, due - time.perf_counter()))
                chunk = _sse({"object": "text_completion", "choices": [
                    {"index": 0, "text": f" t{k}", "finish_reason": None}]})  # fmt: skip
                if k == 0:
                    entry["first"] = time.perf_counter()
                yield chunk
                due += tpot
            yield _sse({"choices": [{"index": 0, "text": "", "finish_reason": "length"}]})
            usage = {"prompt_tokens": 1, "completion_tokens": n, "total_tokens": n + 1}
            yield _sse({"choices": [], "usage": usage})
            yield b"data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    async def models(request: Request):
        return JSONResponse({"object": "list", "data": [{"id": "mock", "object": "model"}]})

    async def health(request: Request):
        return JSONResponse({"status": "ok"})

    async def get_log(request: Request):
        return JSONResponse(log)

    return Starlette(routes=[
        Route("/v1/completions", completions, methods=["POST"]),
        Route("/v1/models", models), Route("/health", health), Route("/log", get_log),
    ])  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="scripted completions server for client tests")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--ttft", default="0.1", help="seconds, comma list cycled by request index")
    p.add_argument("--tpot", type=float, default=0.01, help="seconds between chunks")
    p.add_argument("--fail-every", type=int, default=0, help="HTTP 500 for every Nth request")
    p.add_argument("--hang-every", type=int, default=0, help="no answer for every Nth request")
    args = p.parse_args(argv)
    ttft = [float(x) for x in args.ttft.split(",")]
    app = create_app(ttft, args.tpot, args.fail_every, args.hang_every)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
