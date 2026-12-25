"""Open-loop load client for OpenAI-style `/v1/completions` servers (benchmark B3).

Requests are sent on a schedule fixed before the run (Poisson arrivals at `--rate` with a fixed
seed), each from its own asyncio task, so a slow response never delays a later send (no
coordinated omission). The connection pool has no size limit for the same reason. Every
request streams (`stream: true`, `stream_options.include_usage`), is greedy (`temperature` 0),
carries no `seed`, and asks for EOS to be ignored (`ignore_eos`, switch off with
`--no-ignore-eos`; `--extra-body` adds fields such as `logit_bias` for servers without it).

Per request the JSON records the scheduled and actual send time, the time to first token (send
to the first SSE chunk with non-empty text), the arrival time of every text chunk, output token
counts (from `usage` when the server sends it, else the number of text chunks) and any error.
Failed and timed-out requests stay in the denominator: in the summary their time to first
token is infinite, so they count as SLO misses. Times come from `time.perf_counter`. Oracle
O12 (`tests/core/test_client_mock.py`) checks all of this against `mock_server.py`.

    uv run python bench/load/client.py --base-url http://127.0.0.1:8080 --workload burstgpt \\
        --rate 2 --requests 50 --out .scratch/load.json
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np

SLO_TTFT_S = (1.0, 2.0, 4.0)
SLO_TPOT_S = 0.1
WARM_CONNECTIONS = 8


def poisson_schedule(n: int, rate: float, seed: int) -> list[float]:
    """Send offsets in seconds: the first at 0, then exponential gaps of mean 1 / rate."""
    if n < 1 or rate <= 0:
        raise ValueError("need n >= 1 and rate > 0")
    gaps = np.random.default_rng(seed).exponential(1.0 / rate, size=n - 1)
    return [0.0, *np.cumsum(gaps).tolist()]


def parse_sse_line(line: str) -> dict | str | None:
    """A `data:` line as a JSON object, the string "[DONE]", or None for anything else."""
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if data == "[DONE]":
        return data
    return json.loads(data)


def new_record(i: int, scheduled_s: float, req: dict) -> dict:
    return {
        "i": i,
        "scheduled_s": scheduled_s,
        "send_s": None,
        "send_lag_s": None,
        "ok": False,
        "status": None,
        "error": None,
        "ttft_s": None,
        "e2e_s": None,
        "token_times_s": [],
        "chunks": 0,
        "output_tokens": 0,
        "output_tokens_source": None,
        "prompt_tokens": None,
        "target_prompt_tokens": req.get("target_prompt_tokens"),
        "expected_prompt_tokens": req.get("prompt_tokens"),
        "max_tokens": req["max_tokens"],
        "finish_reason": None,
        "tpot_s": None,
    }


async def send_one(
    client: httpx.AsyncClient, url: str, body: dict, rec: dict, t0: float, timeout: float
) -> dict:
    """Send one streaming request and fill `rec`. Never raises for a server or network fault."""
    send = time.perf_counter()
    rec["send_s"] = send - t0
    rec["send_lag_s"] = rec["send_s"] - rec["scheduled_s"]
    usage, done = None, False
    try:
        async with asyncio.timeout(timeout):
            headers = {"x-request-index": str(rec["i"])}
            async with client.stream("POST", url, json=body, headers=headers) as resp:
                rec["status"] = resp.status_code
                if resp.status_code != 200:
                    text = (await resp.aread()).decode(errors="replace")
                    rec["error"] = f"HTTP {resp.status_code}: {text[:200]}"
                    return rec
                async for line in resp.aiter_lines():
                    msg = parse_sse_line(line)
                    if msg is None:
                        continue
                    if msg == "[DONE]":
                        done = True
                        break
                    now = time.perf_counter() - send
                    if msg.get("usage"):
                        usage = msg["usage"]
                    for ch in msg.get("choices") or []:
                        if ch.get("text"):
                            rec["token_times_s"].append(now)
                        if ch.get("finish_reason"):
                            rec["finish_reason"] = ch["finish_reason"]
    except TimeoutError:
        rec["error"] = f"timeout after {timeout} s"
    except (httpx.HTTPError, json.JSONDecodeError, OSError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["e2e_s"] = time.perf_counter() - send
    times = rec["token_times_s"]
    rec["chunks"] = len(times)
    if times:
        rec["ttft_s"] = times[0]
    if usage and isinstance(usage.get("completion_tokens"), int):
        rec["output_tokens"], rec["output_tokens_source"] = usage["completion_tokens"], "usage"
        rec["prompt_tokens"] = usage.get("prompt_tokens")
    else:
        rec["output_tokens"], rec["output_tokens_source"] = len(times), "chunks"
    if rec["output_tokens"] > 1 and len(times) > 1:
        rec["tpot_s"] = (times[-1] - times[0]) / (rec["output_tokens"] - 1)
    if rec["error"] is None and not done:
        rec["error"] = "stream ended without [DONE]"
    if rec["error"] is None and not times:
        rec["error"] = "no text in the stream"
    rec["ok"] = rec["error"] is None
    return rec


def request_body(req: dict, model: str, ignore_eos: bool, extra: dict) -> dict:
    body = {
        "model": model,
        "prompt": req["prompt"],
        "max_tokens": req["max_tokens"],
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        body["ignore_eos"] = True
    body.update(extra)
    return body


async def _warm_up(client: httpx.AsyncClient, base_url: str, url: str, body: dict, timeout):
    """Run the code paths of a timed request once before the clock starts. Without this the
    first streamed requests of a run arrived about 10 ms late in the O12 runs (one-time costs
    on the first connections and the first streamed response). Opens a few connections, then
    streams one single-token completion (no `x-request-index` header, so a scripted server
    treats it as unscripted). Errors are ignored: the timed requests report their own."""
    models = base_url.rstrip("/") + "/v1/models"
    await asyncio.gather(
        *(client.get(models, timeout=30) for _ in range(WARM_CONNECTIONS)),
        return_exceptions=True,
    )
    try:
        async with asyncio.timeout(min(timeout, 120)):
            async with client.stream("POST", url, json=body) as resp:
                async for _ in resp.aiter_lines():
                    pass
    except (TimeoutError, httpx.HTTPError, OSError):
        pass


async def run_open_loop(
    base_url: str,
    requests: list[dict],
    schedule: list[float],
    model: str,
    timeout: float = 600.0,
    ignore_eos: bool = True,
    extra: dict | None = None,
    lead_s: float = 0.05,
) -> tuple[list[dict], float]:
    """Send request k at `t0 + schedule[k]` whatever is still in flight; wait for all.
    Returns the records and t0 (a `time.perf_counter` value)."""
    url = base_url.rstrip("/") + "/v1/completions"
    bodies = [request_body(r, model, ignore_eos, extra or {}) for r in requests]
    recs = [new_record(k, s, r) for k, (s, r) in enumerate(zip(schedule, requests, strict=True))]
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        await _warm_up(client, base_url, url, {**bodies[0], "max_tokens": 1}, timeout)
        # A full garbage collection over a large heap stalls the loop for long enough to delay
        # sends (about 200 ms in the O12 runs inside a long pytest process). Collect now and
        # freeze what exists, so collections during the run only scan objects it creates.
        gc.collect()
        gc.freeze()
        try:
            t0 = time.perf_counter() + lead_s
            tasks = []
            for k, rec in enumerate(recs):
                delay = t0 + rec["scheduled_s"] - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                task = send_one(client, url, bodies[k], rec, t0, timeout)
                tasks.append(asyncio.create_task(task))
            await asyncio.gather(*tasks)
        finally:
            gc.unfreeze()
    return recs, t0


def percentile(xs: list[float], q: float) -> float | None:
    """Nearest-rank percentile; inf entries (misses) sort last. None for an empty list."""
    if not xs:
        return None
    s = sorted(xs)
    return s[max(0, math.ceil(q / 100 * len(s)) - 1)]


def _finite(x: float | None) -> float | None:
    return None if x is None or math.isinf(x) else x


def summarize(recs: list[dict]) -> dict:
    """Run summary. A failed or timed-out request has an infinite TTFT, so a percentile that
    lands on one is reported as null and the SLO at that level fails. The clock starts at the
    scheduled time of the first record, so warm-ups that were dropped before do not count."""
    n = len(recs)
    ok = [r for r in recs if r["ok"]]
    ttfts = [r["ttft_s"] if r["ok"] else math.inf for r in recs]
    tpots = [r["tpot_s"] for r in ok if r["tpot_s"] is not None]
    mean_tpot = sum(tpots) / len(tpots) if tpots else None
    lags = [r["send_lag_s"] for r in recs if r["send_lag_s"] is not None]
    ends = [r["end_s"] if r.get("end_s") is not None else r["send_s"] + r["e2e_s"]
            for r in recs if r["e2e_s"] is not None]  # fmt: skip
    start = min((r["scheduled_s"] for r in recs), default=0.0)
    span = max(ends) - start if ends else 0.0
    arrivals = recs[-1]["scheduled_s"] - start if recs else 0.0
    out_tokens = sum(r["output_tokens"] for r in ok)
    p = {q: percentile(ttfts, q) for q in (50, 90, 95, 99)}
    slos = []
    for s in SLO_TTFT_S:
        p99_ok = p[99] is not None and p[99] <= s
        tpot_ok = mean_tpot is not None and mean_tpot <= SLO_TPOT_S
        met = sum(1 for r in ok if r["ttft_s"] <= s)
        slos.append({
            "ttft_s": s, "tpot_s": SLO_TPOT_S, "pass": p99_ok and tpot_ok,
            "within_ttft": met, "within_ttft_fraction": met / n if n else 0.0,
        })  # fmt: skip
    errors: dict[str, int] = {}
    for r in recs:
        if not r["ok"]:
            err = r["error"] or "?"
            key = "timeout" if err.startswith("timeout") else err[:40]
            errors[key] = errors.get(key, 0) + 1
    return {
        "requests": n,
        "successes": len(ok),
        "failures": n - len(ok),
        "errors": errors,
        "offered_rate": (n - 1) / arrivals if arrivals else None,
        "duration_s": span,
        "request_throughput": len(ok) / span if span else None,
        "output_token_throughput": out_tokens / span if span else None,
        "output_tokens": out_tokens,
        "send_lag_s": {"max": max(lags) if lags else None, "p99": percentile(lags, 99)},
        "ttft_s": {f"p{q}": _finite(v) for q, v in p.items()},
        "ttft_misses": sum(1 for x in ttfts if math.isinf(x)),
        "mean_tpot_s": mean_tpot,
        "slo": slos,
    }


def _git_sha() -> str | None:
    try:
        root = Path(__file__).resolve().parents[2]
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=10)  # fmt: skip
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def served_model(base_url: str) -> str:
    r = httpx.get(base_url.rstrip("/") + "/v1/models", timeout=10)
    r.raise_for_status()
    return r.json()["data"][0]["id"]


def load_requests(args, model: str) -> tuple[list[dict], dict]:
    if args.workload == "burstgpt":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import workloads

        return workloads.burstgpt_requests(args.requests, args.seed, args.tokenizer or model)
    rows = [json.loads(x) for x in Path(args.workload).read_text().splitlines() if x.strip()]
    if len(rows) < args.requests:
        raise SystemExit(f"{args.workload} has {len(rows)} requests, fewer than {args.requests}")
    return rows[: args.requests], {"workload": args.workload}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="open-loop load client for /v1/completions")
    p.add_argument("--base-url", required=True)
    p.add_argument("--workload", default="burstgpt", help="burstgpt, or a JSONL request file")
    p.add_argument("--rate", type=float, required=True, help="requests per second (Poisson)")
    p.add_argument("--requests", type=int, required=True)
    p.add_argument("--seed", type=int, default=2, help="workload and arrival seed (2 reporting)")
    p.add_argument("--model", default=None, help="model field (default: first of /v1/models)")
    p.add_argument("--tokenizer", default=None, help="burstgpt prompt tokenizer (default: model)")
    p.add_argument("--timeout", type=float, default=600.0, help="per-request deadline, seconds")
    p.add_argument("--ignore-eos", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--extra-body", default="{}", help="JSON object merged into every request")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    model = args.model or served_model(args.base_url)
    reqs, wmeta = load_requests(args, model)
    schedule = poisson_schedule(len(reqs), args.rate, args.seed)
    started = datetime.now(UTC).isoformat()
    load0 = os.getloadavg()
    recs, _ = asyncio.run(run_open_loop(
        args.base_url, reqs, schedule, model, timeout=args.timeout,
        ignore_eos=args.ignore_eos, extra=json.loads(args.extra_body),
    ))  # fmt: skip
    summary = summarize(recs)
    meta = {
        "base_url": args.base_url, "model": model, "rate": args.rate, "seed": args.seed,
        "requests": len(reqs), "timeout_s": args.timeout, "ignore_eos": args.ignore_eos,
        "extra_body": json.loads(args.extra_body), "arrivals": "poisson", "started": started,
        "loadavg_start": load0, "loadavg_end": os.getloadavg(), "git_sha": _git_sha(),
        "platform": platform.platform(), "provisional": True, **wmeta,
    }  # fmt: skip
    for r, q in zip(recs, reqs, strict=True):
        r["prompt_chars"] = len(q["prompt"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "summary": summary, "requests": recs}, indent=1))
    t = summary["ttft_s"]
    print(
        f"client: {summary['successes']}/{summary['requests']} succeeded at {args.rate} req/s "
        f"(errors {summary['errors'] or 'none'}); ttft p50 {t['p50']} p99 {t['p99']} s; "
        f"mean tpot {summary['mean_tpot_s']}; max send lag {summary['send_lag_s']['max']:.4f} s "
        f"-> {out}"
    )
    return 0 if summary["failures"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
