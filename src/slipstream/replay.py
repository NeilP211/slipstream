"""Trace replay (`slipstream replay`): run a JSONL trace of LLM calls through the engine and
report, per call, how much of each prompt the prefix cache served. Schema `slipstream.replay/v1`
(see `core/trace.py` for the input and report formats).

Timing:
- `arrival`: open loop; call i is released at `arrival_s / speed` whatever is still running.
- `closed`: release in file order with at most `concurrency` calls in flight. If the next
  call belongs to a busy session, wait for that session before releasing any more calls.
- `auto`: `arrival` when the trace carries `arrival_s`, else `closed`.

With `runner="fake"` the model is the toy LM of `core/fake.py` and every time is simulated by
its cost model: token columns are exact, times are not measurements (`simulated: true`).

With `runner="mlx"` the calls run on the real model named by `model` (a name from
`models.toml`) with a wall clock (`simulated: false`). The trace's `tokenizer` must be one the
model accepts (`fetch.model_identity`), checked before the model is loaded. Decoding is
greedy; free-running calls stop at the model's EOS ids unless `ignore_eos` is set.
"""

from __future__ import annotations

import dataclasses
import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from slipstream import fetch
from slipstream.core import trace as tracemod
from slipstream.core.fake import FakeRunner, ToyLM
from slipstream.core.scheduler import Request, Scheduler, SchedulerConfig
from slipstream.core.trace import SCHEMA, TraceCall, TraceError
from slipstream.engine import Engine

FAKE_MODEL = "toy"
FAKE_VOCAB = 16


@dataclass
class ReplayConfig:
    runner: str = "fake"
    model: str | None = None
    kv_blocks: int = 1024
    block_size: int = 16
    cache_blocks: int | None = None
    evict: str = "lru"
    timing: str = "auto"
    concurrency: int = 1
    speed: float = 1.0
    ignore_eos: bool = False
    max_seqs: int = 32
    prefill_tokens: int = 256
    salt: str = ""

    def check(self) -> None:
        if self.runner not in ("fake", "mlx"):
            raise ValueError(f"runner must be fake or mlx, got {self.runner!r}")
        if self.evict not in ("lru", "fifo", "none"):
            raise ValueError(f"evict must be lru, fifo or none, got {self.evict!r}")
        if self.timing not in ("auto", "arrival", "closed"):
            raise ValueError(f"timing must be auto, arrival or closed, got {self.timing!r}")
        for name in ("kv_blocks", "block_size", "concurrency", "max_seqs", "prefill_tokens"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.cache_blocks is not None and self.cache_blocks < 0:
            raise ValueError("cache_blocks must be >= 0")
        if not self.speed > 0:
            raise ValueError("speed must be > 0")


@dataclass
class ReplaySummary:
    rows: list[dict]
    summary: dict = field(default_factory=dict)


def _percentile(xs: list[float], q: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default)."""
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def _hardware() -> dict:
    hw = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    if platform.system() == "Darwin":
        for key, name in (("chip", "machdep.cpu.brand_string"), ("ram_bytes", "hw.memsize")):
            try:
                v = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True,
                                   timeout=5).stdout.strip()
                hw[key] = int(v) if key == "ram_bytes" else v
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
    return hw


def _build_fake(cfg: ReplayConfig, sched_cfg: SchedulerConfig) -> tuple[Engine, frozenset[int]]:
    sched = Scheduler(sched_cfg, salt=cfg.salt.encode(), fingerprint=FAKE_MODEL.encode())
    runner = FakeRunner(
        cfg.kv_blocks, cfg.block_size, ToyLM(FAKE_VOCAB),
        expected_tokens=lambda rid: sched.seqs[rid].tokens,
    )
    return Engine(sched, runner, clock="sim"), frozenset()


def _build_mlx(cfg: ReplayConfig, tokenizer: str, lm=None) -> tuple[Engine, frozenset[int]]:
    if not cfg.model:
        raise ValueError("--runner mlx needs --model")
    _, accepted = fetch.model_identity(cfg.model)
    if tokenizer not in accepted:
        want = ", ".join(sorted(accepted)) or "none (model is not in models.toml)"
        raise TraceError(
            f"trace tokenizer {tokenizer!r} does not match model {cfg.model!r} (accepts: {want})"
        )
    try:
        from slipstream.backend_mlx.loader import build_engine, load_model
    except ImportError as e:
        raise NotImplementedError("--runner mlx needs mlx (macOS on Apple silicon)") from e
    if lm is None:
        lm = load_model(cfg.model)
    elif lm.name != cfg.model:
        raise ValueError(f"preloaded model {lm.name!r} is not --model {cfg.model!r}")
    engine = build_engine(
        lm, cfg.kv_blocks, block_size=cfg.block_size, max_seqs=cfg.max_seqs,
        prefill_tokens=cfg.prefill_tokens, evict=cfg.evict, cache_blocks=cfg.cache_blocks,
        salt=cfg.salt,
    )  # fmt: skip
    return engine, lm.eos_ids


def run_replay(trace_path: str | Path, cfg: ReplayConfig, lm=None) -> ReplaySummary:
    """Replay one trace. `lm` is an optional `LoadedModel` for `runner="mlx"` (it must be
    `cfg.model`), so several replays can share one loaded model."""
    cfg.check()
    calls = tracemod.load_trace(trace_path)
    has_arrival = calls[0].arrival_s is not None
    timing = cfg.timing
    if timing == "auto":
        timing = "arrival" if has_arrival else "closed"
    if timing == "arrival" and not has_arrival:
        raise TraceError("timing arrival needs arrival_s on every line")
    sched_cfg = SchedulerConfig(
        num_blocks=cfg.kv_blocks,
        block_size=cfg.block_size,
        max_seqs=cfg.max_seqs,
        max_seq_len=cfg.kv_blocks * cfg.block_size,
        prefill_tokens_per_step=cfg.prefill_tokens,
        evict=cfg.evict,
        cache_blocks=cfg.cache_blocks,
    )
    if cfg.runner == "fake":
        engine, eos_ids = _build_fake(cfg, sched_cfg)
    else:
        engine, eos_ids = _build_mlx(cfg, calls[0].tokenizer, lm)
    simulated = cfg.runner == "fake"

    t_wall = time.perf_counter()
    release: dict[int, float] = {}

    def submit(i: int, released_at: float) -> None:
        c = calls[i]
        release[i] = released_at
        engine.submit(Request(
            i, c.prompt_token_ids, c.max_new_tokens, temperature=0.0, eos_ids=eos_ids,
            ignore_eos=cfg.ignore_eos, forced=c.output_token_ids,
        ))

    if timing == "arrival":
        _drive_arrival(engine, calls, cfg.speed, submit)
    else:
        _drive_closed(engine, calls, cfg.concurrency, submit)
    wall_s = time.perf_counter() - t_wall

    rows = [_row(i, c, engine, release[i], simulated) for i, c in enumerate(calls)]
    summary = _summary(cfg, timing, calls, rows, engine, wall_s, simulated)
    return ReplaySummary(rows, summary)


def _drive_arrival(engine: Engine, calls: list[TraceCall], speed: float, submit) -> None:
    order = sorted(range(len(calls)), key=lambda i: (calls[i].arrival_s, i))
    k = 0
    while k < len(order) or engine.has_work():
        while k < len(order):
            i = order[k]
            scheduled = calls[i].arrival_s / speed
            if scheduled > engine.now:
                break
            submit(i, scheduled)
            k += 1
        if not engine.has_work():
            engine.wait_until(calls[order[k]].arrival_s / speed)
            continue
        engine.step()


def _drive_closed(engine: Engine, calls: list[TraceCall], concurrency: int, submit) -> None:
    i = 0
    busy: set[str] = set()
    while i < len(calls) or busy:
        while i < len(calls) and len(busy) < concurrency:
            sid = calls[i].session_id
            if sid in busy:
                break
            busy.add(sid)
            submit(i, engine.now)
            i += 1
        for ev in engine.step():
            if ev.finish_reason is not None:
                busy.remove(calls[ev.req_id].session_id)


def _row(i: int, c: TraceCall, engine: Engine, rel: float, simulated: bool) -> dict:
    base = {
        "call_id": c.call_id,
        "session_id": c.session_id,
        "prompt_tokens": len(c.prompt_token_ids),
        "arrival_s": rel,
        "simulated": simulated,
    }
    if i in engine.errors:
        return base | {
            "cached_tokens": 0, "computed_tokens": len(c.prompt_token_ids), "output_tokens": 0,
            "queue_s": None, "ttft_s": None, "total_s": None, "finish_reason": "error",
            "preemptions": 0, "recomputed_tokens": 0, "error": engine.errors[i],
        }
    s = engine.seq(i)
    return base | {
        "cached_tokens": s.cached_tokens,
        "computed_tokens": s.computed_tokens,
        "output_tokens": len(s.generated),
        "queue_s": s.t_admit - rel,
        "ttft_s": s.t_first - rel,
        "total_s": s.t_finish - rel,
        "finish_reason": s.finish_reason,
        "preemptions": s.preemptions,
        "recomputed_tokens": s.recomputed_tokens,
        "error": None,
    }


def _summary(cfg, timing, calls, rows, engine: Engine, wall_s: float, simulated: bool) -> dict:
    ran = [r for r in rows if r["finish_reason"] != "error"]
    totals = {
        k: sum(r[k] for r in ran)
        for k in ("prompt_tokens", "cached_tokens", "computed_tokens", "output_tokens",
                  "recomputed_tokens", "preemptions")
    }
    ttfts = [r["ttft_s"] for r in rows if r["ttft_s"] is not None]
    return {
        "schema": SCHEMA,
        "config": dataclasses.asdict(cfg),
        "timing_resolved": timing,
        "model": FAKE_MODEL if cfg.runner == "fake" else cfg.model,
        "tokenizer": calls[0].tokenizer,
        "git_sha": _git_sha(),
        "hardware": _hardware(),
        "calls": len(rows),
        "errors": sum(r["finish_reason"] == "error" for r in rows),
        "totals": totals,
        "totals_exclude_errors": True,
        "hit_ratio": totals["cached_tokens"] / totals["prompt_tokens"] if ran else None,
        "evictions": engine.scheduler.index.evictions,
        "peak_live_blocks": engine.peak_live_blocks,
        "steps": engine.steps,
        "wall_s": wall_s,
        "engine_time_s": engine.now,
        "ttft_s": {f"p{q}": _percentile(ttfts, q) for q in (50, 90, 99)},
        "simulated": simulated,
        "provisional": True,
    }


def write_outputs(res: ReplaySummary, out: str | Path, summary: str | Path | None) -> None:
    for p in (out, summary):
        if p is not None:
            Path(p).parent.mkdir(parents=True, exist_ok=True)
    tracemod.write_report(out, res.rows)
    if summary is not None:
        Path(summary).write_text(json.dumps(res.summary, indent=2) + "\n")
