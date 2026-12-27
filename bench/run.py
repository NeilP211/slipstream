r"""Benchmark runner: every benchmark of docs/REPRODUCE.md as resumable points.

    uv run python bench/run.py --smoke --only tune,b1,b2,b3,b3i,b7,b7m --out results/provisional
    uv run python bench/run.py --status --out results/provisional
    uv run python bench/run.py --full --quiet --pass headline --resume --out results/quiet

A benchmark is a fixed list of points. A point is one unit of work that writes one JSON file,
`<out>/<size>/<bench>/<point>.json`, atomically and only when it finished, so `--resume` skips
every point whose file exists and a killed run loses at most the point it was in. Rate searches
also keep one file per measured rate under `<out>/<size>/<bench>/<point>/`, and a resumed
search reads them back instead of measuring again (bench/ratesearch.py measures a rate once).
Each of those files records its origin (quiet or not, git revision, engine configuration,
workload), and a resumed run refuses one whose origin differs from its own.
`--status` compares the files on disk with the plan of each size (`<out>/<size>/plan.json`,
written when a run starts) and prints `complete` when every planned point is there and every
file carries the environment block.

Benchmarks (sizes and engines per size in `SIZES`):
  tune  per engine: coarse rate grid of the default configuration with the tuning seed, then at
        most 8 configurations at the last rate that passed (at the lowest rate if none did);
        the winner has the lowest p99 TTFT among the valid runs whose mean time per output
        token meets the limit. Without one there is no winner, and the first configuration of
        the grid is used and labelled as not tuned
  b1    closed-loop throughput against batch size, uniform and mixed prompt lengths:
        slipstream (kernel and gather) and mlx-lm in process, llama-server over HTTP
  b2    time to first token against prompt length, idle and under 8 decoding sequences
        (slipstream sweeps prefill_tokens_per_step), and batch TTFT on ragged prefill shapes,
        slipstream and mlx-lm in process
  b3    open-loop BurstGPT load over HTTP: rate search per engine configuration, confirmation
        of the bracket rates in ABBA order, and a verdict with sustained-rate intervals and
        ratio intervals
  b3i   the same schedule in process (slipstream `Engine.submit`, mlx-lm
        `BatchGenerator.insert`): rate search per engine, then the memory runs (needed, held
        and footprint delta; slipstream's pool right-sized from a generous run), then a verdict
  b4    prefix cache on the Mooncake conversation and toolagent traces (lengths / 16): TTFT,
        computed tokens and hit ratio with the cache on and off (arrival timing), then hit ratio
        against `cache_blocks` for lru and fifo (closed timing, one call at a time)
  b5    speculation: tokens per second against concurrency for each K, greedy and sampled,
        against the same engine without a draft, with acceptance rate and tokens per iteration
  b6    ablations, one switch per point, the tuned engine as the first arm: closed-batch
        output tokens per second and open-loop p99 TTFT per arm
  b7    attention micro-benchmark (bench/micro/paged_attn.py) per dtype
  b7m   decode step of the B7 shapes inside the real model: slipstream kernel and gather, and
        mlx-lm in process (the padded dense arm)

Engines that load a model run in a child process (`--point`), so one model is in memory at a
time and each process's peak is recorded (largest of ru_maxrss, MLX peak and, where sampled,
the physical footprint; servers: footprint and resident size of the server process).

Every point JSON records `provisional`, the environment block (bench/env.py: git sha, versions,
macOS, chip, RAM, then load average, swap, thermal and power before and after), the model and
its revision, weight dtype, pool dtype, engine configuration and seed. `--quiet` waits before
each point until the 1-minute load average is at most QUIET_MAX_LOAD (2.2, amended from 1.0 on
2026-12-22, see docs/REPRODUCE.md) and no thermal limit is reported,
and only then writes `"provisional": false`.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "bench" / "baselines", ROOT / "bench" / "load", ROOT / "bench"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import env as benv  # noqa: E402
import ratesearch as rs  # noqa: E402

BENCHES = ("tune", "b1", "b2", "b3", "b3i", "b4", "b5", "b6", "b7", "b7m")
PASSES = {"headline": ("tune", "b1", "b3", "b3i", "b7", "b7m"),
          "secondary": ("b2", "b4", "b5", "b6")}  # fmt: skip
B6_SWITCHES = ("attn_mode", "pool_dtype", "paged", "chunked_prefill", "prefix_cache",
               "speculation", "block_size", "weights")  # fmt: skip
NO_CHUNK = 1 << 20  # chunked prefill off: every prompt fits one step's token budget
HIDDEN = ("fake",)  # test-only benchmark, run only when named in --only
SERVERS = ("slipstream", "mlx_lm.server", "llama-server")
MEMORY_LIMIT_BYTES = 3 * 2**30
TUNING_SEED, REPORTING_SEED = 1, 2
# Amended 2026-12-22 from 1.0, after a failed gate check on the idle machine and before any quiet
# point was measured: 1.5 x the median of the idle samples in results/idle_load_2026-12-22.txt.
QUIET_MAX_LOAD = 2.2
VENV_BIN = ROOT / ".venv" / "bin"
PORT = 8110
LOG_DIR = ROOT / ".scratch" / "bench-logs"  # output of the servers
MLX_CACHE_MB = 512  # MLX buffer cache limit for both MLX servers (slipstream's default)
REQUIRED_KEYS = ("provisional", "environment", "model", "weight_dtype", "pool_dtype",
                 "engine_config", "seed")  # fmt: skip
DEFAULTS = {
    "slipstream": {"prefill_tokens": 256, "max_prefill_segments": 4, "attn_mode": "kernel"},
    "mlx_lm.server": {"prompt_concurrency": 8, "decode_concurrency": 32,
                      "prefill_step_size": 2048},
    "llama-server": {"np": 8},
}  # fmt: skip


def _grid_slipstream() -> list[dict]:
    return [{"prefill_tokens": p, "max_prefill_segments": m, "attn_mode": "kernel"}
            for p in (64, 256, 1024) for m in (1, 4)]  # fmt: skip


def _grid_mlx() -> list[dict]:
    return [{"prompt_concurrency": p, "decode_concurrency": d, "prefill_step_size": 2048}
            for p in (1, 2, 8) for d in (8, 32)]  # fmt: skip


SIZES: dict[str, dict] = {
    "smoke": {
        "model": "qwen3-0.6b",
        "reps": 1,
        "memory_limit": MEMORY_LIMIT_BYTES,  # wave budget, rule 8
        "b1": {"batches": [1, 4], "prompt": 128, "new": 16, "long": 512,
               "engines": ["slipstream-kernel", "slipstream-gather", "mlx_lm", "llama-server"]},
        "b2": {"lens": [64, 256], "prefill_sweep": [64, 256], "load_seqs": 8, "load_prompt": 64,
               "ragged": {"1x512+7x128": [512] + [128] * 7}, "engines": ["slipstream", "mlx_lm"]},
        "b7": {"dtypes": ["float16", "bfloat16"], "shapes": ["B1 T1024", "B8 1x4096+7x256"],
               "steps": 10, "warmup": 2, "sweep": False},
        "b7m": {"shapes": {"B1 T512": [512], "B8 T256": [256] * 8,
                           "B8 1x512+7x128": [512] + [128] * 7},
                "new": 24, "engines": ["slipstream-kernel", "slipstream-gather", "mlx_lm"]},
        "load": {"prompt_clip": 128, "output_clip": 48, "requests": 10, "warm": 2,
                 "search": rs.SearchConfig(start=1.0, factor=2.0, bisect_steps=1, max_rate=4.0),
                 "confirm_levels": [rs.HEADLINE_LEVEL_S], "confirm_requests": 10,
                 "tune_requests": 10, "timeout": 120.0, "kv_blocks": 384,
                 "llama_ctx": 8192, "mlx_prompt_cache_size": 0,
                 "memory_rate": 1.0, "generous_blocks": 512},
        "tune": {"slipstream": [DEFAULTS["slipstream"],
                                {"prefill_tokens": 1024, "max_prefill_segments": 1,
                                 "attn_mode": "kernel"}],
                 "mlx_lm.server": [DEFAULTS["mlx_lm.server"],
                                   {"prompt_concurrency": 1, "decode_concurrency": 8,
                                    "prefill_step_size": 2048}],
                 "mlx_lm.server_stage2": [],
                 "llama-server": [{"np": 4}, DEFAULTS["llama-server"]]},
        "b3": ["slipstream-tuned", "mlx_lm.server-tuned", "llama-server-tuned"],
        "b3i": ["slipstream", "mlx_lm"],
        # smol360 (41 KB of KV per token) keeps the long Mooncake prompts under 3 GB
        "b4": {"model": "smol360", "traces": ["conversation", "toolagent"], "calls": 20,
               "scale": 16, "kv_blocks": 1024, "speed": 1.0, "warm_calls": 2,
               "policies": ["lru", "fifo"], "cache_blocks": [64, 256]},
        # pair P1 only: P2 and P3 need more than 3 GB
        "b5": {"pairs": {"P1": ["smol135", "smol360"]}, "batches": [1, 4], "ks": [2, 4],
               "temps": [0.0, 0.8], "prompt": 128, "new": 32},
        "b6": {"reps": 1, "batch": [512] + [128] * 7, "new": 16, "requests": 10, "warm": 2,
               "rate": 2.0, "b1_prompt": 512, "b1_new": 32, "spec_pair": ["smol135", "smol360"],
               "spec_k": 4, "spec_kv_blocks": 384, "block_sizes": [8, 16, 32, 64]},
    },
    "full": {
        "model": "qwen3-0.6b",
        "reps": 3,
        "memory_limit": 10 * 10**9,  # quiet-pass budget for a 16 GB machine
        "b1": {"batches": [1, 2, 4, 8, 16, 32], "prompt": 256, "new": 128, "long": 2048,
               "engines": ["slipstream-kernel", "slipstream-gather", "mlx_lm", "llama-server"]},
        "b2": {"lens": [64, 256, 1024, 2048], "prefill_sweep": [64, 256, 1024], "load_seqs": 8,
               "load_prompt": 128,
               "ragged": {"1x1024+7x128": [1024] + [128] * 7,
                          "1x2048+7x128": [2048] + [128] * 7},
               "engines": ["slipstream", "mlx_lm"]},
        "b7": {"dtypes": ["float16", "bfloat16"], "shapes": None, "steps": 200, "warmup": 20,
               "sweep": True},
        "b7m": {"shapes": {"B1 T1024": [1024], "B1 T4096": [4096], "B8 T1024": [1024] * 8,
                           "B8 T2048": [2048] * 8, "B32 T512": [512] * 32,
                           "B8 1x4096+7x256": [4096] + [256] * 7,
                           "B32 2x2048+30x128": [2048] * 2 + [128] * 30},
                "new": 64, "engines": ["slipstream-kernel", "slipstream-gather", "mlx_lm"]},
        "load": {"prompt_clip": 2048, "output_clip": 256, "requests": 300, "warm": 20,
                 "search": rs.SearchConfig(), "confirm_levels": [rs.HEADLINE_LEVEL_S],
                 "confirm_requests": 500, "tune_requests": 200, "timeout": 600.0,
                 "kv_blocks": 2048, "llama_ctx": 32768, "mlx_prompt_cache_size": None,
                 "memory_rate": None, "generous_blocks": 4096},
        "tune": {"slipstream": _grid_slipstream(), "mlx_lm.server": _grid_mlx(),
                 "mlx_lm.server_stage2": [512, 2048],
                 "llama-server": [{"np": n} for n in (4, 8, 16, 32)]},
        "b3": ["slipstream-default", "slipstream-tuned", "slipstream-gather-tuned",
               "mlx_lm.server-default", "mlx_lm.server-tuned",
               "llama-server-default", "llama-server-tuned"],
        "b3i": ["slipstream", "mlx_lm"],
        "b4": {"model": "qwen3-0.6b", "traces": ["conversation", "toolagent"], "calls": 200,
               "scale": 16, "kv_blocks": 2048, "speed": 1.0, "warm_calls": 4,
               "policies": ["lru", "fifo"], "cache_blocks": [128, 512, 1024, None]},
        "b5": {"pairs": {"P2": ["smol135", "smol1.7b"], "P3": ["qwen3-0.6b", "qwen3-1.7b"]},
               "batches": [1, 2, 4, 8, 16], "ks": [2, 4, 7], "temps": [0.0, 0.8],
               "prompt": 256, "new": 128},
        "b6": {"reps": 2, "batch": [2048] + [128] * 7, "new": 128, "requests": 200, "warm": 20,
               "rate": None, "b1_prompt": 1024, "b1_new": 128,
               # both arms of the speculation switch: two mirrored 1024-block pools plus
               # qwen3-1.7b and qwen3-0.6b weights stay under the 10 GB quiet-pass budget
               "spec_pair": ["qwen3-0.6b", "qwen3-1.7b"], "spec_k": 4, "spec_kv_blocks": 1024,
               "block_sizes": [8, 16, 32, 64]},
    },
}  # fmt: skip


# plan
@dataclass(frozen=True)
class Point:
    bench: str
    pid: str
    params: dict = field(default_factory=dict, hash=False, compare=False)
    child: bool = True  # run in a child process (it loads a model or starts a server)

    @property
    def name(self) -> str:
        return f"{self.bench}/{self.pid}"


def plan(bench: str, size: str) -> list[Point]:
    S = SIZES[size]
    reps = S["reps"]
    if bench == "fake":
        n = int(os.environ.get("SLIPSTREAM_FAKE_POINTS", "5"))
        return [Point("fake", f"p{k}", {"k": k}, child=False) for k in range(n)]
    if bench == "tune":
        return [Point("tune", e, {"engine": e}) for e in SERVERS]
    if bench == "b1":
        out = []
        for rep, e in rs.abba(S["b1"]["engines"], reps):
            for v in ("uniform", "mixed"):
                out.append(Point("b1", f"{e}-{v}-rep{rep}", {"engine": e, "variant": v,
                                                             "rep": rep}))
        return out
    if bench == "b2":
        return [Point("b2", f"{e}-rep{rep}", {"engine": e, "rep": rep})
                for rep, e in rs.abba(S["b2"]["engines"], reps)]  # fmt: skip
    if bench == "b3":
        cfgs = S["b3"]
        out = [Point("b3", f"search-{c}", {"cfg": c}) for c in cfgs]
        out += [Point("b3", f"confirm-{c}-rep{rep}", {"cfg": c, "rep": rep})
                for rep, c in rs.abba(cfgs, reps)]  # fmt: skip
        return out + [Point("b3", "verdict", {}, child=False)]
    if bench == "b3i":
        es = S["b3i"]
        out = [Point("b3i", f"search-{e}", {"engine": e}) for e in es]
        out += [Point("b3i", f"memory-{e}", {"engine": e}) for e in es]
        return out + [Point("b3i", "verdict", {}, child=False)]
    if bench == "b4":
        return [Point("b4", t, {"trace": t}) for t in S["b4"]["traces"]]
    if bench == "b5":
        return [Point("b5", f"{pair}-rep{rep}", {"pair": pair, "rep": rep})
                for rep, pair in rs.abba(list(S["b5"]["pairs"]), reps)]  # fmt: skip
    if bench == "b6":
        return [Point("b6", sw, {"switch": sw}) for sw in B6_SWITCHES]
    if bench == "b7":
        return [Point("b7", dt, {"dtype": dt}, child=False) for dt in S["b7"]["dtypes"]]
    if bench == "b7m":
        return [Point("b7m", f"{e}-rep{rep}", {"engine": e, "rep": rep})
                for rep, e in rs.abba(S["b7m"]["engines"], reps)]  # fmt: skip
    raise ValueError(f"unknown benchmark {bench!r}")


# store
class Store:
    def __init__(self, out: Path, size: str):
        self.out, self.size = Path(out), size
        self.root = self.out / size
        self.quiet: dict | None = None  # what the quiet gate of the current point returned

    def path(self, p: Point) -> Path:
        return self.root / p.bench / f"{p.pid}.json"

    def subdir(self, p: Point) -> Path:
        return self.root / p.bench / p.pid

    def done(self, p: Point) -> bool:
        return self.read(p) is not None

    def read(self, p: Point) -> dict | None:
        f = self.path(p)
        if not f.is_file():
            return None
        try:
            doc = json.loads(f.read_text())
        except json.JSONDecodeError:
            return None
        return doc if doc.get("complete") else None

    def read_id(self, bench: str, pid: str) -> dict | None:
        return self.read(Point(bench, pid))

    @staticmethod
    def write_json(path: Path, doc: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(doc, indent=1) + "\n")
        os.replace(tmp, path)

    def write(self, p: Point, doc: dict) -> None:
        self.write_json(self.path(p), doc)

    def plan_file(self) -> Path:
        return self.root / "plan.json"

    def record_plan(self, benches: list[str]) -> None:
        f = self.plan_file()
        cur = json.loads(f.read_text()) if f.is_file() else {"size": self.size, "benches": {}}
        for b in benches:
            cur["benches"][b] = [p.pid for p in plan(b, self.size)]
        self.write_json(f, cur)


class StaleMeasurement(RuntimeError):
    pass


def origin(store: Store, **what) -> dict:
    """What has to be equal for a measurement to be reused: whether the point passed the quiet
    gate, the size, the code revision, and `what` (engine configuration and workload)."""
    st = benv.static_info()
    return {"quiet": store.quiet is not None, "size": store.size, "git_sha": st["git_sha"],
            "git_dirty": st["git_dirty"], **what}  # fmt: skip


def workload_id(reqs: list[dict], seed: int, warm: int, L: dict) -> dict:
    sent = [[r["prompt"], r["max_tokens"]] for r in reqs]
    return {"seed": seed, "requests": len(reqs), "warm": warm, "timeout": L["timeout"],
            "prompts_sha256": prompts_sha256(sent)}  # fmt: skip


def prompts_sha256(prompts: list) -> str:
    return hashlib.sha256(json.dumps(prompts).encode()).hexdigest()


def cached_doc(f: Path, origin: dict, measure, gate: dict | None = None) -> dict:
    """The measurement stored in `f` if there is one from the same origin, else `measure()`,
    stored with its origin and gate reading. One from another origin is an error: reusing it
    would mix conditions, and overwriting it would lose a measurement."""
    want = json.loads(json.dumps(origin))
    if f.is_file():
        doc = json.loads(f.read_text())
        have = doc.get("origin") or {}
        diff = [f"{k} {have.get(k)!r}, now {v!r}" for k, v in want.items() if have.get(k) != v]
        if diff or "origin" not in doc:
            raise StaleMeasurement(f"{f} was measured under other conditions "
                                   f"({'; '.join(diff) or 'no origin recorded'}); write to a new "
                                   f"--out folder, or run without --resume")  # fmt: skip
        return doc
    load = os.getloadavg()[0]
    Store.write_json(f, {**measure(), "origin": want, "quiet_gate": gate,
                         "load_at_start": round(load, 2)})  # fmt: skip
    return json.loads(f.read_text())


def cached_measure(d: Path, measure, origin: dict, gate: dict | None = None):
    """Wrap `measure(rate) -> doc` so a rate whose file exists in `d` is read back, not measured.
    The doc must hold `verdict`; the wrapped function returns that verdict."""

    def m(rate: float) -> dict:
        f = rate_file(d, rate)
        return cached_doc(f, {**origin, "rate": rate}, lambda: measure(rate), gate)["verdict"]

    return m


def rate_file(d: Path, rate: float, tag: str = "") -> Path:
    return d / f"rate-{rs.rate_key(rate):g}{tag}.json"


# environment and point documents
def quiet_gate(max_load: float = QUIET_MAX_LOAD, poll_s: float = 30.0, loadavg=os.getloadavg,
               therm=None, sleep=time.sleep, log=print) -> dict:  # fmt: skip
    """Wait until the 1-minute load average is at most `max_load` and no thermal limit is
    reported; return what was waited for."""
    therm = therm or (lambda: (benv.snapshot().get("therm") or {}).get("throttled"))
    waited, polls = 0.0, 0
    while True:
        load = loadavg()[0]
        hot = bool(therm())
        if load <= max_load and not hot:
            return {"load_at_start": load, "max_load": max_load, "waited_s": waited,
                    "polls": polls}  # fmt: skip
        log(f"quiet: load {load:.2f} (limit {max_load}), thermal limit {hot}; waiting {poll_s} s")
        sleep(poll_s)
        waited += poll_s
        polls += 1


def model_meta(name: str | None) -> dict | None:
    if name is None:
        return None
    from slipstream import fetch

    art = next((a for a in fetch.load_manifest(fetch.default_manifest()) if a.name == name), None)
    return {"name": name, "repo": art.repo if art else None,
            "revision": art.revision if art else None}  # fmt: skip


def process_peak() -> dict:
    """This process: ru_maxrss (bytes on macOS) and the MLX peak if MLX is loaded."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mlx_peak = None
    if "mlx.core" in sys.modules:
        mlx_peak = int(sys.modules["mlx.core"].get_peak_memory())
    return {"max_rss_bytes": rss, "mlx_peak_bytes": mlx_peak}


def memory_block(*peaks: int | None) -> dict:
    vals = [int(v) for v in peaks if v]
    return {"max_process_bytes": max(vals) if vals else None}


def finish_memory(mem_: dict | None, self_peak: int | None, limit: int) -> dict:
    """Fold the point process's own sampled footprint into the point's memory block and
    judge it against the size's limit."""
    out = dict(mem_ or {})
    vals = [v for v in (out.get("max_process_bytes"), self_peak) if v]
    out["max_process_bytes"] = max(vals) if vals else None
    out["point_process_footprint_peak_bytes"] = self_peak
    out["limit_bytes"] = limit
    out["under_limit"] = out["max_process_bytes"] is None or out["max_process_bytes"] < limit
    return out


def point_doc(p: Point, size: str, quiet: dict | None, env_start: dict, result: dict,
              meta: dict, self_peak: int | None = None) -> dict:  # fmt: skip
    env_end = benv.snapshot()
    memory = finish_memory(meta.get("memory"), self_peak, SIZES[size]["memory_limit"])
    return {
        "schema": "slipstream.bench.point/v1",
        "bench": p.bench, "point": p.pid, "size": size, "params": p.params,
        "provisional": quiet is None or bool(meta.get("provisional_inputs")),
        "quiet_gate": quiet,
        "date": date.today().isoformat(),
        "command": f"uv run python bench/{Path(sys.argv[0]).name} "
                   + " ".join(sys.argv[1:]).replace(str(ROOT), "."),
        "environment": {"static": benv.static_info(), "start": env_start, "end": env_end,
                        "swap_growth_mb": benv.swap_growth_mb(env_start, env_end)},
        "model": meta.get("model"), "weight_dtype": meta.get("weight_dtype"),
        "pool_dtype": meta.get("pool_dtype"), "engine_config": meta.get("engine_config"),
        "seed": meta.get("seed"), "memory": memory,
        "result": result, "complete": True,
    }  # fmt: skip


# workloads
def load_requests(model: str, n: int, seed: int, L: dict) -> tuple[list[dict], dict]:
    """n BurstGPT requests for `seed`, lengths clipped further to the size's caps."""
    import workloads

    rows, stats = workloads.read_burstgpt(workloads.trace_path("burstgpt", "BurstGPT_1.csv"))
    tok, tok_id = workloads.load_tokenizer(model)
    lengths = [workloads.Sampled(s.row, min(s.prompt, L["prompt_clip"]),
                                 min(s.output, L["output_clip"]))
               for s in workloads.sample_lengths(rows, n, seed)]  # fmt: skip
    reqs = workloads.text_requests(lengths, workloads.wikitext_ids(tok), tok, seed)
    meta = {"workload": "burstgpt", "seed": seed, "tokenizer": tok_id, "burstgpt": stats,
            "prompt_clip": L["prompt_clip"], "output_clip": L["output_clip"]}  # fmt: skip
    return reqs, meta


def compact(r: dict) -> dict:
    keys = ("i", "ok", "error", "scheduled_s", "send_lag_s", "prompt_tokens",
            "expected_prompt_tokens", "output_tokens", "max_tokens", "finish_reason", "ttft_s",
            "e2e_s", "tpot_s")
    return {k: r.get(k) for k in keys}  # fmt: skip


def rate_doc(rate: float, seed: int, recs: list[dict], warm: int, levels, extra: dict) -> dict:
    """One measured rate: verdict and summary over the timed requests (warm-ups dropped)."""
    import client

    timed = recs[warm:]
    return {
        "rate": rate, "seed": seed, "warmup_requests": warm, "requests": len(timed),
        "verdict": rs.slo_verdict(timed, levels), "summary": client.summarize(timed),
        **rs.validity(timed),
        "records": [compact(r) for r in timed], **extra,
    }  # fmt: skip


# servers
def server_cmd(engine: str, cfg: dict, model: str, port: int, L: dict) -> list[str]:
    base = ROOT / "bench" / "baselines"
    if engine == "slipstream":
        return [str(VENV_BIN / "slipstream"), "serve", "--model", model, "--port", str(port),
                "--kv-blocks", str(L["kv_blocks"]), "--prefill-tokens",
                str(cfg["prefill_tokens"]), "--max-prefill-segments",
                str(cfg["max_prefill_segments"]), "--attn-mode", cfg["attn_mode"]]  # fmt: skip
    if engine == "mlx_lm.server":
        cmd = ["bash", str(base / "mlx_lm_server.sh"), model, str(port),
               "--prompt-concurrency", str(cfg["prompt_concurrency"]),
               "--decode-concurrency", str(cfg["decode_concurrency"]),
               "--prefill-step-size", str(cfg["prefill_step_size"])]  # fmt: skip
        if L["mlx_prompt_cache_size"] is not None:
            # smoke, where the prompt cache held 5 to 6 GB after 10 requests, past the 3 GB
            # wave budget, and --prompt-cache-bytes did not bound it; and docs/FOLLOWUP.md
            cmd += ["--prompt-cache-size", str(L["mlx_prompt_cache_size"])]
        return cmd
    if engine == "llama-server":
        return ["bash", str(base / "llama_server.sh"), model, str(port), "-np", str(cfg["np"]),
                "-c", str(L["llama_ctx"]), "-kvu"]  # fmt: skip
    raise ValueError(engine)


@dataclass
class Server:
    engine: str
    base_url: str
    model_field: str
    extra: dict
    fp: object
    rss: object
    launch: dict

    def memory(self) -> dict:
        fp = self.fp.summary(base="loaded")
        rss_peak = max((b for _, b in self.rss.samples), default=None)
        return {"footprint": {k: v for k, v in fp.items() if k != "samples"},
                "rss_peak_bytes": rss_peak, **memory_block(fp.get("peak_bytes"), rss_peak)}


@contextmanager
def serve(engine: str, cfg: dict, model: str, L: dict, logname: str):
    import mem
    import sanity

    port = PORT
    if not sanity._port_free(port):
        raise RuntimeError(f"port {port} is in use")
    eng_cfg = sanity.engines_config(model, _model_dir(model), {e: port for e in SERVERS})[engine]
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmd = server_cmd(engine, cfg, model, port, L)
    with open(LOG_DIR / f"{logname}.log", "w") as log:
        env = dict(os.environ)
        if engine == "mlx_lm.server":
            env["MLX_CACHE_MB"] = str(MLX_CACHE_MB)
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
        fp = mem.Sampler(proc.pid).start()
        rss = mem.Sampler(proc.pid, read=mem.resident_size).start()
        launch = {"cmd": [c.replace(str(ROOT), ".") for c in cmd],
                  "request_extra": eng_cfg["extra"],
                  "mlx_cache_mb": MLX_CACHE_MB if engine != "llama-server" else None,
                  "gguf": gguf_meta(model) if engine == "llama-server" else None}
        srv = Server(engine, f"http://127.0.0.1:{port}", eng_cfg["model_field"],
                     eng_cfg["extra"], fp, rss, launch)  # fmt: skip
        try:
            sanity._wait_health(srv.base_url, proc, 300)
            body = {"model": srv.model_field, "prompt": "Hello", "max_tokens": 1,
                    "temperature": 0.0, "stream": True, **srv.extra}  # fmt: skip
            req = {"prompt": "Hello", "max_tokens": 1}
            asyncio.run(sanity.closed_loop(srv.base_url, [body], [req], 1))
            fp.mark("loaded")
            yield srv
        finally:
            fp.stop()
            rss.stop()
            sanity._stop(proc)


def gguf_meta(model: str) -> dict | None:
    """Type, size and sha256 of the converted weights, as convert_gguf.sh recorded them."""
    from slipstream import fetch

    f = fetch.cache_root() / "gguf" / f"{model}-f16.gguf.json"
    doc = json.loads(f.read_text()) if f.is_file() else None
    return doc and {k: doc.get(k) for k in ("outtype", "bytes", "sha256")}


def _model_dir(model: str) -> Path:
    from slipstream import fetch

    return fetch.cache_root() / "models" / model


def http_rate(srv: Server, reqs: list[dict], rate: float, seed: int, warm: int, levels,
              timeout: float) -> dict:  # fmt: skip
    import client

    schedule = client.poisson_schedule(len(reqs), rate, seed)
    recs, _ = asyncio.run(client.run_open_loop(
        srv.base_url, reqs, schedule, srv.model_field, timeout=timeout, ignore_eos=False,
        extra=srv.extra))  # fmt: skip
    return rate_doc(rate, seed, recs, warm, levels, {"engine": srv.engine})


def split_cfg(name: str) -> tuple[str, str]:
    """'mlx_lm.server-tuned' -> ('mlx_lm.server', 'tuned'); 'slipstream-gather-tuned' ->
    ('slipstream', 'gather-tuned')."""
    for e in SERVERS:
        if name.startswith(e + "-"):
            return e, name[len(e) + 1 :]
    raise ValueError(name)


def resolve_cfg(store: Store, name: str) -> tuple[str, dict]:
    engine, kind = split_cfg(name)
    if kind == "default":
        return engine, dict(DEFAULTS[engine])
    tuned = store.read_id("tune", engine)
    if tuned is None:
        raise RuntimeError(f"{name} needs tune/{engine}: run --only tune first")
    cfg, _ = rs.tuned_config(tuned["result"])
    if kind == "gather-tuned":
        cfg["attn_mode"] = "gather"
    return engine, cfg


# point functions (child side unless noted)
def pt_fake(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    log = os.environ.get("SLIPSTREAM_FAKE_LOG")
    if log:
        with open(log, "a") as f:
            f.write(p.pid + "\n")
    if os.environ.get("SLIPSTREAM_FAKE_KILL_AT") == p.pid:
        os.kill(os.getpid(), signal.SIGKILL)
    return {"value": p.params["k"]}, {}


def pt_tune(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    engine, L, model = p.params["engine"], S["load"], S["model"]
    level = rs.HEADLINE_LEVEL_S
    reqs, wmeta = load_requests(model, L["tune_requests"] + L["warm"], TUNING_SEED, L)
    d = store.subdir(p)
    coarse_cfg = rs.SearchConfig(start=L["search"].start, factor=L["search"].factor,
                                 bisect_steps=0, max_rate=L["search"].max_rate,
                                 levels=(level,))  # fmt: skip
    default = DEFAULTS[engine]
    work = workload_id(reqs, TUNING_SEED, L["warm"], L)
    mems = []
    with serve(engine, default, model, L, f"tune-{engine}-coarse") as srv:
        m = cached_measure(d / "coarse",
                           lambda r: http_rate(srv, reqs, r, TUNING_SEED, L["warm"], (level,),
                                               L["timeout"]),
                           origin(store, engine=engine, config=default, workload=work),
                           store.quiet)  # fmt: skip
        coarse = rs.search(m, coarse_cfg)
        mems.append(srv.memory())
    r_tune = rs.coarse_pass(coarse, level)
    rate = r_tune if r_tune is not None else coarse_cfg.start
    grid = list(S["tune"][engine])
    results = []

    def run_cfg(k: int, cfg: dict) -> dict:
        def measure() -> dict:
            with serve(engine, cfg, model, L, f"tune-{engine}-cfg{k}") as srv:
                doc = http_rate(srv, reqs, rate, TUNING_SEED, L["warm"], (level,), L["timeout"])
                return {**doc, "config": cfg, "memory": srv.memory(), "launch": srv.launch}

        return cached_doc(d / f"cfg{k}.json",
                          origin(store, engine=engine, config=cfg, workload=work, rate=rate),
                          measure, store.quiet)  # fmt: skip

    for k, cfg in enumerate(grid):
        results.append(run_cfg(k, cfg))
    if engine == "mlx_lm.server" and S["tune"]["mlx_lm.server_stage2"]:
        best = (pick_winner(results) or results[0])["config"]
        for step in S["tune"]["mlx_lm.server_stage2"]:
            cfg = {**best, "prefill_step_size": step}
            if cfg not in [r["config"] for r in results]:
                results.append(run_cfg(len(results), cfg))
    winner = pick_winner(results)
    mems += [r["memory"] for r in results]
    top = max((m["max_process_bytes"] or 0) for m in mems)
    result = {
        "engine": engine, "level_s": level, "tuning_seed": TUNING_SEED,
        "coarse": coarse, "coarse_r_pass": r_tune, "rate": rate,
        "rate_note": None if r_tune is not None else
        "the default configuration failed at the first grid rate; tuned at that rate",
        "configs": [{"config": r["config"], "p99_ttft_s": r["verdict"]["p99_ttft_s"],
                     "mean_tpot_s": r["verdict"]["mean_tpot_s"], "valid": r["valid"],
                     "memory": r["memory"]} for r in results],
        "winner": winner,
        "winner_note": None if winner else "no valid run met the limits, so nothing was tuned; "
        "runs that ask for the tuned configuration get the first of the grid",
        "workload": wmeta,
    }  # fmt: skip
    return result, {"model": model_meta(model), "engine_config": {"grid": grid},
                    "seed": TUNING_SEED, "memory": memory_block(top),
                    "weight_dtype": _wdtype(engine),
                    "pool_dtype": None}  # fmt: skip


def pick_winner(results: list[dict]) -> dict | None:
    """Lowest p99 TTFT among the valid runs whose mean time per output token meets the limit, or
    None if there is no such run. Ties keep grid order."""
    fit = [r for r in results if r["valid"] and r["verdict"]["p99_ttft_s"] is not None
           and (r["verdict"]["mean_tpot_s"] or math.inf) <= rs.TPOT_LIMIT_S]  # fmt: skip
    if not fit:
        return None
    best = min(fit, key=lambda r: r["verdict"]["p99_ttft_s"])
    return {"config": best["config"], "p99_ttft_s": best["verdict"]["p99_ttft_s"],
            "mean_tpot_s": best["verdict"]["mean_tpot_s"]}  # fmt: skip


def pt_b3_search(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    L, model = S["load"], S["model"]
    engine, cfg = resolve_cfg(store, p.params["cfg"])
    reqs, wmeta = load_requests(model, L["requests"] + L["warm"], REPORTING_SEED, L)
    d = store.subdir(p)
    with serve(engine, cfg, model, L, f"b3-{p.pid}") as srv:
        m = cached_measure(d, lambda r: http_rate(srv, reqs, r, REPORTING_SEED, L["warm"],
                                                  L["search"].levels, L["timeout"]),
                           origin(store, engine=engine, config=cfg,
                                  workload=workload_id(reqs, REPORTING_SEED, L["warm"], L)),
                           store.quiet)  # fmt: skip
        res = rs.search(m, L["search"])
        mem_ = srv.memory()
    res.update(workload=wmeta, launch=srv.launch)
    return res, {"model": model_meta(model), "engine_config": {"engine": engine, **cfg},
                 "seed": REPORTING_SEED, "memory": mem_, "weight_dtype": _wdtype(engine),
                 "pool_dtype": _pdtype(engine)}  # fmt: skip


def _wdtype(engine: str) -> str:
    return "f16 (GGUF converted from the bf16 snapshot)" if engine == "llama-server" else "bfloat16"


def _pdtype(engine: str) -> str:
    if engine.startswith("slipstream"):
        return "bfloat16"
    if engine.startswith("llama"):
        return "f16 (llama.cpp default KV type)"
    return "bfloat16 (contiguous cache, left padded)"


def bracket_rates(search_doc: dict, levels) -> list[float]:
    out = []
    for lvl in levels:
        b = search_doc["result"]["brackets"][str(lvl)]
        out += [r for r in (b["r_pass"], b["r_fail"]) if r is not None]
    return sorted(set(out))


def pt_b3_confirm(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    L, model = S["load"], S["model"]
    name, rep = p.params["cfg"], p.params["rep"]
    engine, cfg = resolve_cfg(store, name)
    search = store.read_id("b3", f"search-{name}")
    if search is None:
        raise RuntimeError(f"b3/confirm needs b3/search-{name}")
    seed = REPORTING_SEED + 4 * rep  # same pool of BurstGPT rows as the search, new draw
    reqs, wmeta = load_requests(model, L["confirm_requests"] + L["warm"], seed, L)
    rates = bracket_rates(search, L["confirm_levels"])
    runs = {}
    d = store.subdir(p)
    with serve(engine, cfg, model, L, f"b3-{p.pid}") as srv:
        m = cached_measure(d, lambda r: http_rate(srv, reqs, r, seed, L["warm"],
                                                  L["search"].levels, L["timeout"]),
                           origin(store, engine=engine, config=cfg,
                                  workload=workload_id(reqs, seed, L["warm"], L)),
                           store.quiet)  # fmt: skip
        for r in rates:
            runs[str(r)] = m(r)
        mem_ = srv.memory()
    return {"cfg": name, "rep": rep, "rates": rates, "verdicts": runs, "workload": wmeta,
            "launch": srv.launch}, {
        "model": model_meta(model), "engine_config": {"engine": engine, **cfg}, "seed": seed,
        "memory": mem_, "weight_dtype": _wdtype(engine), "pool_dtype": _pdtype(engine)}


def rate_docs(d: Path) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted(d.glob("rate-*.json"))]


def judged(b: dict, invalid: dict[float, str]) -> dict:
    """A bracket with its state; `confirmed` is None for a level that is never run again."""
    state, why = rs.bracket_state(b, invalid)
    return {**b, "state": state, "why": why,
            "confirmed": None if state == "search" else state == "confirmed"}  # fmt: skip


def confirmed_intervals(store: Store, bench: str, name: str, S: dict) -> dict:
    """The brackets of one configuration with the pooled confirmation runs and their state."""
    search = store.read_id(bench, f"search-{name}")
    runs = [f"search-{name}", *(f"confirm-{name}-rep{rep}" for rep in range(S["reps"]))]
    invalid = rs.worst_invalid(d for r in runs for d in rate_docs(store.subdir(Point(bench, r))))
    out = {}
    for lvl in S["load"]["search"].levels:
        b = search["result"]["brackets"][str(lvl)]
        if lvl not in S["load"]["confirm_levels"]:
            out[str(lvl)] = judged(b, invalid)
            continue
        ends = {}
        for which in ("r_pass", "r_fail"):
            r = b[which]
            if r is None:
                ends[which] = None
                continue
            reps = []
            for rep in range(S["reps"]):
                d = store.subdir(Point(bench, f"confirm-{name}-rep{rep}"))
                reps.append(json.loads(rate_file(d, r).read_text())["records"])
            ends[which] = rs.confirm_rate(reps, S["load"]["search"].levels)
        out[str(lvl)] = judged({**rs.sustained(b, ends["r_pass"], ends["r_fail"], lvl),
                                "confirm": ends}, invalid)  # fmt: skip
    return out


def pt_b3_verdict(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    """Inline: pool confirmations, then ratio intervals of slipstream against each baseline.
    `ratios` holds only ratios of confirmed brackets. `search_ratios` holds what the searches
    alone would give, for brackets measured on valid runs; it supports no claim."""
    cfgs = S["b3"]
    sus = {c: confirmed_intervals(store, "b3", c, S) for c in cfgs}
    mine = [c for c in cfgs if c.startswith("slipstream")]
    theirs = [c for c in cfgs if not c.startswith("slipstream")]
    return {"sustained": sus, "ratios": ratio_table(sus, mine, theirs, ("confirmed",)),
            "search_ratios": ratio_table(sus, mine, theirs, ("confirmed", "unconfirmed",
                                                             "search")),
            "ratio_rule": "ratios: both brackets valid and confirmed; search_ratios: both "
                          "brackets valid, not confirmed, not a result"}, {
        "engine_config": {"configs": cfgs}, "provisional_inputs": provisional_inputs(store, p)}


def provisional_inputs(store: Store, verdict: Point) -> bool:
    """Whether any run a verdict is computed from is provisional; then so is the verdict."""
    docs = (store.read(q) for q in plan(verdict.bench, store.size) if q.pid != verdict.pid)
    return any(d["provisional"] for d in docs if d)


def ratio_table(sus: dict, mine: list[str], theirs: list[str], states: tuple[str, ...]) -> dict:
    """{'a / b': {level: ratio interval}}, empty where a bracket's state is not in `states`."""
    out = {}
    for a in mine:
        for b in theirs:
            out[f"{a} / {b}"] = {
                lvl: rs.ratio_interval(sus[a][lvl], sus[b][lvl])
                if sus[a][lvl]["state"] in states and sus[b][lvl]["state"] in states
                else [None, None] for lvl in sus[a]}  # fmt: skip
    return out


# in-process engines
def slipstream_kw(cfg: dict) -> dict:
    return {"prefill_tokens": cfg["prefill_tokens"],
            "max_prefill_segments": cfg["max_prefill_segments"], "attn_mode": cfg["attn_mode"]}


def mlx_kw(cfg: dict) -> dict:
    return {"prefill_batch_size": cfg["prompt_concurrency"],
            "completion_batch_size": cfg["decode_concurrency"],
            "prefill_step_size": cfg["prefill_step_size"]}  # fmt: skip


def inproc_cfg(store: Store, engine: str) -> tuple[dict, str]:
    """B3i uses the tuned server configuration of the same engine when tuning has run."""
    server = "slipstream" if engine == "slipstream" else "mlx_lm.server"
    t = store.read_id("tune", server)
    if t is None:
        return dict(DEFAULTS[server]), "default (no tune result)"
    cfg, tuned = rs.tuned_config(t["result"])
    return cfg, (f"tuned (tune/{server})" if tuned else
                 f"first of the tuning grid, not tuned (tune/{server} has no valid winner)")


def token_requests(model: str, reqs: list[dict]) -> list[tuple[list[int], int]]:
    """Text requests re-encoded with the slipstream tokenizer: (prompt ids, max tokens)."""
    from slipstream.backend_mlx import weights
    from slipstream.tokenizer import Tokenizer

    tok = Tokenizer.from_dir(weights.model_dir(model))
    return [(tok.encode(r["prompt"], add_special_tokens=False), r["max_tokens"]) for r in reqs]


class OpenLoop:
    """Drive one in-process engine from an arrival schedule: submit each request at its
    scheduled time (late if a step is running), step, and stamp tokens. TTFT counts from the
    scheduled time, so a long step cannot hide queueing (no coordinated omission)."""

    def __init__(self, per_token: int):
        self.per_token = per_token

    def records(self, reqs, schedule, first, last, counts, submit) -> list[dict]:
        out = []
        for i, (ids, mt) in enumerate(reqs):
            n = counts.get(i, 0)
            ok = n == mt
            rec = {"i": i, "ok": ok, "error": None if ok else f"{n} of {mt} tokens",
                   "scheduled_s": schedule[i], "send_s": submit.get(i),
                   "send_lag_s": submit[i] - schedule[i] if i in submit else None,
                   "prompt_tokens": len(ids), "expected_prompt_tokens": len(ids),
                   "output_tokens": n, "max_tokens": mt, "end_s": last.get(i),
                   "finish_reason": "length" if ok else None,
                   "ttft_s": first[i] - schedule[i] if i in first else None,
                   "e2e_s": last[i] - schedule[i] if i in last else None,
                   "tpot_s": (last[i] - first[i]) / (n - 1) if n > 1 else None}  # fmt: skip
            out.append(rec)
        return out


def run_slipstream_open(lm, reqs, schedule, cfg: dict, n_blocks: int, sampler=None,
                        build_kw: dict | None = None) -> dict:  # fmt: skip
    """`build_kw` overrides build_engine options (B6 arms: evict, block size, draft, ...)."""
    import mlx.core as mx

    from slipstream.backend_mlx.loader import build_engine
    from slipstream.core.scheduler import Request

    eng = build_engine(lm, n_blocks, **({"evict": "none", **slipstream_kw(cfg)} | (build_kw or {})))
    rn = eng.runner
    per_token = rn.geometry.bytes_per_token()
    block_bytes = eng.scheduler.cfg.block_size * per_token
    mx.reset_peak_memory()
    first, last, submit, counts = {}, {}, {}, Counter()
    held_peak = needed_peak = 0
    k, n = 0, len(reqs)
    t0 = time.perf_counter()
    while k < n or eng.has_work():
        now = time.perf_counter() - t0
        while k < n and schedule[k] <= now:
            ids, mt = reqs[k]
            eng.submit(Request(k, ids, mt, eos_ids=lm.eos_ids, ignore_eos=True))
            submit[k] = now
            k += 1
        if not eng.has_work():
            time.sleep(max(0.0, schedule[k] - (time.perf_counter() - t0)))
            continue
        events = eng.step()
        tn = time.perf_counter() - t0
        for e in events:
            if e.token is not None:
                first.setdefault(e.req_id, tn)
                last[e.req_id] = tn
                counts[e.req_id] += 1
        live = [i for i in submit if counts[i] < reqs[i][1]]
        needed_peak = max(needed_peak, sum(len(reqs[i][0]) + counts[i] for i in live) * per_token)
        held_peak = max(held_peak, eng.scheduler.alloc.live_count() * block_bytes)
        if sampler is not None and eng.steps % 10 == 0:
            sampler.mark(f"step{eng.steps}")
    recs = OpenLoop(per_token).records(reqs, schedule, first, last, counts, submit)
    out = {"records": recs, "needed_kv_bytes_peak": needed_peak, "held_kv_bytes_peak": held_peak,
           "peak_live_blocks": eng.peak_live_blocks, "pool_blocks": n_blocks,
           "preemptions": eng.scheduler.preemptions, "steps": eng.steps,
           "kv_bytes_per_token": per_token,
           "pool_dtype": str(rn.pool.dtype).replace("mlx.core.", "")}  # fmt: skip
    del eng
    mx.clear_cache()
    return out


def run_mlx_open(model, reqs, schedule, cfg: dict, per_token: int, sampler=None) -> dict:
    import mlx.core as mx
    from baselines import mlx_lm_inproc
    from mlx_lm.generate import BatchGenerator

    gen = BatchGenerator(model, max_tokens=max(m for _, m in reqs), **mlx_kw(cfg))
    mx.reset_peak_memory()
    first, last, submit, counts = {}, {}, {}, Counter()
    uid2i: dict[int, int] = {}
    held_peak = needed_peak = 0
    k, n, done = 0, len(reqs), 0
    t0 = time.perf_counter()
    while done < n:
        now = time.perf_counter() - t0
        new = []
        while k < n and schedule[k] <= now:
            new.append(k)
            submit[k] = now
            k += 1
        if new:
            uids = gen.insert([reqs[i][0] for i in new], max_tokens=[reqs[i][1] for i in new])
            uid2i.update(zip(uids, new, strict=True))
        if len(submit) == done:  # nothing in flight
            time.sleep(max(0.0, schedule[k] - (time.perf_counter() - t0)))
            continue
        resp = gen.next_generated()
        tn = time.perf_counter() - t0
        for r in resp:
            i = uid2i[r.uid]
            first.setdefault(i, tn)
            last[i] = tn
            counts[i] += 1
            if r.finish_reason is not None or counts[i] >= reqs[i][1]:
                done += 1
        live = [i for i in submit if counts[i] < reqs[i][1]]
        needed_peak = max(needed_peak, sum(len(reqs[i][0]) + counts[i] for i in live) * per_token)
        held_peak = max(held_peak, mlx_lm_inproc._held_bytes(gen))
        if sampler is not None:
            sampler.mark("step")
    gen.close()
    recs = OpenLoop(per_token).records(reqs, schedule, first, last, counts, submit)
    del gen
    mx.clear_cache()
    return {"records": recs, "needed_kv_bytes_peak": needed_peak,
            "held_kv_bytes_peak": held_peak, "kv_bytes_per_token": per_token}  # fmt: skip


class InProc:
    """One in-process engine with its model loaded, for B3i."""

    def __init__(self, engine: str, model: str, cfg: dict):
        import mlx.core as mx

        from slipstream.backend_mlx import weights

        self.engine, self.model_name, self.cfg = engine, model, cfg
        c = weights.load_config(weights.model_dir(model))
        self.per_token = c.n_layers * 2 * c.n_kv_heads * c.head_dim * 2  # bf16
        if engine == "slipstream":
            from slipstream.backend_mlx.loader import load_model

            self.lm = load_model(model)
        else:
            from baselines import mlx_lm_inproc

            mx.set_cache_limit(512 * 2**20)  # slipstream's default MLX cache limit
            self.lm = mlx_lm_inproc.load(model)

    def run(self, reqs, schedule, n_blocks: int, sampler=None) -> dict:
        if self.engine == "slipstream":
            return run_slipstream_open(self.lm, reqs, schedule, self.cfg, n_blocks, sampler)
        return run_mlx_open(self.lm, reqs, schedule, self.cfg, self.per_token, sampler)


def b3i_rate(ip: InProc, reqs, rate, seed, warm, levels, n_blocks) -> dict:
    import client

    schedule = client.poisson_schedule(len(reqs), rate, seed)
    raw = ip.run(reqs, schedule, n_blocks)
    recs = raw.pop("records")
    return rate_doc(rate, seed, recs, warm, levels, {"engine": ip.engine, **raw})


def pt_b3i_search(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    L, model, engine = S["load"], S["model"], p.params["engine"]
    cfg, cfg_from = inproc_cfg(store, engine)
    text, wmeta = load_requests(model, L["requests"] + L["warm"], REPORTING_SEED, L)
    reqs = token_requests(model, text)
    ip = InProc(engine, model, cfg)
    d = store.subdir(p)
    m = cached_measure(d, lambda r: b3i_rate(ip, reqs, r, REPORTING_SEED, L["warm"],
                                             L["search"].levels, L["kv_blocks"]),
                       origin(store, engine=engine, config=cfg, kv_blocks=L["kv_blocks"],
                              workload=workload_id(text, REPORTING_SEED, L["warm"], L)),
                       store.quiet)  # fmt: skip
    res = rs.search(m, L["search"])
    res.update(workload=wmeta, config_from=cfg_from)
    pk = process_peak()
    return res, {"model": model_meta(model), "engine_config": {"engine": engine, **cfg},
                 "seed": REPORTING_SEED, "weight_dtype": "bfloat16", "pool_dtype": _pdtype(engine),
                 "memory": memory_block(pk["max_rss_bytes"], pk["mlx_peak_bytes"])}  # fmt: skip


def memory_rate(store: Store, S: dict) -> tuple[float, str]:
    """The common rate of the memory runs: the lower of the two engines' B3i passing rates at
    the headline level, so both engines meet the SLO there."""
    lvl = str(rs.HEADLINE_LEVEL_S)
    rates = []
    for e in S["b3i"]:
        doc = store.read_id("b3i", f"search-{e}")
        r = doc["result"]["brackets"][lvl]["r_pass"] if doc else None
        if r is not None:
            rates.append(r)
    if len(rates) == len(S["b3i"]):
        return min(rates), "lower of the B3i r_pass values at the headline level"
    fallback = S["load"]["memory_rate"] or S["load"]["search"].start
    return fallback, "B3i search missing or found no passing rate; fixed fallback rate"


def pt_b3i_memory(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    import mem

    L, model, engine = S["load"], S["model"], p.params["engine"]
    cfg, cfg_from = inproc_cfg(store, engine)
    rate, why = memory_rate(store, S)
    text, wmeta = load_requests(model, L["requests"] + L["warm"], REPORTING_SEED, L)
    reqs = token_requests(model, text)
    import client

    schedule = client.poisson_schedule(len(reqs), rate, REPORTING_SEED)
    sampler = mem.Sampler(os.getpid()).start()
    ip = InProc(engine, model, cfg)
    sampler.mark("loaded")
    levels = L["search"].levels
    out: dict = {"rate": rate, "rate_from": why, "config_from": cfg_from, "workload": wmeta}
    if engine == "slipstream":
        gen = ip.run(reqs, schedule, L["generous_blocks"])
        peak = gen["peak_live_blocks"]
        sized = math.ceil(1.1 * peak)
        base = sampler.mark("before_sized")
        i0 = len(sampler.samples)
        run = ip.run(reqs, schedule, sized, sampler)
        v_gen = rs.slo_verdict(gen["records"][L["warm"]:], levels)
        v_run = rs.slo_verdict(run["records"][L["warm"]:], levels)
        out["generous"] = {k: v for k, v in gen.items() if k != "records"} | {"verdict": v_gen}
        out["right_sized"] = {
            "pool_blocks": sized, "rule": "ceil(1.1 * peak live blocks of the generous run)",
            "zero_preemptions": run["preemptions"] == 0,
            "same_verdict": v_run["pass"] == v_gen["pass"],
        }  # fmt: skip
        out["right_sized"]["ok"] = (out["right_sized"]["zero_preemptions"]
                                    and out["right_sized"]["same_verdict"])  # fmt: skip
    else:
        base = sampler.mark("before_run")
        i0 = len(sampler.samples)
        run = ip.run(reqs, schedule, 0, sampler)
    sampler.mark("end")
    sampler.stop()
    summ = sampler.summary(base="loaded")
    run_peak = max(b for _, b in sampler.samples[i0:])
    recs = run.pop("records")
    out["run"] = run | {"verdict": rs.slo_verdict(recs[L["warm"]:], levels),
                        "records": [compact(r) for r in recs[L["warm"]:]]}  # fmt: skip
    out["memory"] = {
        "needed_bytes": run["needed_kv_bytes_peak"],
        "held_bytes": run["held_kv_bytes_peak"],
        "footprint_delta_bytes": run_peak - summ["marks"]["loaded"],
        "footprint_loaded_bytes": summ["marks"]["loaded"],
        "footprint_before_run_bytes": base,
        "footprint_run_peak_bytes": run_peak,
        "footprint_process_peak_bytes": summ["peak_bytes"],
        "method": "proc_pid_rusage ri_phys_footprint at 5 Hz plus marks; delta = peak during the "
                  "reported run minus the footprint after model load (slipstream: the "
                  "right-sized run, not the generous one)",
        "prefix_cache": "off (slipstream evict none; mlx-lm BatchGenerator has none)",
    }  # fmt: skip
    pk = process_peak()
    return out, {"model": model_meta(model), "engine_config": {"engine": engine, **cfg},
                 "seed": REPORTING_SEED, "weight_dtype": "bfloat16", "pool_dtype": _pdtype(engine),
                 "memory": memory_block(pk["max_rss_bytes"], pk["mlx_peak_bytes"],
                                        summ["peak_bytes"])}  # fmt: skip


def pt_b3i_verdict(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    """Inline: B3i brackets, the in-process ratio, and its overlap with the HTTP ratio. B3i has no
    confirmation runs, so its ratio is a search result and is named so."""
    br = {}
    for e in S["b3i"]:
        search = Point("b3i", f"search-{e}")
        invalid = rs.worst_invalid(rate_docs(store.subdir(search)))
        br[e] = {lvl: judged(b, invalid)
                 for lvl, b in store.read(search)["result"]["brackets"].items()}  # fmt: skip
    ratio = ratio_table(br, ["slipstream"], ["mlx_lm"], ("search",))["slipstream / mlx_lm"]
    mems = {e: store.read_id("b3i", f"memory-{e}")["result"]["memory"] for e in S["b3i"]}
    fd = {e: m["footprint_delta_bytes"] for e, m in mems.items()}
    out = {"brackets": br, "search_ratio_slipstream_over_mlx_lm": ratio,
           "ratio_confirmed": False, "memory": mems,
           "configs": {e: dict(zip(("config", "from"), inproc_cfg(store, e), strict=True))
                       for e in S["b3i"]},
           "footprint_ratio_mlx_lm_over_slipstream":
               fd["mlx_lm"] / fd["slipstream"] if fd["slipstream"] else None}  # fmt: skip
    http = store.read_id("b3", "verdict")
    if http is not None:
        hr = http["result"]["ratios"]["slipstream-tuned / mlx_lm.server-tuned"]
        out["http_ratio"] = hr
        out["overlap"] = {lvl: rs.overlap(ratio[lvl], hr[lvl]) for lvl in ratio}
    return out, {"engine_config": {"engines": S["b3i"]},
                 "provisional_inputs": provisional_inputs(store, p)
                 or bool(http and http["provisional"])}  # fmt: skip


# closed-loop benchmarks
def _inproc_bench(engine: str, model: str, cfg: dict | None = None):
    sys.path.insert(0, str(ROOT / "bench"))
    import inproc

    if engine.startswith("slipstream"):
        mode = "gather" if engine.endswith("gather") else "kernel"
        kw = {"attn_mode": mode}
        if cfg:
            kw |= slipstream_kw(cfg) | {"attn_mode": mode}
        return inproc, inproc.SlipstreamBench(model, inproc.CACHE_MB, **kw)
    return inproc, inproc.MlxLmBench(model, inproc.CACHE_MB, **(mlx_kw(cfg) if cfg else {}))


def b1_lens(B: int, variant: str, S: dict) -> list[int]:
    c = S["b1"]
    if variant == "uniform":
        return [c["prompt"]] * B
    return [c["long"]] + [128] * (B - 1)


def b1_prompts(ids: list[int], lens: list[int]) -> list[list[int]]:
    """The prompts of one B1 batch, as tokens: consecutive windows of the text, the same for
    every engine."""
    import inproc

    return inproc.prompt_windows(ids, lens, max(max(lens), inproc.STRIDE))


def b1_text(tok, prompts: list[list[int]], new: int) -> list[dict]:
    """The same prompts as text requests, for a server that takes text."""
    texts = [tok.decode(p) for p in prompts]
    if [list(tok.encode(t, add_special_tokens=False)) for t in texts] != prompts:
        raise ValueError("a prompt does not survive the way through text and back")
    return [{"prompt": t, "prompt_tokens": len(p), "max_tokens": new}
            for t, p in zip(texts, prompts, strict=True)]  # fmt: skip


def pt_b1(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    engine, variant, model, c = p.params["engine"], p.params["variant"], S["model"], S["b1"]
    if engine == "llama-server":
        return b1_llama(p, S)
    inproc, bench = _inproc_bench(engine, model)
    ids = inproc.wikitext_ids(model)
    bench.run(inproc.prompt_windows(ids[50_000:], inproc.WARMUP), inproc.WARMUP_NEW)
    rows = {}
    for B in c["batches"]:
        lens = b1_lens(B, variant, S)
        prompts = b1_prompts(ids, lens)
        raw = bench.run(prompts, c["new"])
        out_tok = sum(raw["output_tokens"])
        rows[str(B)] = {"lens": lens, "prompts_sha256": prompts_sha256(prompts),
                        "output_tokens": out_tok, "wall_s": raw["wall_s"],
                        "output_tokens_per_s": out_tok / raw["wall_s"],
                        "decode": inproc.decode_step_ms(raw["stamps"]),
                        "full_length": all(n == c["new"] for n in raw["output_tokens"]),
                        "held_kv_bytes_peak": raw["held_kv_bytes_peak"],
                        "mlx_peak_bytes": raw["mlx_peak_bytes"]}  # fmt: skip
    pk = process_peak()
    peak = max([pk["max_rss_bytes"]] + [r["mlx_peak_bytes"] for r in rows.values()])
    cfg = bench.config
    return {"engine": engine, "variant": variant, "new_tokens": c["new"], "batches": rows,
            "warmup": {"lens": inproc.WARMUP, "new_tokens": inproc.WARMUP_NEW}}, {
        "model": model_meta(model), "engine_config": cfg, "seed": None,
        "weight_dtype": bench.weight_dtype(), "pool_dtype": cfg.get("pool_dtype",
                                                                    _pdtype(engine)),
        "memory": memory_block(peak)}  # fmt: skip


def b1_llama(p: Point, S: dict) -> tuple[dict, dict]:
    import sanity
    import workloads

    variant, model, c = p.params["variant"], S["model"], S["b1"]
    tok, _ = workloads.load_tokenizer(model)
    ids = workloads.wikitext_ids(tok)
    np_ = max(c["batches"])
    # one unified KV buffer (-kvu) shared by the slots: size it for the largest batch
    need = max(sum(b1_lens(B, variant, S)) + B * (c["new"] + 16) for B in c["batches"])
    L = dict(S["load"], llama_ctx=max(S["load"]["llama_ctx"], 1024 * math.ceil(need / 1024)))
    rows = {}
    with serve("llama-server", {"np": np_}, model, L, f"b1-{p.pid}") as srv:
        for B in c["batches"]:
            lens = b1_lens(B, variant, S)
            prompts = b1_prompts(ids, lens)
            reqs = b1_text(tok, prompts, c["new"])
            bodies = [{"model": srv.model_field, "prompt": r["prompt"], "max_tokens": c["new"],
                       "temperature": 0.0, "stream": True,
                       "stream_options": {"include_usage": True}, **srv.extra} for r in reqs]
            recs, wall = asyncio.run(sanity.closed_loop(srv.base_url, bodies, reqs, B))
            ok = [r for r in recs if r["ok"]]
            out_tok = sum(r["output_tokens"] for r in ok)
            gaps = [b - a for r in ok for a, b in zip(r["token_times_s"], r["token_times_s"][1:],
                                                       strict=False)]  # fmt: skip
            rows[str(B)] = {"lens": lens, "prompts_sha256": prompts_sha256(prompts),
                            "prompt_tokens": [r["prompt_tokens"] for r in recs],
                            "output_tokens": out_tok, "wall_s": wall,
                            "output_tokens_per_s": out_tok / wall,
                            "median_token_gap_ms": 1e3 * sorted(gaps)[len(gaps) // 2]
                            if gaps else None,
                            "full_length": len(ok) == B and all(r["output_tokens"] == c["new"]
                                                                for r in ok),
                            "same_prompt_lengths": [r["prompt_tokens"] for r in recs] == lens,
                            "errors": [r["error"] for r in recs if not r["ok"]]}  # fmt: skip
        mem_ = srv.memory()
    return {"engine": "llama-server", "variant": variant, "new_tokens": c["new"],
            "batches": rows, "client": "closed loop over HTTP, B concurrent requests",
            "step_time": "median gap between streamed tokens (no engine step stamps)",
            "launch": srv.launch}, {
        "model": model_meta(model), "engine_config": {"np": np_, "ctx": L["llama_ctx"],
                                                      "kv_unified": True},
        "seed": None, "weight_dtype": _wdtype("llama-server"),
        "pool_dtype": _pdtype("llama-server"), "memory": mem_}  # fmt: skip


def pt_b7m(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    engine, model, c = p.params["engine"], S["model"], S["b7m"]
    inproc, bench = _inproc_bench(engine, model)
    ids = inproc.wikitext_ids(model)
    bench.run(inproc.prompt_windows(ids[50_000:], inproc.WARMUP), inproc.WARMUP_NEW)
    rows = {}
    for name, lens in c["shapes"].items():
        raw = bench.run(inproc.prompt_windows(ids, lens, max(max(lens), inproc.STRIDE)),
                        c["new"])  # fmt: skip
        rows[name] = {"lens": lens, "decode": inproc.decode_step_ms(raw["stamps"]),
                      "full_length": all(n == c["new"] for n in raw["output_tokens"]),
                      "mlx_peak_bytes": raw["mlx_peak_bytes"], "wall_s": raw["wall_s"]}
    pk = process_peak()
    peak = max([pk["max_rss_bytes"]] + [r["mlx_peak_bytes"] for r in rows.values()])
    cfg = bench.config
    return {"engine": engine, "new_tokens": c["new"], "shapes": rows,
            "method": "decode step = median gap between full-batch steps, first 4 dropped"}, {
        "model": model_meta(model), "engine_config": cfg, "seed": None,
        "weight_dtype": bench.weight_dtype(),
        "pool_dtype": cfg.get("pool_dtype", _pdtype(engine)), "memory": memory_block(peak)}


def pt_b7(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    """Inline: bench/micro/paged_attn.py in its own process, one dtype."""
    c = S["b7"]
    tmp = store.subdir(p).with_suffix(".raw.json")
    cmd = [sys.executable, str(ROOT / "bench" / "micro" / "paged_attn.py"), "--out", str(tmp),
           "--dtype", p.params["dtype"], "--steps", str(c["steps"]),
           "--warmup", str(c["warmup"])]  # fmt: skip
    for s in c["shapes"] or []:
        cmd += ["--shape", s]
    if not c["sweep"]:
        cmd.append("--skip-sweep")
    subprocess.run(cmd, check=True, cwd=ROOT)
    raw = json.loads(tmp.read_text())
    tmp.unlink()
    peak = max(raw["peak_mlx_memory_mb"], raw["max_rss_mb_without_metal_buffers"]) * 2**20
    return raw, {"model": None, "engine_config": raw["config"], "seed": None,
                 "weight_dtype": p.params["dtype"], "pool_dtype": p.params["dtype"],
                 "memory": memory_block(int(peak))}  # fmt: skip


def pt_b2(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    engine, model, c = p.params["engine"], S["model"], S["b2"]
    inproc, bench = _inproc_bench(engine, model)
    ids = inproc.wikitext_ids(model)
    bench.run(inproc.prompt_windows(ids[50_000:], inproc.WARMUP), inproc.WARMUP_NEW)
    out: dict = {"engine": engine, "idle": {}, "under_load": {}, "ragged": {}}
    if engine == "slipstream":
        sweep = c["prefill_sweep"]
    else:
        sweep = [None]  # mlx-lm has no per-step prefill budget; one row
    for budget in sweep:
        key = "default" if budget is None else f"prefill_tokens_{budget}"
        out["idle"][key] = {}
        out["under_load"][key] = {}
        for n in c["lens"]:
            prompt = ids[100_000 : 100_000 + n]
            out["idle"][key][str(n)] = ttft_probe(bench, engine, ids, prompt, 0, c, budget)
            out["under_load"][key][str(n)] = ttft_probe(bench, engine, ids, prompt,
                                                        c["load_seqs"], c, budget)  # fmt: skip
    for name, lens in c["ragged"].items():
        raw = bench.run(inproc.prompt_windows(ids, lens, max(max(lens), inproc.STRIDE)), 4)
        out["ragged"][name] = {"lens": lens, **inproc.batch_ttft_s(raw["t0"], raw["first"],
                                                                   len(lens))}  # fmt: skip
        out["ragged"][name]["mlx_peak_bytes"] = raw["mlx_peak_bytes"]
    pk = process_peak()
    return out, {"model": model_meta(model), "engine_config": bench.config or None,
                 "seed": None, "weight_dtype": bench.weight_dtype(),
                 "pool_dtype": _pdtype(engine),
                 "memory": memory_block(pk["max_rss_bytes"], pk["mlx_peak_bytes"])}


def ttft_probe(bench, engine: str, ids, prompt, n_bg: int, c: dict, budget) -> dict:
    """Time to first token of one prompt, on an idle engine or after `n_bg` background
    requests are all decoding."""
    import mlx.core as mx

    bg = [ids[20_000 + 300 * k : 20_000 + 300 * k + c["load_prompt"]] for k in range(n_bg)]
    bg_new = 512
    if engine == "slipstream":
        from slipstream.backend_mlx.loader import build_engine
        from slipstream.core.plan import blocks_for
        from slipstream.core.scheduler import Request

        lm = bench.lm
        need = sum(blocks_for(len(b) + bg_new + 1, 16) for b in bg) + blocks_for(len(prompt) + 2,
                                                                                 16)
        kw = dict(bench.engine_kw)
        if budget is not None:
            kw["prefill_tokens"] = budget
        eng = build_engine(lm, need + 8, evict="none", **kw)
        for k, b in enumerate(bg):
            eng.submit(Request(k + 1, b, bg_new, eos_ids=lm.eos_ids, ignore_eos=True))
        started: set[int] = set()
        while len(started) < n_bg:
            started |= {e.req_id for e in eng.step() if e.token is not None}
        t0 = time.perf_counter()
        eng.submit(Request(0, prompt, 2, eos_ids=lm.eos_ids, ignore_eos=True))
        steps = 0
        while True:
            steps += 1
            if any(e.req_id == 0 and e.token is not None for e in eng.step()):
                break
        ttft = time.perf_counter() - t0
        del eng
    else:
        from mlx_lm.generate import BatchGenerator

        gen = BatchGenerator(bench.model, max_tokens=bg_new, **bench.batch_kw)
        if bg:
            gen.insert(bg)
            started = set()
            while len(started) < n_bg:
                started |= {r.uid for r in gen.next_generated()}
        t0 = time.perf_counter()
        (uid,) = gen.insert([prompt], max_tokens=[2])
        steps = 0
        while True:
            steps += 1
            if any(r.uid == uid for r in gen.next_generated()):
                break
        ttft = time.perf_counter() - t0
        gen.close()
        del gen
    mx.clear_cache()
    return {"prompt_tokens": len(prompt), "background": n_bg, "ttft_s": ttft, "steps": steps}


# B4, B5, B6: pure bookkeeping (imports on Linux)
def blocks_at(kv_blocks: int, block_size: int) -> int:
    """Blocks of `block_size` tokens that hold at least the tokens of `kv_blocks` 16-token
    blocks, so a block-size arm keeps the pool's token capacity."""
    return math.ceil(kv_blocks * 16 / block_size)


def rel_change(base: float | None, x: float | None) -> float | None:
    if base is None or x is None or base == 0:
        return None
    return x / base - 1.0


def b6_arms(switch: str, S: dict) -> list[tuple[str, dict]]:
    """(arm name, change) pairs of one switch; the first arm is the default engine ({})."""
    c = S["b6"]
    if switch == "attn_mode":
        return [("kernel", {}), ("gather", {"attn_mode": "gather"})]
    if switch == "pool_dtype":
        return [("bfloat16", {}), ("float16", {"pool_dtype": "float16"})]
    if switch == "paged":
        return [("paged", {}), ("contiguous", {"contiguous": True})]
    if switch == "chunked_prefill":
        return [("on", {}), ("off", {"prefill_tokens": NO_CHUNK, "prefill_tokens_idle": NO_CHUNK})]
    if switch == "prefix_cache":
        return [("on", {}), ("off", {"evict": "none"})]
    if switch == "speculation":
        return [("off", {}), ("on", {"spec_k": c["spec_k"]})]
    if switch == "block_size":
        return [("16", {})] + [(str(b), {"block_size": b}) for b in c["block_sizes"] if b != 16]
    if switch == "weights":
        return [("bfloat16", {}), ("float16", {"weights": "float16"})]
    raise ValueError(f"unknown switch {switch!r}")


B6_MEASURES = ("tokens_per_s", "p99_ttft_s")


def b6_summary(runs: dict[str, list[dict]], arms: list[str]) -> dict:
    """Median of each measure over an arm's repetitions, and its relative change against the
    first arm (the default engine)."""
    import inproc

    med = {}
    for a in arms:
        med[a] = {}
        for m in B6_MEASURES:
            vals = [r[m] for r in runs[a] if r.get(m) is not None]
            med[a][m] = inproc.median(vals) if vals else None
    base = arms[0]
    out = {}
    for a in arms:
        out[a] = dict(med[a], reps=len(runs[a]))
        for m in B6_MEASURES:
            out[a][f"{m}_change"] = rel_change(med[base][m], med[a][m])
    return {"baseline": base, "arms": out}


def spec_stats(tokens: int, n_reqs: int, accepted: int, proposed: int, rows: int,
               catch_up: int) -> dict:  # fmt: skip
    """Acceptance rate and tokens per speculative iteration. The first token of each request
    comes from its prefill step, so the iterations produced `tokens - n_reqs` tokens."""
    return {"accepted": accepted, "proposed": proposed, "rows": rows, "catch_up": catch_up,
            "acceptance_rate": accepted / proposed if proposed else None,
            "tokens_per_iteration": (tokens - n_reqs) / rows if rows else None}  # fmt: skip


def b5_speedups(rows: list[dict]) -> list[dict]:
    """Each row's speed-up over the row with the same temperature and batch and no draft."""
    base = {(r["temperature"], r["batch"]): r for r in rows if r["k"] is None}
    out = []
    for r in rows:
        b = base.get((r["temperature"], r["batch"]))
        extra = {}
        for key, name in (("tokens_per_s", "speedup"), ("decode_tokens_per_s", "decode_speedup")):
            if b is not None and r.get(key) is not None and b.get(key):
                extra[name] = r[key] / b[key]
            else:
                extra[name] = None
        out.append({**r, **extra})
    return out


def b4_unscaled(records: list[dict]) -> dict:
    """Statistics of the selected Mooncake records before the 1/16 scaling."""
    ins = [r["input_length"] for r in records]
    outs = [r["output_length"] for r in records]
    return {"calls": len(records), "input_tokens_total": sum(ins),
            "input_tokens_mean": sum(ins) / len(ins), "input_tokens_max": max(ins),
            "output_tokens_mean": sum(outs) / len(outs),
            "distinct_hash_ids": len({h for r in records for h in r["hash_ids"]}),
            "hash_block_tokens": 512}  # fmt: skip


def b4_sweep(c: dict) -> list[dict]:
    return [{"evict": e, "cache_blocks": cb} for e in c["policies"] for cb in c["cache_blocks"]]


# B4, B5, B6: engines (child side)
def closed_batch(lm, prompts: list[list[int]], new: int, *, temperature: float = 0.0,
                 draft=None, spec_k: int = 0, **kw) -> dict:  # fmt: skip
    """Submit every prompt at once and run to completion, EOS ignored. `kw` are build_engine
    options (evict defaults to none); the pool is sized to the batch."""
    import inproc
    import mlx.core as mx

    from slipstream.backend_mlx.loader import build_engine
    from slipstream.core.scheduler import Request

    bs = kw.get("block_size", 16)
    nblocks = inproc.pool_blocks([len(q) for q in prompts], new + spec_k + 2, bs)
    eng = build_engine(lm, nblocks, draft=draft, spec_k=max(spec_k, 1),
                       **({"evict": "none"} | kw))  # fmt: skip
    n = len(prompts)
    reqs = [Request(i, q, new, temperature=temperature, seed=i, eos_ids=lm.eos_ids,
                    ignore_eos=True) for i, q in enumerate(prompts)]  # fmt: skip
    mx.reset_peak_memory()
    first: dict[int, float] = {}
    counts: Counter = Counter()
    stamps, steps = [], []
    t0 = time.perf_counter()
    for r in reqs:
        eng.submit(r)
    while eng.has_work():
        events = eng.step()
        now = time.perf_counter()
        toks = [e for e in events if e.token is not None]
        for e in toks:
            first.setdefault(e.req_id, now)
            counts[e.req_id] += 1
        steps.append((now, len(toks)))
        if len({e.req_id for e in toks}) == n:
            stamps.append(now)
    t_end = time.perf_counter()
    total = sum(counts.values())
    t_all = max(first.values())
    dec_tokens = sum(k for t, k in steps if t > t_all)
    out = {"lens": [len(q) for q in prompts], "new_tokens": new, "temperature": temperature,
           "output_tokens": total, "full_length": all(counts[i] == new for i in range(n)),
           "wall_s": t_end - t0, "tokens_per_s": total / (t_end - t0),
           "batch_ttft_s": t_all - t0,
           "decode_tokens_per_s": dec_tokens / (t_end - t_all) if t_end > t_all else None,
           "decode": inproc.decode_step_ms(stamps), "steps": eng.steps,
           "peak_live_blocks": eng.peak_live_blocks, "pool_blocks": nblocks,
           "mlx_peak_bytes": int(mx.get_peak_memory())}  # fmt: skip
    if eng.spec is not None:
        sp = eng.spec
        out["spec"] = spec_stats(total, n, sp.accepted, sp.proposed, sp.rows, sp.catch_up)
        out["spec_k"] = spec_k
    del eng
    mx.clear_cache()
    return out


class PreallocKV:
    """Batch-1 contiguous cache, preallocated in steps of 256 positions and written in place
    (the pattern of mlx-lm's KVCache), with the interface `Model.extend` expects. B6 only."""

    STEP = 256

    def __init__(self, n_layers: int):
        self.k: list = [None] * n_layers
        self.v: list = [None] * n_layers
        self.length = 0

    def append(self, layer: int, k, v):
        import mlx.core as mx

        k = k.transpose(1, 0, 2)[None]
        v = v.transpose(1, 0, 2)[None]
        end = self.length + k.shape[2]
        if self.k[layer] is None or end > self.k[layer].shape[2]:
            cap = self.STEP * math.ceil(end / self.STEP)
            nk = mx.zeros((1, k.shape[1], cap, k.shape[3]), dtype=k.dtype)
            nv = mx.zeros((1, v.shape[1], cap, v.shape[3]), dtype=v.dtype)
            if self.k[layer] is not None:
                nk[..., : self.length, :] = self.k[layer][..., : self.length, :]
                nv[..., : self.length, :] = self.v[layer][..., : self.length, :]
            self.k[layer], self.v[layer] = nk, nv
        self.k[layer][..., self.length : end, :] = k
        self.v[layer][..., self.length : end, :] = v
        return self.k[layer][..., :end, :], self.v[layer][..., :end, :]

    def advance(self, n: int) -> None:
        self.length += n

    def arrays(self) -> list:
        return [a for a in self.k + self.v if a is not None]


def contiguous_batch1(lm, prompt: list[int], new: int) -> dict:
    """One greedy request through the bare model loop over `PreallocKV`: the prompt minus its
    last token in one pass, then one row per step (no scheduler, no pool)."""
    import inproc
    import mlx.core as mx

    m = lm.model
    kv = PreallocKV(m.cfg.n_layers)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    if len(prompt) > 1:
        mx.eval(m.extend(mx.array(prompt[:-1], dtype=mx.int32), kv), *kv.arrays())
    logits = m.forward(mx.array(prompt[-1:], dtype=mx.int32), kv)
    stamps = []
    while True:
        tok = mx.argmax(logits[-1]).astype(mx.int32)
        mx.eval(tok, *kv.arrays())
        stamps.append(time.perf_counter())
        if len(stamps) == new:
            break
        logits = m.forward(tok[None], kv)
    wall = stamps[-1] - t0
    out = {"lens": [len(prompt)], "new_tokens": new, "output_tokens": len(stamps),
           "full_length": True, "wall_s": wall, "tokens_per_s": len(stamps) / wall,
           "batch_ttft_s": stamps[0] - t0, "decode": inproc.decode_step_ms(stamps),
           "mlx_peak_bytes": int(mx.get_peak_memory())}  # fmt: skip
    del kv
    mx.clear_cache()
    return out


def b4_run_doc(res, rows: bool) -> dict:
    s = res.summary
    keys = ("timing_resolved", "calls", "errors", "totals", "hit_ratio", "evictions",
            "peak_live_blocks", "steps", "wall_s", "ttft_s")  # fmt: skip
    doc = {k: s[k] for k in keys}
    doc["config"] = {k: s["config"][k] for k in ("kv_blocks", "block_size", "cache_blocks",
                                                  "evict", "timing", "concurrency", "speed",
                                                  "ignore_eos", "prefill_tokens", "max_seqs")}
    if rows:
        doc["rows"] = [{k: r[k] for k in ("call_id", "prompt_tokens", "cached_tokens",
                                          "computed_tokens", "ttft_s", "queue_s",
                                          "preemptions", "finish_reason")} for r in res.rows]
    return doc  # fmt: skip


def pt_b4(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    import workloads

    from slipstream import replay
    from slipstream.backend_mlx.loader import load_model

    c, trace = S["b4"], p.params["trace"]
    tok, tok_id = workloads.load_tokenizer(c["model"])
    records = []
    with open(workloads.trace_path("mooncake-fast25", f"{trace}_trace.jsonl")) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
                if len(records) == c["calls"]:
                    break
    calls, conv = workloads.mooncake_calls(records, c["scale"], tok_id,
                                           workloads.ordinary_vocab(tok), name=trace)  # fmt: skip
    tdir = ROOT / ".scratch" / "bench-traces"
    tdir.mkdir(parents=True, exist_ok=True)
    tpath, wpath = tdir / f"{store.size}-{trace}.jsonl", tdir / f"{store.size}-{trace}-warm.jsonl"
    workloads._write_jsonl(str(tpath), calls)
    workloads._write_jsonl(str(wpath), calls[: c["warm_calls"]])
    lm = load_model(c["model"])
    base = {"runner": "mlx", "model": c["model"], "kv_blocks": c["kv_blocks"], "ignore_eos": True}
    # warm-up: compile the kernels on the first calls, cache off; discarded
    replay.run_replay(wpath, replay.ReplayConfig(**base, evict="none", timing="closed"), lm=lm)
    onoff = {}
    for name, evict in (("cache_on", "lru"), ("cache_off", "none")):
        cfg = replay.ReplayConfig(**base, evict=evict, timing="arrival", speed=c["speed"])
        onoff[name] = b4_run_doc(replay.run_replay(tpath, cfg, lm=lm), rows=True)
    sweep = []
    for sw in b4_sweep(c):
        cfg = replay.ReplayConfig(**base, timing="closed", concurrency=1, **sw)
        sweep.append({**sw, **b4_run_doc(replay.run_replay(tpath, cfg, lm=lm), rows=False)})
    pk = process_peak()
    result = {"trace": trace, "conversion": conv, "unscaled": b4_unscaled(records),
              "tokenizer": tok_id, "warmup_calls": c["warm_calls"], "on_off": onoff,
              "sweep": sweep,
              "notes": "lengths divided by 16 and rounded up (a 512-token hash block is 32 "
                       "tokens); every call is its own session; EOS ignored; on and off use "
                       "arrival timing at the given speed, the sweep closed timing with one "
                       "call in flight"}  # fmt: skip
    return result, {"model": model_meta(c["model"]),
                    "engine_config": {"kv_blocks": c["kv_blocks"], "block_size": 16,
                                      "speed": c["speed"], "calls": c["calls"]},
                    "seed": None, "weight_dtype": str(lm.dtype).replace("mlx.core.", ""),
                    "pool_dtype": str(lm.dtype).replace("mlx.core.", ""),
                    "memory": memory_block(pk["max_rss_bytes"], pk["mlx_peak_bytes"])}  # fmt: skip


def pt_b5(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    import inproc

    from slipstream.backend_mlx.loader import load_model

    c, pair, rep = S["b5"], p.params["pair"], p.params["rep"]
    draft_name, target_name = c["pairs"][pair]
    target, draft = load_model(target_name), load_model(draft_name)
    ids = inproc.wikitext_ids(target_name)
    arms = [None] + list(c["ks"])
    if rep % 2:
        arms = arms[::-1]  # ABBA across repetitions
    rows = []
    for temp in c["temps"]:
        for k in arms:  # warm-up: compile each arm's graphs on a short batch; discarded
            closed_batch(target, inproc.prompt_windows(ids[50_000:], [32]), 8, temperature=temp,
                         draft=draft if k else None, spec_k=k or 0)  # fmt: skip
        for B in c["batches"]:
            prompts = inproc.prompt_windows(ids, [c["prompt"]] * B)
            for k in arms:
                r = closed_batch(target, prompts, c["new"], temperature=temp,
                                 draft=draft if k else None, spec_k=k or 0)  # fmt: skip
                rows.append({"temperature": temp, "batch": B, "k": k, **r})
    rows = b5_speedups(rows)
    pk = process_peak()
    peak = max([pk["max_rss_bytes"]] + [r["mlx_peak_bytes"] for r in rows])
    wdt = str(target.dtype).replace("mlx.core.", "")
    return {"pair": pair, "target": target_name, "draft": draft_name, "rep": rep, "rows": rows,
            "prompts": "disjoint wikitext-2 test windows (continuation prompts)",
            "speedup": "tokens per second over the same engine without a draft at the same "
                       "batch and temperature; decode_speedup uses the tokens after the last "
                       "request's first token"}, {
        "model": model_meta(target_name),
        "engine_config": {"draft": model_meta(draft_name), "evict": "none", "block_size": 16,
                          "pool": "sized per batch", "ks": c["ks"], "batches": c["batches"]},
        "seed": "request i uses seed i (sampled rows); greedy rows ignore it",
        "weight_dtype": wdt, "pool_dtype": wdt, "memory": memory_block(peak)}  # fmt: skip


def b6_rate(store: Store, S: dict) -> tuple[float, str]:
    c = S["b6"]
    if c["rate"] is not None:
        return c["rate"], "fixed smoke rate"
    doc = store.read_id("b3i", "search-slipstream")
    r = doc["result"]["brackets"][str(rs.HEADLINE_LEVEL_S)]["r_pass"] if doc else None
    if r is not None:
        return r, "slipstream B3i r_pass at the headline level"
    return S["load"]["search"].start, "no B3i result; the first grid rate"


def pt_b6(p: Point, store: Store, S: dict) -> tuple[dict, dict]:
    import client
    import inproc
    import mlx.core as mx

    from slipstream.backend_mlx.loader import load_model

    c, sw, L = S["b6"], p.params["switch"], S["load"]
    cfg, cfg_from = inproc_cfg(store, "slipstream")
    model, draft_name = S["model"], None
    if sw == "speculation":
        draft_name, model = c["spec_pair"]
    arms = b6_arms(sw, S)
    change = dict(arms)
    rate, rate_from = b6_rate(store, S)
    text, wmeta = load_requests(model, c["requests"] + c["warm"], REPORTING_SEED, L)
    reqs = token_requests(model, text)
    schedule = client.poisson_schedule(len(reqs), rate, REPORTING_SEED)
    draft = load_model(draft_name) if draft_name else None
    cur: dict = {}

    def model_for(dtype: str):
        if cur.get("dtype") != dtype:  # one copy of the weights in memory at a time
            cur.clear()
            mx.clear_cache()
            cur.update(dtype=dtype, lm=load_model(model, dtype))
        return cur["lm"]

    ids = None
    runs: dict[str, list[dict]] = {a: [] for a, _ in arms}
    lm = None
    for _rep, arm in rs.abba([a for a, _ in arms], c["reps"]):
        ch = change[arm]
        lm = None  # drop this frame's reference too, so a dtype switch frees the old weights
        lm = model_for(ch.get("weights", "auto"))
        ids = ids or inproc.wikitext_ids(model)
        kw = {**slipstream_kw(cfg), "evict": "lru"}  # the reference arm: tuned, cache on
        kw.update({k: v for k, v in ch.items() if k not in ("weights", "contiguous", "spec_k")})
        if "pool_dtype" in kw:
            kw["pool_dtype"] = getattr(mx, kw["pool_dtype"])
        elif "weights" in ch:
            kw["pool_dtype"] = mx.bfloat16  # one switch: the pool stays at the default dtype
        k_spec = ch.get("spec_k", 0)
        d = draft if k_spec else None
        if sw == "paged":
            prompt = ids[100_000 : 100_000 + c["b1_prompt"]]
            closed_batch(lm, [prompt[:64]], 4, **kw)  # warm-up
            if ch.get("contiguous"):
                contiguous_batch1(lm, prompt[:64], 4)
                r = contiguous_batch1(lm, prompt, c["b1_new"])
            else:
                r = closed_batch(lm, [prompt], c["b1_new"], **kw)
            runs[arm].append({"tokens_per_s": r["tokens_per_s"], "p99_ttft_s": None,
                              "ttft_s": r["batch_ttft_s"], "batch1": r})  # fmt: skip
            continue
        closed_batch(lm, inproc.prompt_windows(ids[50_000:], [64, 32]), 4, draft=d,
                     spec_k=k_spec, **kw)  # warm-up  # fmt: skip
        batch = closed_batch(lm, inproc.prompt_windows(ids, c["batch"], max(max(c["batch"]),
                                                                               inproc.STRIDE)),
                             c["new"], draft=d, spec_k=k_spec, **kw)  # fmt: skip
        pool = c["spec_kv_blocks"] if sw == "speculation" else L["kv_blocks"]
        n_blocks = blocks_at(pool, kw.get("block_size", 16))
        raw = run_slipstream_open(lm, reqs, schedule, cfg, n_blocks,
                                  build_kw={**kw, "draft": d, "spec_k": max(k_spec, 1)})
        recs = raw.pop("records")
        timed = recs[c["warm"]:]
        v = rs.slo_verdict(timed, L["search"].levels)
        ends = [r["scheduled_s"] + r["e2e_s"] for r in recs if r["e2e_s"] is not None]
        out_tok = sum(r["output_tokens"] for r in recs)
        runs[arm].append({
            "tokens_per_s": batch["tokens_per_s"], "p99_ttft_s": v["p99_ttft_s"],
            "batch": batch,
            "open_loop": {"rate": rate, "verdict": v, "requests": len(timed),
                          "output_tokens_per_s": out_tok / max(ends) if ends else None,
                          **{k: raw[k] for k in ("preemptions", "peak_live_blocks", "pool_blocks",
                                                 "steps", "pool_dtype")}},
        })  # fmt: skip
    summary = b6_summary(runs, [a for a, _ in arms])
    pk = process_peak()
    peaks = [r.get("batch", r.get("batch1", {})).get("mlx_peak_bytes") for v in runs.values()
             for r in v]  # fmt: skip
    peak = max([pk["max_rss_bytes"]] + [x for x in peaks if x])
    note = {"paged": "batch 1, one prompt: the contiguous arm is the bare model loop over a "
                     "preallocated cache (no scheduler), so the difference includes the "
                     "engine's per-step host work; no open-loop p99",
            "prefix_cache": "the BurstGPT prompts share no prefixes, so this row is the cost of "
                            "the cache without reuse; B4 measures reuse",
            "speculation": f"target {model}, draft {draft_name}",
            "weights": "the pool stays bfloat16 in both arms"}.get(sw)  # fmt: skip
    return {"switch": sw, "arms": [{"name": a, "change": ch} for a, ch in arms],
            "summary": summary, "runs": runs, "rate": rate, "rate_from": rate_from,
            "config_from": cfg_from, "workload": wmeta, "note": note,
            "throughput": "closed batch of the given lengths, output tokens per second over "
                          "the wall time from submission to the last token",
            "p99_ttft": "open loop, BurstGPT schedule in process, warm-ups dropped"}, {
        "model": model_meta(model), "engine_config": {**slipstream_kw(cfg), "evict": "lru",
                                                       "draft": draft_name},
        "seed": REPORTING_SEED, "weight_dtype": "bfloat16 unless the arm changes it",
        "pool_dtype": "bfloat16 unless the arm changes it", "memory": memory_block(peak)}


POINT_FUNCS = {
    "fake": pt_fake, "tune": pt_tune, "b1": pt_b1, "b2": pt_b2, "b4": pt_b4, "b5": pt_b5,
    "b6": pt_b6, "b7": pt_b7, "b7m": pt_b7m,
}  # fmt: skip


def point_func(p: Point):
    if p.bench == "b3":
        return {"search": pt_b3_search, "confirm": pt_b3_confirm,
                "verdict": pt_b3_verdict}[p.pid.split("-")[0]]  # fmt: skip
    if p.bench == "b3i":
        return {"search": pt_b3i_search, "memory": pt_b3i_memory,
                "verdict": pt_b3i_verdict}[p.pid.split("-")[0]]  # fmt: skip
    return POINT_FUNCS[p.bench]


def execute_point(p: Point, store: Store, size: str, quiet: dict | None, fresh: bool,
                  func=None) -> None:  # fmt: skip
    """Run one point and write its JSON. `fresh` (a run without --resume) first deletes the
    point's per-rate files, so only --resume reuses measurements of an earlier run. `func`
    replaces the function that measures the point (bench/followup.py)."""
    store.quiet = quiet
    if fresh and store.subdir(p).is_dir():
        shutil.rmtree(store.subdir(p))
    env_start = benv.snapshot()
    sampler = None
    if sys.platform == "darwin":  # the point process's own footprint (in-process engines)
        import mem

        sampler = mem.Sampler(os.getpid()).start()
    try:
        result, meta = (func or point_func(p))(p, store, SIZES[size])
    finally:
        if sampler is not None:
            sampler.stop()
    self_peak = max((b for _, b in sampler.samples), default=None) if sampler else None
    store.write(p, point_doc(p, size, quiet, env_start, result, meta, self_peak))


# orchestration
def select(args) -> list[str]:
    if args.only:
        names = [b.strip() for b in args.only.split(",") if b.strip()]
        bad = [b for b in names if b not in BENCHES + HIDDEN]
        if bad:
            raise SystemExit(f"unknown benchmark(s) {bad}; known: {', '.join(BENCHES)}")
        return [b for b in BENCHES + HIDDEN if b in names]
    if args.pass_:
        return list(PASSES[args.pass_])
    return list(BENCHES)


def run(args, size: str) -> int:
    store = Store(args.out, size)
    benches = select(args)
    store.record_plan(benches)
    failed, ran, skipped = [], 0, 0
    for b in benches:
        for p in plan(b, size):
            if args.resume and store.done(p):
                skipped += 1
                print(f"skip {p.name} (done)", flush=True)
                continue
            quiet = quiet_gate() if args.quiet else None
            t = time.perf_counter()
            print(f"run  {p.name}", flush=True)
            if p.child:
                cmd = [sys.executable, __file__, "--point", p.name, "--size", size,
                       "--out", str(args.out)] + ([] if args.resume else ["--fresh"])  # fmt: skip
                if quiet:
                    cmd += ["--quiet-gate", json.dumps(quiet)]
                rc = subprocess.run(cmd, cwd=ROOT).returncode
                if rc != 0 or not store.done(p):
                    failed.append(p.name)
            else:
                try:
                    execute_point(p, store, size, quiet, fresh=not args.resume)
                except Exception as e:  # noqa: BLE001
                    print(f"fail {p.name}: {type(e).__name__}: {e}", flush=True)
                    failed.append(p.name)
            ran += 1
            print(f"done {p.name} in {time.perf_counter() - t:.1f} s"
                  + (" (FAILED)" if p.name in failed else ""), flush=True)  # fmt: skip
    print(f"run {size}: {ran} points run, {skipped} skipped, {len(failed)} failed"
          + (f": {failed}" if failed else ""))  # fmt: skip
    status(args.out, [size], benches)
    over = [p.name for b in benches for p in plan(b, size)
            if ((store.read(p) or {}).get("memory") or {}).get("under_limit") is False]
    if over:
        print(f"run {size}: {len(over)} points went over the memory limit: {over}")
    return 1 if failed or over else 0


def status(out: Path, sizes: list[str] | None, benches: list[str] | None) -> bool:
    """Print per-benchmark progress against the recorded plans; True when complete."""
    out = Path(out)
    sizes = sizes or [s for s in SIZES if (out / s / "plan.json").is_file()]
    if not sizes:
        print(f"no plan under {out}: nothing has been run there")
        print("incomplete")
        return False
    missing, invalid, over, total, top = [], [], [], 0, 0
    for size in sizes:
        store = Store(out, size)
        if not store.plan_file().is_file():
            print(f"{size}: no plan")
            missing.append(f"{size}: no plan")
            continue
        recorded = json.loads(store.plan_file().read_text())["benches"]
        for b, pids in recorded.items():
            if benches and b not in benches:
                continue
            have = 0
            for pid in pids:
                total += 1
                doc = store.read(Point(b, pid))
                if doc is None:
                    missing.append(f"{size}/{b}/{pid}")
                    continue
                have += 1
                gaps = [k for k in REQUIRED_KEYS if k not in doc]
                envb = doc.get("environment") or {}
                if gaps or not envb.get("static") or not envb.get("start"):
                    invalid.append(f"{size}/{b}/{pid}: missing {gaps or 'environment'}")
                memd = doc.get("memory") or {}
                top = max(top, memd.get("max_process_bytes") or 0)
                if memd.get("under_limit") is False:
                    over.append(f"{size}/{b}/{pid}: {memd['max_process_bytes'] / 2**30:.2f} GiB "
                                f"(limit {memd['limit_bytes'] / 2**30:.2f} GiB)")
            print(f"{size} {b:5s} {have}/{len(pids)}")
    if top:
        print(f"largest process peak over finished points: {top / 2**30:.2f} GiB; "
              f"points over their memory limit: {len(over)}")
    for m in over:
        print(f"over memory limit {m}")
    for m in missing:
        print(f"missing {m}")
    for m in invalid:
        print(f"invalid {m}")
    ok = not missing and not invalid and total > 0
    print("complete" if ok else f"incomplete: {len(missing)} missing, {len(invalid)} invalid "
          f"of {total}")  # fmt: skip
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="slipstream benchmark runner")
    size = ap.add_mutually_exclusive_group()
    size.add_argument("--smoke", action="store_true", help="small shapes, under 3 GB")
    size.add_argument("--full", action="store_true", help="the sizes behind the reported numbers")
    ap.add_argument("--only", default=None, help="comma list of: " + ",".join(BENCHES))
    ap.add_argument("--pass", dest="pass_", choices=list(PASSES), default=None)
    ap.add_argument("--quiet", action="store_true",
                    help=f"wait for load <= {QUIET_MAX_LOAD} before points")  # fmt: skip
    ap.add_argument("--resume", action="store_true", help="skip points already written")
    ap.add_argument("--status", action="store_true", help="report progress and exit")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--point", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--size", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--quiet-gate", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--fresh", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    chosen = "smoke" if args.smoke else "full" if args.full else None
    if args.point:
        bench, pid = args.point.split("/", 1)
        size_name = args.size or chosen or "smoke"
        p = next(q for q in plan(bench, size_name) if q.pid == pid)
        quiet = json.loads(args.quiet_gate) if args.quiet_gate else None
        execute_point(p, Store(args.out, size_name), size_name, quiet, fresh=args.fresh)
        return 0
    if args.status:
        benches = select(args) if (args.only or args.pass_) else None
        return 0 if status(args.out, [chosen] if chosen else None, benches) else 1
    if chosen is None:
        raise SystemExit("choose --smoke or --full (or --status)")
    return run(args, chosen)


if __name__ == "__main__":
    raise SystemExit(main())
