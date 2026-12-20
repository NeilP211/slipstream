r"""Closed-loop batch shapes for slipstream and mlx-lm, both in process.

    uv run python bench/inproc.py checkpoint --model qwen3-0.6b \
        --out results/provisional/checkpoint.json

`checkpoint` runs every engine in its own child process (so only one model is in memory at a
time), in ABBA order over two repetitions: mlx-lm, slipstream, slipstream, mlx-lm. Each child
loads its model, warms up on a small batch, then runs each shape of `SHAPES` once: all prompts
are submitted together, every request decodes `--new-tokens` tokens greedily with EOS ignored,
and the batch runs to completion. Per shape and engine it records:

  decode step ms   gaps between consecutive steps in which every request of the batch produced
                   a token, first 4 gaps dropped, median and minimum (the method of the review
                   probe, so mlx-lm's numbers can be compared with it)
  batch TTFT s     submission of the batch to the first token of its last request
  held KV bytes    slipstream: peak live blocks times bytes per block; mlx-lm: peak summed
                   `nbytes` of its prompt and generation KV caches (section 7, item 2)
  MLX peak bytes   `mx.get_peak_memory()` over the shape

Prompts are disjoint windows of the wikitext-2 raw test split, tokenized with the model's
tokenizer, the same ids for both engines (their sha256 is stored). slipstream runs with its
default scheduler settings, the prefix cache off (`evict none`) and a pool sized to the shape;
mlx-lm runs `BatchGenerator` with its defaults. Both set the same MLX cache limit.

The summary per engine is the median over repetitions. The JSON also holds the comparison of
mlx-lm's numbers with the review probe (`PROBE_R1`), the K4 early-warning verdict and the
environment before and after. Everything written by this script on a shared machine is
provisional and is labelled so.

`shapes` is the child entry point (one engine, all shapes, one JSON file).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import date
from pathlib import Path

import env as benv

from slipstream.core.plan import blocks_for

ROOT = Path(__file__).resolve().parents[1]
SHAPES: dict[str, list[int]] = {
    "B1 T128": [128],
    "B8 T128": [128] * 8,
    "B8 T1024": [1024] * 8,
    "B8 1x1024+7x128": [1024] + [128] * 7,
}
TTFT_SHAPES = ("B8 T1024", "B8 1x1024+7x128")  # batch TTFT on 8x1024 and on 1x1024 + 7x128
WARMUP = [128, 128]
WARMUP_NEW = 16
NEW_TOKENS = 64
SKIP_GAPS = 4
STRIDE = 1100  # token offset between the prompt windows of one batch (no overlap up to 1100)
BLOCK_SIZE = 16
CACHE_MB = 512
ENGINES = ("mlx_lm", "slipstream")
MEMORY_LIMIT_BYTES = 3 * 2**30

# Review probe R1 (spec section 12.1): mlx-lm 0.32.2 BatchGenerator on Qwen3-0.6B bf16, two reps.
PROBE_R1 = {
    "decode_ms": {
        "B1 T128": (14.6, 15.5),
        "B8 T128": (33.7, 34.7),
        "B8 T1024": (43.8, 46.1),
        "B8 1x1024+7x128": (36.9, 37.7),
    },
    "batch_ttft_s": {"B8 T1024": (4.15, 4.20), "B8 1x1024+7x128": (4.26, 4.24)},
}
PROBE_TOL = 0.25
K4_DECODE_LIMIT = 1.3
K4_DECODE_SHAPE, K4_TTFT_SHAPE = "B8 T1024", "B8 1x1024+7x128"


# pure statistics
def median(xs: list[float]) -> float | None:
    s = sorted(xs)
    if not s:
        return None
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def decode_step_ms(stamps: list[float], skip: int = SKIP_GAPS) -> dict | None:
    """Median and minimum gap between consecutive full-batch steps, first `skip` gaps dropped."""
    gaps = [(b - a) * 1e3 for a, b in zip(stamps, stamps[1:], strict=False)][skip:]
    if not gaps:
        return None
    return {"median_ms": median(gaps), "min_ms": min(gaps), "steps": len(gaps)}


def batch_ttft_s(t0: float, first: dict[int, float], n: int) -> dict:
    if len(first) != n or set(first) != set(range(n)):
        raise ValueError(f"only {len(first)} of {n} requests produced a first token")
    per = [first[i] - t0 for i in range(n)]
    return {"batch_s": max(per), "per_request_s": per}


def kv_bytes_per_token(layers: int, n_kv_heads: int, head_dim: int, dtype_bytes: int) -> int:
    return layers * 2 * n_kv_heads * head_dim * dtype_bytes


def needed_kv_bytes_max(lens: list[int], new_tokens: int, per_token: int) -> int:
    """KV bytes when every request of the batch holds its full prompt plus output."""
    return sum(n + new_tokens for n in lens) * per_token


def pool_blocks(lens: list[int], new_tokens: int, block_size: int) -> int:
    """Smallest pool that admits the whole batch at once: its blocks plus the 2% watermark."""
    need = sum(blocks_for(n + new_tokens + 1, block_size) for n in lens)
    n = need + 1
    while n < need + max(1, int(0.02 * n)):
        n += 1
    return n


def prompt_windows(ids: list[int], lens: list[int], stride: int = STRIDE) -> list[list[int]]:
    if len(ids) < stride * (len(lens) - 1) + max(lens):
        raise ValueError(f"token stream too short for {len(lens)} windows: {len(ids)} tokens")
    return [ids[i * stride : i * stride + n] for i, n in enumerate(lens)]


def shape_record(raw: dict, lens: list[int], new_tokens: int, per_token: int) -> dict:
    """The stored record of one shape from an engine's raw timestamps."""
    return {
        "lens": lens,
        "new_tokens": new_tokens,
        "decode": decode_step_ms(raw["stamps"]),
        "ttft": batch_ttft_s(raw["t0"], raw["first"], len(lens)),
        "held_kv_bytes_peak": raw["held_kv_bytes_peak"],
        "needed_kv_bytes_max": needed_kv_bytes_max(lens, new_tokens, per_token),
        "output_tokens": raw["output_tokens"],
        "full_length": all(c == new_tokens for c in raw["output_tokens"]),
        "mlx_peak_bytes": raw["mlx_peak_bytes"],
        "wall_s": raw["wall_s"],
        **{k: raw[k] for k in ("peak_live_blocks", "pool_blocks", "steps") if k in raw},
    }


def summarize(reps: list[dict]) -> dict:
    """Per-shape medians over repetitions; held bytes is the largest repetition."""
    out: dict = {"decode_ms": {}, "decode_ms_per_rep": {}, "batch_ttft_s": {},
                 "batch_ttft_s_per_rep": {}, "held_kv_bytes_peak": {}}  # fmt: skip
    for name in reps[0]:
        dec = [r[name]["decode"]["median_ms"] for r in reps if r[name]["decode"]]
        ttft = [r[name]["ttft"]["batch_s"] for r in reps]
        out["decode_ms"][name] = median(dec)
        out["decode_ms_per_rep"][name] = dec
        out["batch_ttft_s"][name] = median(ttft)
        out["batch_ttft_s_per_rep"][name] = ttft
        out["held_kv_bytes_peak"][name] = max(r[name]["held_kv_bytes_peak"] for r in reps)
    return out


def probe_check(mlx_summary: dict, tol: float = PROBE_TOL) -> list[dict]:
    """mlx-lm's numbers against the mean of the two review-probe repetitions."""
    rows = []
    for metric, shapes in PROBE_R1.items():
        for shape, reps in shapes.items():
            ref = sum(reps) / len(reps)
            got = mlx_summary[metric][shape]
            ratio = got / ref
            rows.append({
                "metric": metric, "shape": shape, "probe": list(reps), "probe_mean": ref,
                "measured": got, "ratio": ratio, "within": abs(ratio - 1) <= tol + 1e-12,
            })  # fmt: skip
    return rows


def k4_verdict(summary: dict) -> dict:
    """K4 (spec section 1): decode step at B8 T1024 above 1.3x mlx-lm's, or batch TTFT on
    1x1024 + 7x128 not below mlx-lm default's, means C1 is unlikely."""
    s, m = summary["slipstream"], summary["mlx_lm"]
    ratio = s["decode_ms"][K4_DECODE_SHAPE] / m["decode_ms"][K4_DECODE_SHAPE]
    ts, tm = s["batch_ttft_s"][K4_TTFT_SHAPE], m["batch_ttft_s"][K4_TTFT_SHAPE]
    decode_trips = ratio > K4_DECODE_LIMIT
    ttft_trips = not ts < tm
    return {
        "decode_shape": K4_DECODE_SHAPE,
        "decode_ms_slipstream": s["decode_ms"][K4_DECODE_SHAPE],
        "decode_ms_mlx_lm": m["decode_ms"][K4_DECODE_SHAPE],
        "decode_ratio": ratio,
        "decode_limit": K4_DECODE_LIMIT,
        "decode_trips": decode_trips,
        "ttft_shape": K4_TTFT_SHAPE,
        "ttft_s_slipstream": ts,
        "ttft_s_mlx_lm": tm,
        "ttft_ratio": ts / tm,
        "ttft_trips": ttft_trips,
        "c1_unlikely": decode_trips or ttft_trips,
    }


# engines (MLX imports stay inside, so the statistics above import on Linux)
def wikitext_ids(model_name: str) -> list[int]:
    import pyarrow.parquet as pq

    from slipstream import fetch
    from slipstream.backend_mlx import weights
    from slipstream.tokenizer import Tokenizer

    arts = fetch.load_manifest(fetch.default_manifest())
    art = next(a for a in arts if a.name == "wikitext2-test")
    path = fetch.artifact_dir(art, fetch.cache_root()) / art.files[0].path
    text = "".join(pq.read_table(path).column("text").to_pylist())
    tok = Tokenizer.from_dir(weights.model_dir(model_name))
    return tok.encode(text, add_special_tokens=False)


def prompts_sha(prompts: dict[str, list[list[int]]]) -> str:
    return hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()


class SlipstreamBench:
    def __init__(self, model: str, cache_mb: int, **engine_kw):
        from slipstream.backend_mlx.loader import load_model

        self.lm = load_model(model)
        self.cache_mb = cache_mb
        self.engine_kw = engine_kw  # build_engine options, for example attn_mode="gather"
        self.config: dict = {}

    def weight_dtype(self) -> str:
        return str(self.lm.dtype).replace("mlx.core.", "")

    def run(self, prompts: list[list[int]], new_tokens: int) -> dict:
        import mlx.core as mx

        from slipstream.backend_mlx.loader import build_engine
        from slipstream.core.scheduler import Request

        lens = [len(p) for p in prompts]
        nblocks = pool_blocks(lens, new_tokens, BLOCK_SIZE)
        eng = build_engine(self.lm, nblocks, block_size=BLOCK_SIZE, evict="none",
                           cache_mb=self.cache_mb, **self.engine_kw)  # fmt: skip
        sc, rn = eng.scheduler.cfg, eng.runner
        self.config = {
            "block_size": sc.block_size, "max_seqs": sc.max_seqs,
            "prefill_tokens_per_step": sc.prefill_tokens_per_step,
            "prefill_tokens_idle": sc.prefill_tokens_idle,
            "max_prefill_segments": sc.max_prefill_segments, "evict": sc.evict,
            "attn_mode": rn.attn_mode, "kernel_max_q": rn.kernel_max_q,
            "pool_dtype": str(rn.pool.dtype).replace("mlx.core.", ""),
            "pool": "sized per shape: batch blocks plus the 2% watermark",
            "cache_mb": self.cache_mb,
        }  # fmt: skip
        reqs = [
            Request(i, p, new_tokens, eos_ids=self.lm.eos_ids, ignore_eos=True)
            for i, p in enumerate(prompts)
        ]
        n = len(reqs)
        mx.reset_peak_memory()
        first: dict[int, float] = {}
        counts: Counter = Counter()
        stamps: list[float] = []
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
            if len(toks) == n:
                stamps.append(now)
        wall = time.perf_counter() - t0
        block_bytes = BLOCK_SIZE * rn.geometry.bytes_per_token()
        out = {
            "t0": t0, "first": first, "stamps": stamps,
            "output_tokens": [counts[i] for i in range(n)],
            "held_kv_bytes_peak": eng.peak_live_blocks * block_bytes,
            "peak_live_blocks": eng.peak_live_blocks, "pool_blocks": nblocks,
            "steps": eng.steps, "mlx_peak_bytes": int(mx.get_peak_memory()), "wall_s": wall,
        }  # fmt: skip
        del eng
        mx.clear_cache()
        return out


class MlxLmBench:
    def __init__(self, model: str, cache_mb: int, **batch_kw):
        import mlx.core as mx
        from baselines import mlx_lm_inproc

        mx.set_cache_limit(cache_mb * 2**20)
        self.mod = mlx_lm_inproc
        self.model = mlx_lm_inproc.load(model)
        self.cache_mb = cache_mb
        self.batch_kw = batch_kw  # BatchGenerator options, for example prefill_batch_size=1
        self.config: dict = {}

    def weight_dtype(self) -> str:
        return self.mod.weight_dtype(self.model)

    def run(self, prompts: list[list[int]], new_tokens: int) -> dict:
        import mlx.core as mx

        raw = self.mod.run_shape(self.model, prompts, new_tokens, **self.batch_kw)
        self.config = {**raw.pop("config"), "cache_mb": self.cache_mb}
        mx.clear_cache()
        return raw


def run_engine(engine: str, model: str, new_tokens: int, cache_mb: int) -> dict:
    """Child side: one engine, warm-up, then every shape once."""
    import mlx.core as mx

    from slipstream.backend_mlx import weights

    before = benv.snapshot()
    t = time.perf_counter()
    bench = (SlipstreamBench if engine == "slipstream" else MlxLmBench)(model, cache_mb)
    load_s = time.perf_counter() - t
    cfg = weights.load_config(weights.model_dir(model))
    dtype_bytes = {"bfloat16": 2, "float16": 2, "float32": 4}[bench.weight_dtype()]
    per_token = kv_bytes_per_token(cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, dtype_bytes)
    ids = wikitext_ids(model)
    prompts = {name: prompt_windows(ids, lens) for name, lens in SHAPES.items()}
    bench.run(prompt_windows(ids[50_000:], WARMUP), WARMUP_NEW)
    shapes = {}
    for name, lens in SHAPES.items():
        raw = bench.run(prompts[name], new_tokens)
        shapes[name] = shape_record(raw, lens, new_tokens, per_token)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    return {
        "engine": engine,
        "model": model,
        "weight_dtype": bench.weight_dtype(),
        "config": bench.config,
        "load_s": load_s,
        "kv_bytes_per_token": per_token,
        "prompts_sha256": prompts_sha(prompts),
        "shapes": shapes,
        "process": {"max_rss_bytes": rss, "mlx_peak_bytes_last_shape": int(mx.get_peak_memory())},
        "env_before": before,
        "env_after": benv.snapshot(),
    }


# checkpoint (parent side)
def run_order(reps: int) -> list[str]:
    order = []
    for i in range(reps):
        order += list(ENGINES) if i % 2 == 0 else list(reversed(ENGINES))
    return order


def checkpoint(args) -> dict:
    from slipstream import fetch

    static = benv.static_info()
    start = benv.snapshot()
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, engine in enumerate(run_order(args.reps)):
            out = Path(tmp) / f"{i}_{engine}.json"
            cmd = [sys.executable, __file__, "shapes", "--engine", engine, "--model", args.model,
                   "--new-tokens", str(args.new_tokens), "--cache-mb", str(args.cache_mb),
                   "--out", str(out)]  # fmt: skip
            print(f"[{i + 1}/{2 * args.reps}] {engine}", flush=True)
            subprocess.run(cmd, check=True)
            runs.append(json.loads(out.read_text()))
    end = benv.snapshot()
    shas = {r["prompts_sha256"] for r in runs}
    if len(shas) != 1:
        raise SystemExit(f"engines saw different prompts: {sorted(shas)}")
    bad = [(r["engine"], n) for r in runs for n, s in r["shapes"].items() if not s["full_length"]]
    if bad:
        raise SystemExit(f"requests ended before {args.new_tokens} tokens: {bad}")
    engines = {}
    for e in ENGINES:
        mine = [r for r in runs if r["engine"] == e]
        engines[e] = {
            "weight_dtype": mine[0]["weight_dtype"],
            "config": mine[0]["config"],
            **summarize([r["shapes"] for r in mine]),
            "max_rss_bytes": max(r["process"]["max_rss_bytes"] for r in mine),
            "mlx_peak_bytes": max(s["mlx_peak_bytes"] for r in mine for s in r["shapes"].values()),
        }
    art = next(a for a in fetch.load_manifest(fetch.default_manifest()) if a.name == args.model)
    max_bytes = max(max(v["max_rss_bytes"], v["mlx_peak_bytes"]) for v in engines.values())
    return {
        "provisional": True,
        "benchmark": "checkpoint",
        "date": date.today().isoformat(),
        "command": "uv run python bench/inproc.py checkpoint " + " ".join(sys.argv[2:]),
        "model": {"name": args.model, "repo": art.repo, "revision": art.revision},
        "workload": {
            "shapes": SHAPES, "ttft_shapes": list(TTFT_SHAPES), "new_tokens": args.new_tokens,
            "warmup": {"lens": WARMUP, "new_tokens": WARMUP_NEW}, "skip_gaps": SKIP_GAPS,
            "sampling": "greedy", "eos": "ignored (every request runs to new_tokens)",
            "prompts": f"wikitext-2 raw test split, model tokenizer, windows {STRIDE} tokens apart",
            "prompts_sha256": shas.pop(), "order": run_order(args.reps), "seed": None,
        },  # fmt: skip
        "environment": {
            "static": static, "start": start, "end": end,
            "swap_growth_mb": benv.swap_growth_mb(start, end),
        },  # fmt: skip
        "engines": engines,
        "probe_r1_check": probe_check(engines["mlx_lm"]),
        "k4": k4_verdict(engines),
        "memory": {"limit_bytes": MEMORY_LIMIT_BYTES, "max_process_bytes": max_bytes,
                   "under_limit": max_bytes < MEMORY_LIMIT_BYTES},  # fmt: skip
        "runs": runs,
    }


def print_summary(res: dict) -> None:
    e = res["engines"]
    print(f"{'shape':18s} {'engine':11s} {'decode ms':>10s} {'batch TTFT s':>13s} {'held MB':>9s}")
    for name in SHAPES:
        for eng in ENGINES:
            d, t = e[eng]["decode_ms"][name], e[eng]["batch_ttft_s"][name]
            h = e[eng]["held_kv_bytes_peak"][name] / 2**20
            print(f"{name:18s} {eng:11s} {d:10.2f} {t:13.3f} {h:9.1f}")
    for r in res["probe_r1_check"]:
        print(
            f"probe R1 {r['metric']:12s} {r['shape']:18s} measured {r['measured']:.3f} "
            f"probe mean {r['probe_mean']:.3f} ratio {r['ratio']:.2f} within {r['within']}"
        )
    k = res["k4"]
    print(
        f"K4 decode {k['decode_shape']}: slipstream {k['decode_ms_slipstream']:.2f} ms, "
        f"mlx-lm {k['decode_ms_mlx_lm']:.2f} ms, ratio {k['decode_ratio']:.3f} "
        f"(limit {k['decode_limit']}), trips {k['decode_trips']}"
    )
    print(
        f"K4 batch TTFT {k['ttft_shape']}: slipstream {k['ttft_s_slipstream']:.3f} s, "
        f"mlx-lm {k['ttft_s_mlx_lm']:.3f} s, trips {k['ttft_trips']}; "
        f"C1 unlikely: {k['c1_unlikely']}"
    )
    m = res["memory"]
    gib = m["max_process_bytes"] / 2**30
    print(f"max process bytes {gib:.2f} GiB, under 3 GiB: {m['under_limit']}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("checkpoint", help="both engines, ABBA, write the checkpoint JSON")
    c.add_argument("--model", default="qwen3-0.6b")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--reps", type=int, default=2)
    c.add_argument("--new-tokens", type=int, default=NEW_TOKENS)
    c.add_argument("--cache-mb", type=int, default=CACHE_MB)
    s = sub.add_parser("shapes", help="child: one engine, every shape")
    s.add_argument("--engine", choices=ENGINES, required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--new-tokens", type=int, default=NEW_TOKENS)
    s.add_argument("--cache-mb", type=int, default=CACHE_MB)
    s.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.cmd == "shapes":
        res = run_engine(a.engine, a.model, a.new_tokens, a.cache_mb)
        a.out.write_text(json.dumps(res))
        return
    res = checkpoint(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print_summary(res)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
