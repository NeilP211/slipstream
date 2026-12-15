"""Decode attention cost by pool dtype, for bfloat16 weights.

Three variants of the same decode step are timed against each other:

  dense_bf16        left-padded contiguous K and V [B, n_kv, T, D] in bfloat16 and fused SDPA
                    (no paging; what a padded-batch engine does)
  kernel_bf16_pool  paged pool in bfloat16, block-table kernel
  kernel_fp16_pool  paged pool in float16 (K and V cast on write), block-table kernel

One step, for each of LAYERS layers: write one new K and V row per sequence (bfloat16, as the
model would produce them) at the last position, attend from one bfloat16 query row per sequence
over the whole context, and feed the output into the next layer's query. One `mx.eval` per
step. The context length is fixed: every step rewrites the last position, so all timed steps
do the same work. There are no linear layers, so a step is attention plus the K and V write.

The variants are interleaved step by step (the order rotates), so machine load hits all three
alike. Reported per variant: median, quartiles, IQR and minimum of the step time.

    uv run python bench/micro/kernel_dtype.py --out results/provisional/kernel_dtype.json

Numbers written under results/provisional/ were taken on a machine that was doing other work.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import time
from datetime import date
from pathlib import Path

import mlx.core as mx
import numpy as np

from slipstream.backend_mlx.attention import check_block_tables, paged_attention
from slipstream.backend_mlx.kvpool import KVPool, slots_of

HQ, NKV, D, BS, SPAN = 16, 8, 128, 16, 4  # Qwen3-0.6B attention geometry
SCALE = D**-0.5
SHAPES = {
    "B8 T1024": [1024] * 8,
    "B32 T512": [512] * 32,
    "B8 1x4096+7x256": [4096] + [256] * 7,
}
VARIANTS = ("dense_bf16", "kernel_bf16_pool", "kernel_fp16_pool")
RULE_SHAPE, RULE_THRESHOLD = "B8 T1024", 0.10
MB = 1 << 20


class Dense:
    def __init__(self, lens: list[int], layers: int):
        self.bsz, self.tmax, self.layers = len(lens), max(lens), layers
        shape = (self.bsz, NKV, self.tmax, D)
        self.k = [mx.zeros(shape, dtype=mx.bfloat16) for _ in range(layers)]
        self.v = [mx.zeros(shape, dtype=mx.bfloat16) for _ in range(layers)]
        self.mask = None
        if min(lens) != max(lens):
            start = self.tmax - np.array(lens)
            self.mask = mx.array(np.arange(self.tmax)[None, :] >= start[:, None])[:, None, None]
        mx.eval(*self.k, *self.v)
        self.lens = lens

    def load(self, layer: int, b: int, k: mx.array, v: mx.array) -> None:
        n = self.lens[b]
        self.k[layer][b, :, self.tmax - n :] = k.transpose(1, 0, 2)
        self.v[layer][b, :, self.tmax - n :] = v.transpose(1, 0, 2)

    def arrays(self) -> list[mx.array]:
        return [*self.k, *self.v]

    def build(self, q0: mx.array, new_k: list[mx.array], new_v: list[mx.array]) -> mx.array:
        """Returns the last layer's attention output [B, HQ, D]."""
        q, t = q0, self.tmax
        for layer in range(self.layers):
            self.k[layer][:, :, t - 1 : t] = new_k[layer][:, :, None]
            self.v[layer][:, :, t - 1 : t] = new_v[layer][:, :, None]
            o = mx.fast.scaled_dot_product_attention(
                q[:, :, None], self.k[layer], self.v[layer], scale=SCALE, mask=self.mask
            )
            o = o[:, :, 0]
            q = q0 + o
        return o


class Paged:
    def __init__(self, lens: list[int], layers: int, pool_dtype: mx.Dtype, seed: int):
        self.bsz, self.layers, self.lens = len(lens), layers, lens
        blocks = [-(-n // BS) for n in lens]
        num_blocks = int(sum(blocks) * 1.25) + 1
        perm = np.random.default_rng(seed).permutation(num_blocks).tolist()
        cmax = max(blocks)
        self.table_py, at = [], 0
        for nb in blocks:  # fragmented: blocks come from a shuffled free list
            self.table_py.append(perm[at : at + nb] + [0] * (cmax - nb))
            at += nb
        self.pool = KVPool(layers, NKV, D, num_blocks, BS, pool_dtype)
        check_block_tables(self.table_py, lens, [1] * self.bsz, BS, self.pool.num_slots)
        self.table = mx.array(self.table_py, dtype=mx.int32)
        self.lens_a = mx.array(lens, dtype=mx.int32)
        last = [slots_of(r, n - 1, n, BS)[0] for r, n in zip(self.table_py, lens, strict=True)]
        self.last = mx.array(last, dtype=mx.int32)
        mx.eval(self.table, self.lens_a, self.last)

    def load(self, layer: int, b: int, k: mx.array, v: mx.array) -> None:
        slots = mx.array(slots_of(self.table_py[b], 0, self.lens[b], BS), dtype=mx.int32)
        self.pool.write(layer, slots, k, v)

    def arrays(self) -> list[mx.array]:
        return self.pool.arrays()

    def build(self, q0: mx.array, new_k: list[mx.array], new_v: list[mx.array]) -> mx.array:
        """Returns the last layer's attention output [B, HQ, D]."""
        q, pool = q0, self.pool
        for layer in range(self.layers):
            pool.write(layer, self.last, new_k[layer], new_v[layer])
            o = paged_attention(
                q[:, None], pool.k(layer), pool.v(layer), self.table, self.lens_a,
                block_size=BS, scale=SCALE, span=SPAN,
            )  # fmt: skip
            o = o[:, 0]
            q = q0 + o
        return o


def stats(seconds: list[float], layers: int) -> dict:
    ms = np.array(seconds) * 1e3
    q25, med, q75 = (float(x) for x in np.percentile(ms, [25, 50, 75]))
    return {
        "median_ms": round(med, 4),
        "q25_ms": round(q25, 4),
        "q75_ms": round(q75, 4),
        "iqr_ms": round(q75 - q25, 4),
        "min_ms": round(float(ms.min()), 4),
        "per_layer_median_us": round(med / layers * 1e3, 1),
        "steps": len(seconds),
    }


def run_shape(name: str, lens: list[int], layers: int, steps: int, warmup: int) -> dict:
    mx.clear_cache()
    mx.reset_peak_memory()
    bsz = len(lens)
    engines = {
        "dense_bf16": Dense(lens, layers),
        "kernel_bf16_pool": Paged(lens, layers, mx.bfloat16, seed=1),
        "kernel_fp16_pool": Paged(lens, layers, mx.float16, seed=1),
    }
    mx.random.seed(0)
    for layer in range(layers):  # the same K and V content for every variant
        for b, n in enumerate(lens):
            k = mx.random.normal((n, NKV, D)).astype(mx.bfloat16)
            v = (0.5 * mx.random.normal((n, NKV, D))).astype(mx.bfloat16)
            for e in engines.values():
                e.load(layer, b, k, v)
            mx.eval(*[a for e in engines.values() for a in e.arrays()])
    q0 = mx.random.normal((bsz, HQ, D)).astype(mx.bfloat16)
    new_k = [mx.random.normal((bsz, NKV, D)).astype(mx.bfloat16) for _ in range(layers)]
    new_v = [(0.5 * mx.random.normal((bsz, NKV, D))).astype(mx.bfloat16) for _ in range(layers)]
    mx.eval(q0, *new_k, *new_v)

    def step(variant: str) -> tuple[float, mx.array]:
        e = engines[variant]
        t0 = time.perf_counter()
        out = e.build(q0, new_k, new_v)
        mx.eval(out, *e.arrays())
        return time.perf_counter() - t0, out

    first = {v: step(v)[1].astype(mx.float32) for v in VARIANTS}
    diff = {
        v: float(mx.max(mx.abs(first[v] - first["dense_bf16"])))
        for v in VARIANTS
        if v != "dense_bf16"
    }
    del first
    for _ in range(warmup):
        for v in VARIANTS:
            step(v)
    times: dict[str, list[float]] = {v: [] for v in VARIANTS}
    for i in range(steps):
        for j in range(len(VARIANTS)):
            v = VARIANTS[(i + j) % len(VARIANTS)]
            times[v].append(step(v)[0])
    held_mb = (mx.get_active_memory() + mx.get_cache_memory()) / MB
    res = {v: stats(times[v], layers) for v in VARIANTS}
    med = {v: res[v]["median_ms"] for v in VARIANTS}
    out = {
        "name": name,
        "batch": bsz,
        "lens": sorted(set(lens), reverse=True),
        "context_tokens": sum(lens),
        "variants": res,
        "ratios_of_medians": {
            "kernel_bf16_pool_over_dense": round(med["kernel_bf16_pool"] / med["dense_bf16"], 3),
            "kernel_fp16_pool_over_dense": round(med["kernel_fp16_pool"] / med["dense_bf16"], 3),
            "kernel_fp16_pool_over_kernel_bf16_pool": round(
                med["kernel_fp16_pool"] / med["kernel_bf16_pool"], 3
            ),
        },
        "first_step_last_layer_max_abs_diff_vs_dense": {
            k: float(f"{x:.3g}") for k, x in diff.items()
        },
        "peak_mlx_memory_mb": round(mx.get_peak_memory() / MB, 1),
        "active_plus_cache_mb_after_timing": round(held_mb, 1),
    }
    engines.clear()
    mx.clear_cache()
    return out


def sh(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--shape", action="append", choices=list(SHAPES), help="default: all")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    load_start = os.getloadavg()
    shapes = []
    for name in args.shape or list(SHAPES):
        r = run_shape(name, SHAPES[name], args.layers, args.steps, args.warmup)
        shapes.append(r)
        v, ratio = r["variants"], r["ratios_of_medians"]
        print(
            f"{name:<16} median ms/step (IQR): dense {v['dense_bf16']['median_ms']:.2f} "
            f"({v['dense_bf16']['iqr_ms']:.2f})  kernel bf16 pool "
            f"{v['kernel_bf16_pool']['median_ms']:.2f} ({v['kernel_bf16_pool']['iqr_ms']:.2f})  "
            f"kernel fp16 pool {v['kernel_fp16_pool']['median_ms']:.2f} "
            f"({v['kernel_fp16_pool']['iqr_ms']:.2f})  | over dense: bf16 "
            f"{ratio['kernel_bf16_pool_over_dense']:.2f}x, fp16 "
            f"{ratio['kernel_fp16_pool_over_dense']:.2f}x  | peak {r['peak_mlx_memory_mb']:.0f} MB",
            flush=True,
        )

    rule = None
    by_name = {r["name"]: r for r in shapes}
    if RULE_SHAPE in by_name:
        x = by_name[RULE_SHAPE]["ratios_of_medians"]["kernel_fp16_pool_over_kernel_bf16_pool"]
        rule = {
            "shape": RULE_SHAPE,
            "fp16_pool_over_bf16_pool": x,
            "fp16_pool_faster_by": round(1 - x, 3),
            "threshold": RULE_THRESHOLD,
            "speed_criterion_met": (1 - x) >= RULE_THRESHOLD,
            "note": "the float16 pool also needs the round-trip guard of "
            "tests/metal/test_pool_dtype.py before it can be the default",
        }
    # ru_maxrss (bytes on macOS) does not include Metal buffers, so MLX's own counters are the
    # ones that matter for the 3 GB budget; both are recorded.
    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / MB
    peak_mb = max(
        max(r["peak_mlx_memory_mb"], r["active_plus_cache_mb_after_timing"]) for r in shapes
    )
    doc = {
        "schema": "slipstream.bench.kernel_dtype/v1",
        "provisional": True,
        "date": date.today().isoformat(),
        "git_sha": sh("git", "-C", str(root), "rev-parse", "--short", "HEAD"),
        "git_dirty": bool(
            sh("git", "-C", str(root), "status", "--porcelain", "--untracked-files=no")
        ),
        "mlx_version": mx.__version__,
        "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"),
        "os": platform.platform(),
        "loadavg_start": [round(x, 2) for x in load_start],
        "loadavg_end": [round(x, 2) for x in os.getloadavg()],
        "config": {
            "layers": args.layers,
            "query_heads": HQ,
            "kv_heads": NKV,
            "head_dim": D,
            "block_size": BS,
            "span": SPAN,
            "steps": args.steps,
            "warmup": args.warmup,
            "weight_dtype": "bfloat16",
            "interleaved": True,
            "step": "per layer: write one K and V row per sequence, one query row per sequence "
            "attends over the whole context; one eval per step; no linear layers",
        },
        "shapes": shapes,
        "pool_dtype_rule": rule,
        "peak_mlx_memory_mb": peak_mb,
        "max_rss_mb_without_metal_buffers": round(max_rss_mb, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"peak MLX memory {peak_mb:.0f} MB, max RSS {max_rss_mb:.0f} MB -> {args.out}")
    if rule:
        print(
            f"pool dtype rule at {RULE_SHAPE}: float16 pool is {rule['fp16_pool_faster_by']:+.1%} "
            f"faster than bfloat16 pool (needs {RULE_THRESHOLD:.0%}): "
            f"{'met' if rule['speed_criterion_met'] else 'not met'}"
        )
    if peak_mb + max_rss_mb >= 3 * 1024:
        raise SystemExit("memory went past 3 GB")


if __name__ == "__main__":
    main()
