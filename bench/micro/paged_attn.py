"""Attention path micro-benchmark (B7): dense, gather, kernel and hybrid tail, per dtype.

Each variant runs the same decode step of an L-layer stack with the Qwen3-0.6B attention shape
(16 query heads on 8 KV heads, head dim 128, hidden 1024, block size 16). Per layer: q, k, v
projections of every row, write the new K and V rows, attention, output projection, residual.
One `mx.eval` per step. The context is fixed: every step rewrites the last QN positions of each
sequence, so all timed steps do the same work.

  noattn  the same step with attention replaced by the identity (o = q). Nothing reads K and V
          then, so MLX evaluates neither their projections nor a cache write. Subtracting it
          leaves the cost of the attention path: K and V projections, the write into the cache,
          and the read with its softmax. The fields named `attention_only` hold that sum
  dense   left-padded contiguous K and V [B, n_kv, Tmax, D], fused SDPA (no paging; what a
          padded-batch engine does)
  gather  paged pool, `gather_attention` (mx.take of a [B, T] slot matrix, then fused SDPA)
  kernel  paged pool, `paged_attention` (block-table JIT kernels)
  hybrid  full blocks in the pool, the partial last block in a contiguous per-sequence tail
          buffer, one kernel pair that reads both (QN 1 only). The step never flushes a full
          tail into the pool, which a real hybrid does once every block_size steps, so this is
          a lower bound on its cost.

Part 1: the seven decode shapes of the design log (QN 1), every variant, float16 and bfloat16.
Part 2: the QN sweep (QN in 1, 2, 5, 9) for dense, gather and kernel on two shapes, both dtypes;
it sets `kernel_max_q`, the largest swept QN up to which the kernel's attention-only cost is not
above the gather's on the sum of the sweep shapes.

Variants of one configuration are interleaved round by round (the order rotates), so machine
load hits all of them alike. Stored per variant: median, quartiles and IQR of the whole-step
time and of the attention-only difference (variant minus noattn in the same round).

The layer count is 8 unless the padded dense cache of a shape would pass 1 GB, then fewer; the
count is recorded per shape and per-layer numbers divide by it.

    uv run python bench/micro/paged_attn.py --out results/provisional/paged_attn.json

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

from slipstream.backend_mlx.attention import (
    check_block_tables,
    gather_attention,
    paged_attention,
)
from slipstream.backend_mlx.kvpool import KVPool, slots_of

HQ, NKV, D, HID, BS, SPAN = 16, 8, 128, 1024, 16, 4
G = HQ // NKV
SCALE = D**-0.5
MAX_LAYERS, DENSE_BUDGET_MB = 8, 1024
MB = 1 << 20
SHAPES = {
    "B1 T1024": [1024],
    "B1 T4096": [4096],
    "B8 T1024": [1024] * 8,
    "B8 T2048": [2048] * 8,
    "B32 T512": [512] * 32,
    "B8 1x4096+7x256": [4096] + [256] * 7,
    "B32 2x2048+30x128": [2048] * 2 + [128] * 30,
}
QN_SWEEP = (1, 2, 5, 9)
QN_SHAPES = ("B8 T1024", "B8 1x4096+7x256")
DTYPES = {"float16": mx.float16, "bfloat16": mx.bfloat16}
DECODE_VARIANTS = ("noattn", "dense", "gather", "kernel", "hybrid")
QN_VARIANTS = ("noattn", "dense", "gather", "kernel")

# Hybrid tail kernels. Same two-kernel scheme as attention.py for one query row: positions in
# the first nfull = (len - 1) / BS blocks are read from the pool through the table, the rest
# (1 to BS positions) from the tail buffer [n_kv, B * BS, D], where sequence b owns slots
# b * BS .. b * BS + BS - 1.
_HYB_SCORES = """
    uint t = thread_position_in_grid.x;
    uint hk = thread_position_in_grid.y;
    uint b = thread_position_in_grid.z;
    uint cmax = table_shape[1];
    uint tpad = cmax * BS;
    size_t ns = kpool_shape[1];
    size_t nt = ktail_shape[1];
    int len = lens[b];
    int nfull = (len - 1) / BS;
    int cb = int(t) / BS;
    float sc = scale[0];
    bool live = int(t) < len;
    for (int g = 0; g < G; ++g) {
        size_t row = size_t(b) * HQ + hk * G + g;
        float s = -INFINITY;
        if (live) {
            size_t qo = row * D;
            float acc = 0.0f;
            if (cb < nfull) {
                size_t base = (size_t(hk) * ns + size_t(table[b * cmax + cb]) * BS + (t % BS)) * D;
                for (int d = 0; d < D; ++d) acc += float(q[qo + d]) * float(kpool[base + d]);
            } else {
                size_t base = (size_t(hk) * nt + size_t(b) * BS + (t % BS)) * D;
                for (int d = 0; d < D; ++d) acc += float(q[qo + d]) * float(ktail[base + d]);
            }
            s = acc * sc;
        }
        scores[row * tpad + t] = s;
    }
"""
_HYB_WSUM = """
    uint d = thread_position_in_grid.x;
    uint c = thread_position_in_grid.y;
    uint r = thread_position_in_grid.z;
    uint hq = r % HQ;
    uint b = r / HQ;
    uint hk = hq / G;
    uint cmax = table_shape[1];
    uint tpad = cmax * BS;
    uint nc = (cmax + SPAN - 1) / SPAN;
    size_t ns = vpool_shape[1];
    size_t nt = vtail_shape[1];
    int len = lens[b];
    int nfull = (len - 1) / BS;
    float acc = 0.0f;
    for (int j = 0; j < SPAN; ++j) {
        int cb = int(c) * SPAN + j;
        int n = clamp(len - cb * BS, 0, BS);
        if (n == 0) break;
        size_t po = size_t(r) * tpad + cb * BS;
        if (cb < nfull) {
            size_t base = (size_t(hk) * ns + size_t(table[b * cmax + cb]) * BS) * D + d;
            for (int t = 0; t < n; ++t) acc += p[po + t] * float(vpool[base + size_t(t) * D]);
        } else {
            size_t base = (size_t(hk) * nt + size_t(b) * BS) * D + d;
            for (int t = 0; t < n; ++t) acc += p[po + t] * float(vtail[base + size_t(t) * D]);
        }
    }
    part[(size_t(r) * nc + c) * D + d] = acc;
"""
_hyb_scores = mx.fast.metal_kernel(
    name="hybrid_scores",
    input_names=["q", "kpool", "ktail", "table", "lens", "scale"],
    output_names=["scores"],
    source=_HYB_SCORES,
)
_hyb_wsum = mx.fast.metal_kernel(
    name="hybrid_wsum",
    input_names=["p", "vpool", "vtail", "table", "lens"],
    output_names=["part"],
    source=_HYB_WSUM,
)


def hybrid_attention(q, kpool, vpool, ktail, vtail, table, lens, scale_arr):
    """q [B, HQ, D] -> [B, HQ, D] in q's dtype."""
    bsz = q.shape[0]
    cmax = table.shape[1]
    tpad, nc = cmax * BS, (cmax + SPAN - 1) // SPAN
    template = [("G", G), ("HQ", HQ), ("D", D), ("BS", BS)]
    (scores,) = _hyb_scores(
        inputs=[q.astype(mx.float32), kpool, ktail, table, lens, scale_arr],
        template=template,
        grid=(tpad, NKV, bsz),
        threadgroup=(64, 1, 1),
        output_shapes=[(bsz, HQ, tpad)],
        output_dtypes=[mx.float32],
    )
    p = mx.softmax(scores, axis=-1)
    (part,) = _hyb_wsum(
        inputs=[p, vpool, vtail, table, lens],
        template=[*template, ("SPAN", SPAN)],
        grid=(D, nc, bsz * HQ),
        threadgroup=(128, 1, 1),
        output_shapes=[(bsz, HQ, nc, D)],
        output_dtypes=[mx.float32],
    )
    return mx.sum(part, axis=2).astype(q.dtype)


def layers_for(lens: list[int]) -> int:
    dense_mb = len(lens) * max(lens) * NKV * D * 2 * 2 / MB  # K and V, 2 bytes per value
    return max(1, min(MAX_LAYERS, int(DENSE_BUDGET_MB // dense_mb)))


class Setup:
    """Weights, inputs and every variant's KV storage for one (shape, QN, dtype)."""

    def __init__(self, lens: list[int], qn: int, dtype: mx.Dtype, layers: int, variants):
        self.lens, self.qn, self.dtype, self.layers = lens, qn, dtype, layers
        self.bsz, self.tmax = len(lens), max(lens)
        bsz, tmax = self.bsz, self.tmax
        mx.random.seed(0)

        def w(*shape):
            return (0.02 * mx.random.normal(shape)).astype(dtype)

        self.w = [(w(HID, HQ * D), w(HID, NKV * D), w(HID, NKV * D), w(HQ * D, HID)) for _ in
                  range(layers)]  # fmt: skip
        self.x0 = mx.random.normal((bsz * qn, HID)).astype(dtype)
        self.scale_arr = mx.array([SCALE], dtype=mx.float32)

        # dense: left padded, every sequence ends at tmax
        self.dense_k = self.dense_v = None
        if "dense" in variants:
            shape = (bsz, NKV, tmax, D)
            self.dense_k = [mx.zeros(shape, dtype=dtype) for _ in range(layers)]
            self.dense_v = [mx.zeros(shape, dtype=dtype) for _ in range(layers)]
            if min(lens) == max(lens):
                self.dense_mask = "causal" if qn > 1 else None
            else:
                t = np.arange(tmax)[None, None, :]
                start = (tmax - np.array(lens))[:, None, None]
                last = tmax - qn + np.arange(qn)[None, :, None]
                self.dense_mask = mx.array((t >= start) & (t <= last))[:, None]

        # paged pool, shared by gather, kernel and hybrid; fragmented tables
        blocks = [-(-n // BS) for n in lens]
        num_blocks = int(sum(blocks) * 1.25) + 1
        perm = np.random.default_rng(1).permutation(num_blocks).tolist()
        cmax = max(blocks)
        self.table_py, at = [], 0
        for nb in blocks:
            self.table_py.append(perm[at : at + nb] + [0] * (cmax - nb))
            at += nb
        check_block_tables(self.table_py, lens, [qn] * bsz, BS, num_blocks * BS)
        self.pool = KVPool(layers, NKV, D, num_blocks, BS, dtype)
        self.table = mx.array(self.table_py, dtype=mx.int32)
        self.lens_a = mx.array(lens, dtype=mx.int32)
        new = [
            s for r, n in zip(self.table_py, lens, strict=True) for s in slots_of(r, n - qn, n, BS)
        ]
        self.new_slots = mx.array(new, dtype=mx.int32)

        # hybrid tail [n_kv, B * BS, D]
        self.tail_k = self.tail_v = None
        if "hybrid" in variants:
            self.tail_k = [mx.zeros((NKV, bsz * BS, D), dtype=dtype) for _ in range(layers)]
            self.tail_v = [mx.zeros((NKV, bsz * BS, D), dtype=dtype) for _ in range(layers)]
            self.tail_new = mx.array([b * BS + (n - 1) % BS for b, n in enumerate(lens)],
                                     dtype=mx.int32)  # fmt: skip

        mx.eval(self.w, self.x0, self.table, self.lens_a, self.new_slots)
        self._load()

    def _load(self) -> None:
        """The same K and V content in every storage."""
        mx.random.seed(123)
        for layer in range(self.layers):
            for b, n in enumerate(self.lens):
                k = mx.random.normal((n, NKV, D)).astype(self.dtype)
                v = (0.5 * mx.random.normal((n, NKV, D))).astype(self.dtype)
                slots = mx.array(slots_of(self.table_py[b], 0, n, BS), dtype=mx.int32)
                self.pool.write(layer, slots, k, v)
                if self.dense_k is not None:
                    self.dense_k[layer][b, :, self.tmax - n :] = k.transpose(1, 0, 2)
                    self.dense_v[layer][b, :, self.tmax - n :] = v.transpose(1, 0, 2)
                if self.tail_k is not None:
                    nfull = (n - 1) // BS * BS
                    tslots = mx.arange(b * BS, b * BS + n - nfull, dtype=mx.int32)
                    self.tail_k[layer][:, tslots] = k[nfull:].transpose(1, 0, 2)
                    self.tail_v[layer][:, tslots] = v[nfull:].transpose(1, 0, 2)
                mx.eval(*self.arrays())

    def arrays(self) -> list[mx.array]:
        out = self.pool.arrays()
        if self.dense_k is not None:
            out += self.dense_k + self.dense_v
        if self.tail_k is not None:
            out += self.tail_k + self.tail_v
        return out

    def step(self, variant: str) -> mx.array:
        bsz, qn, tmax = self.bsz, self.qn, self.tmax
        x = self.x0
        for layer in range(self.layers):
            wq, wk, wv, wo = self.w[layer]
            q = (x @ wq).reshape(bsz, qn, HQ, D)
            k = (x @ wk).reshape(bsz * qn, NKV, D)
            v = (x @ wv).reshape(bsz * qn, NKV, D)
            if variant == "noattn":
                o = q
            elif variant == "dense":
                kk = k.reshape(bsz, qn, NKV, D).transpose(0, 2, 1, 3)
                vv = v.reshape(bsz, qn, NKV, D).transpose(0, 2, 1, 3)
                self.dense_k[layer][:, :, tmax - qn :] = kk
                self.dense_v[layer][:, :, tmax - qn :] = vv
                o = mx.fast.scaled_dot_product_attention(
                    q.transpose(0, 2, 1, 3), self.dense_k[layer], self.dense_v[layer],
                    scale=SCALE, mask=self.dense_mask,
                ).transpose(0, 2, 1, 3)  # fmt: skip
            elif variant in ("gather", "kernel"):
                self.pool.write(layer, self.new_slots, k, v)
                fn = gather_attention if variant == "gather" else paged_attention
                o = fn(
                    q, self.pool.k(layer), self.pool.v(layer), self.table, self.lens_a,
                    block_size=BS, scale=SCALE,
                )  # fmt: skip
            elif variant == "hybrid":
                self.tail_k[layer][:, self.tail_new] = k.transpose(1, 0, 2)
                self.tail_v[layer][:, self.tail_new] = v.transpose(1, 0, 2)
                o = hybrid_attention(
                    q[:, 0], self.pool.k(layer), self.pool.v(layer), self.tail_k[layer],
                    self.tail_v[layer], self.table, self.lens_a, self.scale_arr,
                )[:, None]  # fmt: skip
            else:
                raise ValueError(variant)
            x = o.reshape(bsz * qn, HQ * D) @ wo + x
        return x


def stats(values_ms: np.ndarray, layers: int) -> dict:
    q25, med, q75 = (float(x) for x in np.percentile(values_ms, [25, 50, 75]))
    return {
        "median_ms": round(med, 4),
        "q25_ms": round(q25, 4),
        "q75_ms": round(q75, 4),
        "iqr_ms": round(q75 - q25, 4),
        "per_layer_median_us": round(med / layers * 1e3, 1),
    }


def run_config(name, lens, qn, dtype_name, variants, steps, warmup) -> dict:
    mx.clear_cache()
    mx.reset_peak_memory()
    dtype = DTYPES[dtype_name]
    layers = layers_for(lens)
    s = Setup(lens, qn, dtype, layers, variants)

    def timed(variant: str, s: Setup = s) -> tuple[float, mx.array]:
        t0 = time.perf_counter()
        out = s.step(variant)
        mx.eval(out, *s.arrays())
        return time.perf_counter() - t0, out

    first = {v: timed(v)[1].astype(mx.float32) for v in variants}
    diff = {
        v: float(f"{float(mx.max(mx.abs(first[v] - first['dense']))):.3g}")
        for v in variants
        if v not in ("noattn", "dense")
    }
    del first
    for _ in range(warmup):
        for v in variants:
            timed(v)
    times = {v: [] for v in variants}
    for i in range(steps):
        for j in range(len(variants)):
            v = variants[(i + j) % len(variants)]
            times[v].append(timed(v)[0] * 1e3)
    t = {v: np.array(times[v]) for v in variants}
    res = {}
    for v in variants:
        res[v] = {"step": stats(t[v], layers)}
        if v != "noattn":
            res[v]["attention_only"] = stats(t[v] - t["noattn"], layers)
    att = {v: res[v]["attention_only"]["median_ms"] for v in variants if v != "noattn"}
    ratios = {
        f"{v}_over_dense": round(att[v] / att["dense"], 3) for v in att if v != "dense"
    }
    out = {
        "name": name,
        "dtype": dtype_name,
        "qn": qn,
        "batch": len(lens),
        "lens": sorted(set(lens), reverse=True),
        "context_tokens": sum(lens),
        "layers": layers,
        "steps": steps,
        "warmup": warmup,
        "variants": res,
        "attention_only_ratio_of_medians": ratios,
        "first_step_max_abs_diff_vs_dense": diff,
        "peak_mlx_memory_mb": round(mx.get_peak_memory() / MB, 1),
    }
    del s, timed
    mx.clear_cache()
    return out


def kernel_max_q(sweep: list[dict]) -> dict:
    """Per dtype: the largest swept QN such that, for it and every smaller swept QN, the
    kernel's attention-only median summed over the sweep shapes is not above the gather's."""
    out = {}
    for dtype_name in DTYPES:
        rows = [r for r in sweep if r["dtype"] == dtype_name]
        if not rows:
            continue
        per_qn, best, ok = {}, 1, True
        for qn in QN_SWEEP:
            sel = [r for r in rows if r["qn"] == qn]
            if not sel:
                continue
            kern = sum(r["variants"]["kernel"]["attention_only"]["median_ms"] for r in sel)
            gath = sum(r["variants"]["gather"]["attention_only"]["median_ms"] for r in sel)
            per_qn[str(qn)] = {
                "kernel_ms": round(kern, 4),
                "gather_ms": round(gath, 4),
                "kernel_over_gather": round(kern / gath, 3),
            }
            ok = ok and kern <= gath
            if ok:
                best = qn
        out[dtype_name] = {"kernel_max_q": best, "per_qn": per_qn, "shapes": list(QN_SHAPES)}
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
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--dtype", action="append", choices=list(DTYPES), help="default: both")
    ap.add_argument("--shape", action="append", choices=list(SHAPES), help="default: all")
    ap.add_argument("--skip-sweep", action="store_true", help="omit the QN sweep")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    load_start = os.getloadavg()
    dtypes = args.dtype or list(DTYPES)
    shapes = args.shape or list(SHAPES)
    decode, sweep = [], []
    for dt in dtypes:
        for name in shapes:
            r = run_config(name, SHAPES[name], 1, dt, DECODE_VARIANTS, args.steps, args.warmup)
            decode.append(r)
            a = {v: r["variants"][v]["attention_only"]["per_layer_median_us"] for v in
                 DECODE_VARIANTS[1:]}  # fmt: skip
            kd = r["attention_only_ratio_of_medians"]["kernel_over_dense"]
            print(
                f"{dt:<8} {name:<18} L{r['layers']} attention us/layer (median): "
                + "  ".join(f"{v} {a[v]:.0f}" for v in a)
                + f"  | kernel/dense {kd:.2f}  | peak {r['peak_mlx_memory_mb']:.0f} MB",
                flush=True,
            )
        if args.skip_sweep:
            continue
        for name in QN_SHAPES:
            for qn in QN_SWEEP:
                r = run_config(name, SHAPES[name], qn, dt, QN_VARIANTS, args.steps, args.warmup)
                sweep.append(r)
                a = {v: r["variants"][v]["attention_only"]["median_ms"] for v in QN_VARIANTS[1:]}
                print(
                    f"{dt:<8} {name:<18} QN{qn} attention ms/step (median): "
                    + "  ".join(f"{v} {a[v]:.2f}" for v in a)
                    + f"  | peak {r['peak_mlx_memory_mb']:.0f} MB",
                    flush=True,
                )

    max_q = kernel_max_q(sweep)
    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / MB
    peak_mb = max(r["peak_mlx_memory_mb"] for r in decode + sweep)
    doc = {
        "schema": "slipstream.bench.paged_attn/v1",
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
            "query_heads": HQ,
            "kv_heads": NKV,
            "head_dim": D,
            "hidden": HID,
            "block_size": BS,
            "span": SPAN,
            "max_layers": MAX_LAYERS,
            "dense_budget_mb": DENSE_BUDGET_MB,
            "steps": args.steps,
            "warmup": args.warmup,
            "interleaved": True,
            "pool_dtype": "same as the weight dtype",
            "attention_only": "per round: variant step time minus noattn step time",
        },
        "decode": decode,
        "qn_sweep": sweep,
        "kernel_max_q": max_q,
        "peak_mlx_memory_mb": peak_mb,
        "max_rss_mb_without_metal_buffers": round(max_rss_mb, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n")
    for dt, m in max_q.items():
        ratios = ", ".join(f"QN{q} {x['kernel_over_gather']:.2f}" for q, x in m["per_qn"].items())
        print(f"kernel_max_q {dt}: {m['kernel_max_q']} (kernel over gather: {ratios})")
    print(f"peak MLX memory {peak_mb:.0f} MB, max RSS {max_rss_mb:.0f} MB -> {args.out}")
    if peak_mb + max_rss_mb >= 3 * 1024:
        raise SystemExit("memory went past 3 GB")


if __name__ == "__main__":
    main()
