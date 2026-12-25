"""F2: per-layer attention cost by variant and batch shape, per dtype, and the QN sweep (B7).

    uv run python bench/figures/fig_paged_attn.py --results results/provisional --out DIR

Bars are the time the attention path adds to a step (variant step minus the no-attention step) per
layer, median with the interquartile range: K and V projections, the cache write and the read. fp16
and bf16 are separate panels and are never mixed.
"""

from __future__ import annotations

from pathlib import Path

import figlib as fl
import numpy as np

VARIANTS = [
    ("dense", "dense SDPA (padded)", "mlx_lm"),
    ("gather", "gather + SDPA", "slipstream-gather"),
    ("kernel", "block-table kernel", "slipstream-kernel"),
    ("hybrid", "hybrid tail", "other"),
]
DTYPES = ["bfloat16", "float16"]


def layers_note(points: dict[str, dict]) -> str:
    """'8-layer step; 4 layers for B32 ...': the usual depth, then the shapes that differ."""
    layers = {s["name"]: s["layers"] for p in points.values() for s in p["result"]["decode"]}
    usual = max(layers.values(), default=0)
    other = [f"{n} layers for {name}" for name, n in layers.items() if n != usual]
    return "; ".join([f"{usual}-layer decode step", *other])


def make(results: Path, out: Path) -> list[Path]:
    pts = fl.load_points(results, "b7")
    fig, axes = fl.new_figure(ncols=3, w=4.6)
    for ax, dtype in zip(axes[0][:2], DTYPES, strict=True):
        p = pts.get(dtype)
        if not p:
            fl.no_data(ax, f"no B7 {dtype} results")
            continue
        shapes = p["result"]["decode"]
        x = np.arange(len(shapes))
        width = 0.8 / len(VARIANTS)
        for i, (key, label, color) in enumerate(VARIANTS):
            med, lo, hi = [], [], []
            for s in shapes:
                a = s["variants"].get(key, {}).get("attention_only")
                scale = 1e3 / s["layers"]
                m = a["median_ms"] * scale if a else np.nan
                med.append(m)
                lo.append(m - a["q25_ms"] * scale if a else 0)
                hi.append(a["q75_ms"] * scale - m if a else 0)
            ax.bar(x + (i - 1.5) * width, med, width, yerr=[lo, hi], capsize=2,
                   color=fl.COLORS[color], label=label)  # fmt: skip
        ax.set_xticks(x, [s["name"] for s in shapes], rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("attention path, time per layer (us)")
        ax.set_title(f"{dtype}, {p['result']['config']['steps']} steps per variant", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7)
    ax = axes[0][2]
    drew = False
    for dtype, ls in zip(DTYPES, ["-", "--"], strict=True):
        kmq = (pts.get(dtype) or {}).get("result", {}).get("kernel_max_q") or {}
        per = (kmq.get(dtype) or {}).get("per_qn") or {}
        if not per:
            continue
        qns = sorted(per, key=int)
        for key, color in (("kernel_ms", "slipstream-kernel"), ("gather_ms", "slipstream-gather")):
            ax.plot([int(q) for q in qns], [per[q][key] for q in qns], ls, marker="o",
                    color=fl.COLORS[color], label=f"{key[:-3]} {dtype}")  # fmt: skip
        drew = True
    if drew:
        ax.set_xlabel("query rows per sequence (QN)")
        ax.set_ylabel("attention path, time summed\nover the sweep shapes (ms)")
        ax.set_title("QN sweep (sets kernel_max_q)", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    else:
        fl.no_data(ax, "QN sweep not run at this size")
    return fl.save_figure(fig, out, "F2_paged_attn",
                          f"F2 attention path cost by variant and shape (B7, {layers_note(pts)})",
                          fl.provisional(pts.values()))  # fmt: skip


if __name__ == "__main__":
    fl.cli(make, __doc__)
