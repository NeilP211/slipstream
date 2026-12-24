"""F6: KV memory, slipstream with a right-sized pool against mlx-lm: needed, held and footprint
delta on the B3i schedule, and held KV bytes against batch size on the B1 mixed workload.

    uv run python bench/figures/fig_memory.py --results results/provisional --out DIR
"""

from __future__ import annotations

from pathlib import Path

import figlib as fl
import numpy as np

MIB = 2.0**20
KINDS = [("needed_bytes", "needed"), ("held_bytes", "held"),
         ("footprint_delta_bytes", "footprint delta")]  # fmt: skip


def make(results: Path, out: Path) -> list[Path]:
    b3i = fl.load_points(results, "b3i")
    b1 = fl.load_points(results, "b1")
    fig, axes = fl.new_figure(ncols=2, w=5.0)
    ax_m, ax_b = axes[0]
    mem = (b3i.get("verdict") or {}).get("result", {}).get("memory", {})
    engines = [("slipstream", "slipstream-kernel"), ("mlx_lm", "mlx_lm")]
    if all(e in mem for e, _ in engines):
        x = np.arange(len(KINDS))
        for i, (eng, color) in enumerate(engines):
            ys = [mem[eng][k] / MIB for k, _ in KINDS]
            bars = ax_m.bar(x + (i - 0.5) * 0.38, ys, 0.38, color=fl.COLORS[color],
                            label=fl.ENGINE_LABELS[color])  # fmt: skip
            ax_m.bar_label(bars, fmt="%.0f", fontsize=6)
        ax_m.set_xticks(x, [label for _, label in KINDS])
        ax_m.set_ylabel("MiB")
        ms = (b3i.get("memory-slipstream") or {}).get("result", {})
        rs = ms.get("right_sized", {})
        ax_m.set_title(f"B3i at {ms.get('rate')} req/s, prefix cache off; slipstream pool "
                       f"{rs.get('pool_blocks')} blocks", fontsize=8)  # fmt: skip
        ax_m.grid(axis="y", alpha=0.3)
        ax_m.legend(fontsize=7)
    else:
        fl.no_data(ax_m, "no B3i memory results")
    drew = False
    for eng in ("slipstream-kernel", "slipstream-gather", "mlx_lm"):
        rows = []
        for p in b1.values():
            r = p["result"]
            if r["engine"] == eng and r["variant"] == "mixed":
                rows += [(int(b), v["held_kv_bytes_peak"] / MIB) for b, v in r["batches"].items()
                         if v.get("held_kv_bytes_peak") is not None]  # fmt: skip
        if rows:
            xs, ys = zip(*sorted(rows), strict=True)
            ax_b.plot(xs, ys, marker="o", color=fl.COLORS[eng], label=fl.ENGINE_LABELS[eng])
            drew = True
    if drew:
        ax_b.set_xscale("log", base=2)
        ax_b.get_xaxis().set_major_formatter("{x:g}")
        ax_b.set_xlabel("batch size")
        ax_b.set_ylabel("held KV at peak (MiB)")
        ax_b.set_title("B1 mixed lengths (one long prompt, the rest short)", fontsize=8)
        ax_b.grid(alpha=0.3)
        ax_b.legend(fontsize=7)
    else:
        fl.no_data(ax_b, "no B1 mixed results with held KV bytes")
    pts = {f"b3i/{n}": p for n, p in b3i.items()} | {f"b1/{n}": p for n, p in b1.items()}
    fl.footer(fig, [f"Flag, {x}" for x in fl.run_flags(pts)])
    return fl.save_figure(fig, out, "F6_memory", "F6 KV memory (B3i, B1)",
                          fl.provisional([*b3i.values(), *b1.values()]))  # fmt: skip


if __name__ == "__main__":
    fl.cli(make, __doc__)
