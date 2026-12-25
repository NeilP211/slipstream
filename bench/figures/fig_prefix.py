"""F4: prefix cache on the Mooncake traces: TTFT and computed tokens with the cache on and off,
and hit ratio against cache size for lru and fifo (B4).

    uv run python bench/figures/fig_prefix.py --results results/provisional --out DIR
"""

from __future__ import annotations

from pathlib import Path

import figlib as fl
import numpy as np

ARMS = [("cache_on", "cache on (lru)", "slipstream-kernel"), ("cache_off", "cache off", "grey")]


def make(results: Path, out: Path) -> list[Path]:
    pts = fl.load_points(results, "b4")
    fig, axes = fl.new_figure(ncols=3, w=4.4)
    ax_ttft, ax_comp, ax_hit = axes[0]
    traces = sorted(pts)
    if not traces:
        for ax in axes[0]:
            fl.no_data(ax, "no B4 results")
    x = np.arange(len(traces))
    w = 0.38
    for i, (arm, label, color) in enumerate(ARMS):
        rows = [pts[t]["result"]["on_off"][arm] for t in traces]
        p50 = [r["ttft_s"]["p50"] for r in rows]
        p99 = [r["ttft_s"]["p99"] for r in rows]
        off = (i - 0.5) * w
        ax_ttft.bar(x + off, p99, w, color=fl.COLORS[color], alpha=0.45, label=f"{label} p99")
        ax_ttft.bar(x + off, p50, w, color=fl.COLORS[color], label=f"{label} p50")
        ax_comp.bar(x + off, [r["totals"]["computed_tokens"] for r in rows], w,
                    color=fl.COLORS[color], label=label)  # fmt: skip
    for ax, ylabel in ((ax_ttft, "time to first token (s)"), (ax_comp, "prompt tokens computed")):
        ax.set_xticks(x, traces)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        if traces:
            ax.set_ylim(top=1.45 * ax.get_ylim()[1])  # room for the legend
            ax.legend(fontsize=7)
    for t, marker in zip(traces, ["o", "s", "^", "v"], strict=False):
        sweep = pts[t]["result"]["sweep"]
        sizes = sorted({r["cache_blocks"] for r in sweep if r["cache_blocks"] is not None})
        pos = {s: k for k, s in enumerate(sizes)}
        pos[None] = len(sizes)
        for policy, color in (("lru", "slipstream-kernel"), ("fifo", "yellow")):
            rr = sorted((pos[r["cache_blocks"]], r["hit_ratio"]) for r in sweep
                        if r["evict"] == policy)  # fmt: skip
            if rr:
                xs, ys = zip(*rr, strict=True)
                ax_hit.plot(xs, ys, marker=marker, color=fl.COLORS[color], label=f"{t} {policy}")
        labels = [str(s) for s in sizes] + (["pool"] if any(r["cache_blocks"] is None
                                                               for r in sweep) else [])  # fmt: skip
        ax_hit.set_xticks(range(len(labels)), labels)
    if traces:
        ax_hit.set_xlabel("cache_blocks (unreferenced blocks kept)")
        ax_hit.set_ylabel("hit ratio (cached / prompt tokens)")
        ax_hit.grid(alpha=0.3)
        ax_hit.legend(fontsize=7)
        r0 = pts[traces[0]]["result"]
        n = len(r0["on_off"]["cache_on"]["rows"])
        fl.footer(fig, [f"Mooncake FAST25 traces, first {n} calls, lengths divided by "
                        f"{r0['conversion']['scale']} (a 512-token hash block is "
                        f"{r0['conversion']['block_tokens']} tokens); tokenizer "
                        f"{r0['tokenizer']}. One run per arm.",
                        "On and off replay the trace's arrival times, so their time to first token "
                        "includes the wait in the queue; the sweep has one call in flight and no "
                        "queue."])  # fmt: skip
    return fl.save_figure(fig, out, "F4_prefix", "F4 prefix cache on Mooncake traces (B4)",
                          fl.provisional(pts.values()))  # fmt: skip


if __name__ == "__main__":
    fl.cli(make, __doc__)
