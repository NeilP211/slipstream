"""F5: speculative decoding speed-up against concurrency for each K and pair, with acceptance
rates (B5).

    uv run python bench/figures/fig_spec.py --results results/provisional --out DIR

Speed-up is tokens per second over the same engine without a draft at the same batch and
temperature, median over repetitions.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import figlib as fl

K_COLORS = {1: "llama-server", 2: "slipstream-kernel", 4: "mlx_lm", 7: "other"}
PAIR_STYLES = ["-", "--", ":"]


def data(results: Path) -> tuple[dict, list[dict]]:
    """{temperature: {(pair, k): [(batch, speedup, acceptance, tokens per iteration)]}}."""
    pts = fl.load_points(results, "b5")
    acc: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for p in pts.values():
        r = p["result"]
        pair = f"{r['pair']} ({r['draft']} -> {r['target']})"
        for row in r["rows"]:
            if row["k"] is None:
                continue
            spec = row.get("spec") or {}
            acc[row["temperature"]][(pair, row["k"])][row["batch"]].append(
                (row["speedup"], spec.get("acceptance_rate"), spec.get("tokens_per_iteration")))
    out = {}
    for t, groups in acc.items():
        out[t] = {}
        for key, by_b in groups.items():
            out[t][key] = [(b, *(fl.median(v[i] for v in vals) for i in range(3)))
                           for b, vals in sorted(by_b.items())]  # fmt: skip
    return out, list(pts.values())


def make(results: Path, out: Path) -> list[Path]:
    d, pts = data(results)
    temps = sorted(d) or [0.0]
    fig, axes = fl.new_figure(ncols=len(temps), nrows=2, w=4.8, h=3.2)
    for j, t in enumerate(temps):
        ax_s, ax_a = axes[0][j], axes[1][j]
        groups = d.get(t, {})
        if not groups:
            fl.no_data(ax_s, "no B5 results")
            fl.no_data(ax_a, "no B5 results")
            continue
        pairs = sorted({p for p, _ in groups})
        for (pair, k), rows in sorted(groups.items()):
            b, sp, ac, _ = zip(*rows, strict=True)
            style = PAIR_STYLES[pairs.index(pair) % len(PAIR_STYLES)]
            color = fl.COLORS[K_COLORS.get(k, "grey")]
            ax_s.plot(b, sp, style, marker="o", color=color, label=f"{pair} K={k}")
            ax_a.plot(b, ac, style, marker="o", color=color, label=f"{pair} K={k}")
        ax_s.axhline(1.0, color=fl.COLORS["grey"], lw=0.8, ls="--")
        ax_s.set_title(f"temperature {t:g}", fontsize=9)
        ax_s.set_ylabel("speed-up over no draft")
        ax_a.set_ylabel("acceptance rate")
        ax_a.set_ylim(0, 1)
        for ax in (ax_s, ax_a):
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted({r[0] for rows in groups.values() for r in rows}))
            ax.get_xaxis().set_major_formatter("{x:g}")
            ax.set_xlabel("concurrent sequences")
            ax.grid(alpha=0.3)
        lo, hi = ax_s.get_ylim()
        ax_s.set_ylim(lo, hi + 0.35 * (hi - lo))  # room for the legend
        ax_s.legend(fontsize=6, ncol=2)
    return fl.save_figure(fig, out, "F5_spec",
                          "F5 speculative decoding inside a continuous batch (B5)",
                          fl.provisional(pts))  # fmt: skip


if __name__ == "__main__":
    fl.cli(make, __doc__)
