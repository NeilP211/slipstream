"""F1: output tokens per second against batch size, uniform and mixed prompt lengths (B1).

    uv run python bench/figures/fig_throughput.py --results results/provisional --out DIR
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import figlib as fl

ENGINES = ["slipstream-kernel", "slipstream-gather", "mlx_lm", "llama-server"]
VARIANTS = ["uniform", "mixed"]


def data(results: Path) -> tuple[dict, list[dict]]:
    """{variant: {engine: [(batch, median tokens/s over reps)]}} and the points used."""
    pts = fl.load_points(results, "b1")
    acc: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for p in pts.values():
        r = p["result"]
        for b, row in r["batches"].items():
            acc[r["variant"]][r["engine"]][int(b)].append(row["output_tokens_per_s"])
    out = {v: {e: sorted((b, fl.median(xs)) for b, xs in acc[v][e].items()) for e in acc[v]}
           for v in acc}  # fmt: skip
    return out, list(pts.values())


def make(results: Path, out: Path) -> list[Path]:
    d, pts = data(results)
    note = fl.llama_note(fl.load_points(results, "b1"))
    fig, axes = fl.new_figure(ncols=2)
    for ax, variant in zip(axes[0], VARIANTS, strict=True):
        series = d.get(variant, {})
        if not series:
            fl.no_data(ax, f"no B1 {variant} results")
            continue
        for eng in ENGINES:
            if eng in series:
                xs, ys = zip(*series[eng], strict=True)
                label = fl.ENGINE_LABELS[eng]
                if eng == "llama-server":
                    label += "\n(" + note.replace(", ", ",\n") + ")"
                ax.plot(xs, ys, marker="o", color=fl.COLORS[eng], label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted({b for s in series.values() for b, _ in s}))
        ax.get_xaxis().set_major_formatter("{x:g}")
        ax.set_xlabel("batch size (concurrent requests)")
        ax.set_ylabel("output tokens per second")
        lens = _lens(pts, variant)
        ax.set_title(f"{variant} prompts ({lens})", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fl.footer(fig, [f"Flag, {x}" for x in fl.run_flags(fl.load_points(results, "b1"))])
    return fl.save_figure(fig, out, "F1_throughput",
                          "F1 throughput against batch size (B1, closed loop, EOS ignored)",
                          fl.provisional(pts))  # fmt: skip


def _lens(pts: list[dict], variant: str) -> str:
    for p in pts:
        r = p["result"]
        if r["variant"] == variant:
            big = max(r["batches"], key=int)
            lens = r["batches"][big]["lens"]
            new = r["new_tokens"]
            if len(set(lens)) == 1:
                return f"{lens[0]} tokens each, {new} new"
            return f"1 x {max(lens)} + rest {min(lens)}, {new} new"
    return "n/a"


if __name__ == "__main__":
    fl.cli(make, __doc__)
